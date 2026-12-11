r"""Formal Resource-Constrained Multi-Agent Execution DAG Scheduler (`core/dag_scheduler.py`).

Models step $t$'s multi-agent workflow as $G_t = (V_t, E_t)$ where each node $v \in V_t$
carries the formal resource tuple:
  (g(v) in {0,1,2,4,8,16}, tau_aff(v), m_peak(v), d_hat(v), ns(v), Delta_files(v))

Key capabilities:
  1. Asynchronous parallel execution of `gpus=0` LLM planning/coding/synthesis nodes
     alongside `gpus>0` hardware probe/verification nodes.
  2. NVLink/HCCS-aligned 2D Buddy GPU/NPU Slice Allocator (`CUDA_VISIBLE_DEVICES` &
     `ASCEND_RT_VISIBLE_DEVICES`) with bounded-drain full-node gang reservation barrier.
  3. Per-agent namespace isolation: `MASTER_PORT`, `SGLANG_PORT_RANGE`,
     `HCCL_HOST_SOCKET_PORT_RANGE`, `HCCL_NPU_SOCKET_PORT_RANGE`,
     `TRITON_CACHE_DIR`, and isolated Git worktrees (`git worktree`).
  4. Speculative early-abort rung preemption on failing or sub-threshold probes.
  5. Conflict-Graph 3-Way `WorktreeMVCC` merge across surviving parallel branches.
  6. Closed-loop scheduler telemetry vector Psi_t (`gang_wait_ratio`,
     `gpu_fragmentation`, `cpu_to_gpu_bubble_s`, `mvcc_conflict_rate`,
     `rung_abort_rate`) emitted to `core/workflow_evolver.py` and `dag_gantt.json`.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

VALID_GPU_COUNTS = (0, 1, 2, 4, 8, 16)
VALID_AFFINITIES = ("none", "nvlink_pair", "socket_quad", "full_node")
VALID_NODE_TYPES = ("plan", "explore", "probe", "merge", "verify", "evolve")


@dataclass
class ExecutionNamespace:
    """Isolated runtime environment `ns(v)` assigned to a scheduled DAG node."""

    slot_id: int
    gpu_ids: list[int]
    cuda_visible_devices: str
    master_port: int
    sglang_port_min: int
    sglang_port_max: int
    triton_cache_dir: str
    worktree_path: str

    def to_env_overrides(self) -> dict[str, str]:
        overrides = {
            "CUDA_VISIBLE_DEVICES": self.cuda_visible_devices,
            "MASTER_PORT": str(self.master_port),
            "SGLANG_PORT_RANGE": f"{self.sglang_port_min}-{self.sglang_port_max}",
            "TRITON_CACHE_DIR": self.triton_cache_dir,
        }
        # Only scope narrow HCCL socket ranges for sub-node slices; full-node 8/16-die jobs manage full port bands.
        if 0 < len(self.gpu_ids) < 8:
            hccl_host_base = 60000 + (self.slot_id % 20) * 150
            hccl_npu_base = 63000 + (self.slot_id % 20) * 150
            overrides["HCCL_HOST_SOCKET_PORT_RANGE"] = f"{hccl_host_base}-{hccl_host_base + 140}"
            overrides["HCCL_NPU_SOCKET_PORT_RANGE"] = f"{hccl_npu_base}-{hccl_npu_base + 140}"
        if self.cuda_visible_devices:
            overrides["ASCEND_RT_VISIBLE_DEVICES"] = self.cuda_visible_devices
        return overrides

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class ResourceTuple:
    """Formal node resource specification `(g(v), tau_aff(v), m_peak(v), d_hat(v), ns(v), Delta_files(v))`."""

    gpus: int = 0
    affinity: str = "none"
    mem_gb: float = 4.0
    est_duration_s: float = 2.0
    timeout_s: int = 180
    scope_globs: list[str] = field(default_factory=list)
    modified_files: list[str] = field(default_factory=list)
    namespace: ExecutionNamespace | None = None

    def validate(self) -> None:
        if self.gpus not in VALID_GPU_COUNTS:
            raise ValueError(f"Invalid GPU cardinality g(v)={self.gpus}; expected {VALID_GPU_COUNTS}")
        if self.affinity not in VALID_AFFINITIES:
            raise ValueError(f"Invalid affinity tau_aff(v)={self.affinity!r}; expected {VALID_AFFINITIES}")


@dataclass
class DAGNode:
    r"""Single node $v \in V_t$ in the multi-agent execution DAG."""

    id: str
    role: str
    type: str
    depends_on: list[str]
    resources: ResourceTuple
    branch_id: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DAGNode":
        ntype = str(raw.get("type", "explore"))
        if ntype not in VALID_NODE_TYPES:
            raise ValueError(f"Node {raw.get('id')}: invalid type {ntype!r}")
        res_raw = dict(raw.get("resources", {}))
        gpus = int(res_raw.get("gpus", 0))
        affinity = str(res_raw.get("affinity", "none"))
        if gpus == 2 and affinity == "none":
            affinity = "nvlink_pair"
        elif gpus == 4 and affinity == "none":
            affinity = "socket_quad"
        elif gpus in (8, 16) and affinity == "none":
            affinity = "full_node"
        rt = ResourceTuple(
            gpus=gpus,
            affinity=affinity,
            mem_gb=float(res_raw.get("mem_gb", 4.0 if gpus == 0 else gpus * 20.0)),
            est_duration_s=float(res_raw.get("est_duration_s", 2.0)),
            timeout_s=int(res_raw.get("timeout_s", 180)),
            scope_globs=[str(g) for g in raw.get("scope_globs", [])],
        )
        rt.validate()
        node_id = str(raw["id"])
        branch_id = raw.get("branch_id")
        if branch_id is None and "_" in node_id and ntype in ("explore", "probe"):
            suffix = node_id.rsplit("_", 1)[-1]
            if suffix.isdigit():
                branch_id = f"branch_{suffix}"
        return cls(
            id=node_id,
            role=str(raw.get("role", node_id)),
            type=ntype,
            depends_on=[str(d) for d in raw.get("depends_on", [])],
            resources=rt,
            branch_id=branch_id,
        )


@dataclass
class SchedulerTelemetry:
    """Closed-loop scheduler telemetry vector $\\mathbf{\\Psi}_t$ fed to `WorkflowEvolver`."""

    step: int
    step_wall_s: float
    gang_wait_s: float
    gang_wait_ratio: float
    gpu_fragmentation: float
    cpu_to_gpu_bubble_s: float
    mvcc_conflict_rate: float
    mvcc_conflicts: int
    mvcc_merged_branches: int
    rung_abort_rate: float
    rung_aborted_probes: int
    total_probes: int
    conflicting_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class BuddyGPUAllocator:
    """NVLink-aligned 2D Buddy GPU allocator with bounded-drain 8-GPU gang reservation."""

    def __init__(self, gpu_pool: list[int] | None = None, drain_budget_s: float = 0.25) -> None:
        self.gpu_pool = list(gpu_pool if gpu_pool is not None else [0, 1, 2, 3, 4, 5, 6, 7])
        if not self.gpu_pool:
            self.gpu_pool = [0, 1, 2, 3, 4, 5, 6, 7]
        self.total_gpus = len(self.gpu_pool)
        self.drain_budget_s = drain_budget_s
        self._lock = threading.Lock()
        self._in_use: set[int] = set()
        self._gang_waiting_since: float | None = None
        self._gang_wait_accum_s: float = 0.0
        self._frag_samples: list[float] = []

    def _candidate_blocks(self, count: int, affinity: str) -> list[list[int]]:
        """Generate topology-aligned buddy blocks of size `effective_count`."""
        eff = min(count, self.total_gpus)
        if eff <= 0:
            return [[]]

        blocks: list[list[int]] = []
        step = eff if affinity in ("nvlink_pair", "socket_quad", "full_node") else 1
        for start in range(0, self.total_gpus - eff + 1, step):
            blocks.append(self.gpu_pool[start : start + eff])
        if not blocks:
            blocks.append(self.gpu_pool[:eff])
        return blocks

    def try_acquire(self, gpus: int, affinity: str) -> list[int] | None:
        """Attempt to allocate a topology-aligned GPU buddy slice."""
        if gpus <= 0:
            return []

        eff = min(gpus, self.total_gpus)
        is_full_gang = eff == self.total_gpus or affinity == "full_node"

        with self._lock:
            now = time.time()
            # Bounded-drain barrier: if an 8-GPU gang node has waited past drain_budget_s,
            # prevent smaller sub-slices from starving the full-node gang barrier.
            if not is_full_gang and self._gang_waiting_since is not None:
                if (now - self._gang_waiting_since) >= self.drain_budget_s:
                    return None

            free_count = self.total_gpus - len(self._in_use)
            for block in self._candidate_blocks(eff, affinity):
                if all(g not in self._in_use for g in block):
                    for g in block:
                        self._in_use.add(g)
                    if is_full_gang and self._gang_waiting_since is not None:
                        self._gang_wait_accum_s += now - self._gang_waiting_since
                        self._gang_waiting_since = None
                    self._frag_samples.append(0.0)
                    return block

            # Could not allocate: check if external buddy fragmentation occurred
            if free_count >= eff:
                self._frag_samples.append(round((free_count - eff + 1) / max(self.total_gpus, 1), 4))
            elif 0 < free_count < eff:
                self._frag_samples.append(round(free_count / max(self.total_gpus, 1) * 0.5, 4))

            if is_full_gang and self._gang_waiting_since is None:
                self._gang_waiting_since = now
            return None

    def release(self, gpu_ids: list[int]) -> None:
        with self._lock:
            for g in gpu_ids:
                self._in_use.discard(g)

    def metrics(self) -> tuple[float, float]:
        with self._lock:
            frag = (
                sum(self._frag_samples) / len(self._frag_samples)
                if self._frag_samples
                else 0.0
            )
            return round(self._gang_wait_accum_s, 4), round(frag, 4)


class WorktreeMVCC:
    """Manages isolated Git worktrees per parallel branch and conflict-graph 3-way merges."""

    def __init__(self, target_repo: Path, worktree_root: Path) -> None:
        self.target_repo = target_repo.resolve()
        self.worktree_root = worktree_root.resolve()
        self.worktree_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._branch_worktrees: dict[str, Path] = {}

    def _run_git(self, args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd or self.target_repo),
            capture_output=True,
            text=True,
            check=False,
        )

    def get_head_commit(self) -> str:
        proc = self._run_git(["rev-parse", "HEAD"])
        return proc.stdout.strip()

    def ensure_branch_worktree(self, step: int, branch_id: str) -> Path:
        """Create or return an isolated detached Git worktree for `(step, branch_id)`."""
        key = f"s{step:03d}_{branch_id}"
        with self._lock:
            if key in self._branch_worktrees and self._branch_worktrees[key].exists():
                return self._branch_worktrees[key]

            wt_path = self.worktree_root / key
            if wt_path.exists():
                self._run_git(["worktree", "remove", "--force", str(wt_path)])
                shutil.rmtree(wt_path, ignore_errors=True)

            proc = self._run_git(["worktree", "add", "--detach", str(wt_path), "HEAD"])
            if proc.returncode != 0:
                # Fallback clean directory copy if git worktree lock contended
                shutil.copytree(
                    self.target_repo,
                    wt_path,
                    ignore=shutil.ignore_patterns(".git", ".worktrees", "__pycache__"),
                )
            self._branch_worktrees[key] = wt_path
            return wt_path

    def compute_modified_files(self, worktree_path: Path) -> list[str]:
        """Compute $\\Delta_{\\text{files}}(v)$ inside `worktree_path` relative to HEAD."""
        modified: list[str] = []
        proc = self._run_git(["status", "--porcelain", "-uall"], cwd=worktree_path)
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if len(line) >= 4:
                    rel = line[3:].strip().strip('"')
                    if " -> " in rel:
                        rel = rel.split(" -> ", 1)[1].strip().strip('"')
                    if not rel or rel.startswith(".git"):
                        continue
                    cand_p = worktree_path / rel
                    if "__pycache__" in cand_p.parts or cand_p.suffix == ".pyc":
                        continue
                    if cand_p.is_dir():
                        for sub in sorted(cand_p.rglob("*")):
                            if sub.is_file() and ".git" not in sub.parts and "__pycache__" not in sub.parts and sub.suffix != ".pyc":
                                modified.append(str(sub.relative_to(worktree_path)))
                    else:
                        modified.append(rel)
        else:
            for p in sorted(worktree_path.rglob("*")):
                if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts and p.suffix != ".pyc":
                    rel = str(p.relative_to(worktree_path))
                    base_p = self.target_repo / rel
                    if not base_p.exists() or base_p.read_bytes() != p.read_bytes():
                        modified.append(rel)
        return sorted(set(modified))

    def merge_candidates(
        self,
        step: int,
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Conflict-graph 3-way MVCC merge of surviving probe candidates into merge worktree.

        `candidates`: list of `{branch_id, worktree_path, score, modified_files}` sorted
        descending by probe score.
        """
        merge_wt = self.ensure_branch_worktree(step, "merged_candidate")
        ranked = sorted(candidates, key=lambda c: float(c.get("score", 0.0)), reverse=True)

        total_pairs = 0
        conflicting_pairs = 0
        conflicting_files: set[str] = set()
        merged_branches: list[str] = []

        # Pairwise conflict graph inspection across parallel candidates
        for i in range(len(ranked)):
            for j in range(i + 1, len(ranked)):
                total_pairs += 1
                overlap = set(ranked[i].get("modified_files", [])) & set(
                    ranked[j].get("modified_files", [])
                )
                # Ignore benign JSON config union unless conflicting keys appear during merge
                non_cfg_overlap = {f for f in overlap if f != "rsi_optim_config.json"}
                if non_cfg_overlap:
                    # Check whether 3-way git merge-file succeeds cleanly or conflicts
                    for rel_f in non_cfg_overlap:
                        base_f = self.target_repo / rel_f
                        ours_f = Path(ranked[i]["worktree_path"]) / rel_f
                        theirs_f = Path(ranked[j]["worktree_path"]) / rel_f
                        if not self._can_three_way_merge(base_f, ours_f, theirs_f):
                            conflicting_pairs += 1
                            conflicting_files.add(rel_f)
                            break

        touched_in_merge: set[str] = set()
        fallback_branches: list[dict[str, Any]] = []
        for cand in ranked:
            wt = Path(cand["worktree_path"])
            branch_ok = True
            for rel_f in cand.get("modified_files", []):
                src_f = wt / rel_f
                dst_f = merge_wt / rel_f
                base_f = self.target_repo / rel_f
                if not src_f.exists():
                    continue
                dst_f.parent.mkdir(parents=True, exist_ok=True)

                if rel_f not in touched_in_merge:
                    if src_f.is_dir():
                        shutil.copytree(
                            src_f,
                            dst_f,
                            dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"),
                        )
                    else:
                        shutil.copy2(src_f, dst_f)
                    touched_in_merge.add(rel_f)
                elif rel_f == "rsi_optim_config.json":
                    merged_json, had_key_conflict = self._merge_optim_json(base_f, dst_f, src_f)
                    dst_f.write_text(json.dumps(merged_json, indent=2), encoding="utf-8")
                    if had_key_conflict:
                        conflicting_files.add(rel_f)
                else:
                    merged_text = self._three_way_merge_text(base_f, dst_f, src_f)
                    if merged_text is not None:
                        dst_f.write_text(merged_text, encoding="utf-8")
                    else:
                        conflicting_files.add(rel_f)
                        branch_ok = False
            if branch_ok:
                merged_branches.append(str(cand["branch_id"]))
            else:
                # Preserve conflicting runner-up branch as fallback candidate
                fallback_branches.append(
                    {
                        "branch_id": str(cand["branch_id"]),
                        "worktree_path": str(wt),
                        "score": float(cand.get("score", 0.0)),
                        "modified_files": list(cand.get("modified_files", [])),
                    }
                )

        conflict_rate = (
            round(conflicting_pairs / total_pairs, 4)
            if total_pairs > 0
            else (1.0 if conflicting_files else 0.0)
        )
        return {
            "merge_worktree": str(merge_wt),
            "merged_branches": merged_branches,
            "fallback_branches": fallback_branches,
            "total_pairs": total_pairs,
            "conflicting_pairs": conflicting_pairs,
            "mvcc_conflict_rate": conflict_rate,
            "conflicting_files": sorted(conflicting_files),
            "merged_files": sorted(touched_in_merge),
        }

    def _can_three_way_merge(self, base_f: Path, ours_f: Path, theirs_f: Path) -> bool:
        return self._three_way_merge_text(base_f, ours_f, theirs_f) is not None

    def _three_way_merge_text(self, base_f: Path, ours_f: Path, theirs_f: Path) -> str | None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            b_tmp = tmp_p / "base"
            o_tmp = tmp_p / "ours"
            t_tmp = tmp_p / "theirs"
            b_tmp.write_text(base_f.read_text(encoding="utf-8") if base_f.exists() else "", encoding="utf-8")
            o_tmp.write_text(ours_f.read_text(encoding="utf-8") if ours_f.exists() else "", encoding="utf-8")
            t_tmp.write_text(theirs_f.read_text(encoding="utf-8") if theirs_f.exists() else "", encoding="utf-8")
            proc = self._run_git(["merge-file", "-p", str(o_tmp), str(b_tmp), str(t_tmp)])
            if proc.returncode == 0:
                return proc.stdout
            return None

    def _merge_optim_json(
        self, base_f: Path, ours_f: Path, theirs_f: Path
    ) -> tuple[dict[str, Any], bool]:
        base = json.loads(base_f.read_text(encoding="utf-8")) if base_f.exists() else {}
        ours = json.loads(ours_f.read_text(encoding="utf-8")) if ours_f.exists() else {}
        theirs = json.loads(theirs_f.read_text(encoding="utf-8")) if theirs_f.exists() else {}

        merged = dict(ours)
        merged_strats = list(ours.get("strategies", []))
        for s in theirs.get("strategies", []):
            if s not in merged_strats:
                merged_strats.append(s)
        merged["strategies"] = merged_strats

        base_knobs = dict(base.get("knobs", {}))
        ours_knobs = dict(ours.get("knobs", {}))
        theirs_knobs = dict(theirs.get("knobs", {}))
        conflict = False
        for k, v in theirs_knobs.items():
            if k not in ours_knobs:
                ours_knobs[k] = v
            elif ours_knobs[k] != v and base_knobs.get(k) != v:
                # Higher-ranked `ours` wins; flag conflict if both changed key divergently
                if ours_knobs[k] != base_knobs.get(k):
                    conflict = True
        merged["knobs"] = ours_knobs
        merged["hot_swapped_kernels"] = max(
            int(ours.get("hot_swapped_kernels", 0)),
            int(theirs.get("hot_swapped_kernels", 0)),
        )
        return merged, conflict

    def promote_worktree_to_target(self, source_worktree: Path, commit_message: str) -> str | None:
        """Apply accepted merged files onto `target_repo` and create a clean Git commit."""
        modified = self.compute_modified_files(source_worktree)
        staged: list[str] = []
        for rel_f in modified:
            src_f = source_worktree / rel_f
            dst_f = self.target_repo / rel_f
            if src_f.is_dir():
                shutil.copytree(
                    src_f,
                    dst_f,
                    dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"),
                )
                staged.append(rel_f)
            elif src_f.exists():
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_f, dst_f)
                staged.append(rel_f)
            elif dst_f.exists():
                if dst_f.is_dir():
                    shutil.rmtree(dst_f, ignore_errors=True)
                else:
                    dst_f.unlink(missing_ok=True)
                staged.append(rel_f)
        if not staged:
            return None
        self._run_git(["add", "-A", "--", *staged])
        proc = self._run_git(["commit", "-m", commit_message])
        if proc.returncode == 0:
            return self.get_head_commit()
        return None

    def cleanup_step_worktrees(self, step: int) -> None:
        prefix = f"s{step:03d}_"
        with self._lock:
            to_remove = [k for k in self._branch_worktrees if k.startswith(prefix)]
            for k in to_remove:
                wt_path = self._branch_worktrees.pop(k)
                self._run_git(["worktree", "remove", "--force", str(wt_path)])
                shutil.rmtree(wt_path, ignore_errors=True)


NodeExecutorFn = Callable[[DAGNode, ExecutionNamespace, dict[str, dict[str, Any]]], dict[str, Any]]


class DAGResourceScheduler:
    """Executes $G_t = (V_t, E_t)$ with 2D Buddy GPU allocation, MVCC, and telemetry."""

    def __init__(
        self,
        *,
        target_repo: Path,
        run_dir: Path,
        gpu_pool: list[int] | None = None,
        max_parallel_agents: int = 4,
        base_master_port: int = 29500,
        base_sglang_port: int = 31000,
    ) -> None:
        self.target_repo = target_repo.resolve()
        self.run_dir = run_dir.resolve()
        self.gpu_pool = list(gpu_pool if gpu_pool is not None else [0, 1, 2, 3, 4, 5, 6, 7])
        self.max_parallel_agents = max(1, max_parallel_agents)
        self.base_master_port = base_master_port
        self.base_sglang_port = base_sglang_port
        self.mvcc = WorktreeMVCC(self.target_repo, self.run_dir / "worktrees")
        self._slot_counter = 0
        self._slot_lock = threading.Lock()

    def parse_workflow(self, workflow_dict: dict[str, Any]) -> list[DAGNode]:
        raw_nodes = workflow_dict.get("nodes", [])
        if not raw_nodes:
            raise ValueError("workflow.yaml contains zero nodes")
        nodes = [DAGNode.from_dict(n) for n in raw_nodes]
        self._validate_acyclic(nodes)
        return nodes

    def _validate_acyclic(self, nodes: list[DAGNode]) -> None:
        id_map = {n.id: n for n in nodes}
        if len(id_map) != len(nodes):
            raise ValueError("Duplicate node IDs in workflow DAG")
        indeg: dict[str, int] = {n.id: 0 for n in nodes}
        children: dict[str, list[str]] = {n.id: [] for n in nodes}
        for n in nodes:
            for dep in n.depends_on:
                if dep not in id_map:
                    raise ValueError(f"Node {n.id!r} depends on unknown node {dep!r}")
                indeg[n.id] += 1
                children[dep].append(n.id)

        queue = [nid for nid, d in indeg.items() if d == 0]
        visited = 0
        while queue:
            cur = queue.pop(0)
            visited += 1
            for ch in children[cur]:
                indeg[ch] -= 1
                if indeg[ch] == 0:
                    queue.append(ch)
        if visited != len(nodes):
            raise ValueError("Cycle detected in workflow.yaml DAG")

    def _compute_bottom_level_priority(self, nodes: list[DAGNode]) -> dict[str, float]:
        """Critical-path bottom-level $\\hat{d}(v)$ priority for list scheduling."""
        id_map = {n.id: n for n in nodes}
        children: dict[str, list[str]] = {n.id: [] for n in nodes}
        for n in nodes:
            for dep in n.depends_on:
                children[dep].append(n.id)

        memo: dict[str, float] = {}

        def dfs(nid: str) -> float:
            if nid in memo:
                return memo[nid]
            node = id_map[nid]
            best_child = max((dfs(c) for c in children[nid]), default=0.0)
            memo[nid] = node.resources.est_duration_s + best_child
            return memo[nid]

        return {n.id: dfs(n.id) for n in nodes}

    def _allocate_namespace(
        self,
        step: int,
        node: DAGNode,
        gpu_ids: list[int],
        upstream_outputs: dict[str, dict[str, Any]],
    ) -> ExecutionNamespace:
        with self._slot_lock:
            self._slot_counter += 1
            slot = self._slot_counter

        master_port = self.base_master_port + (slot % 200) * 10
        sglang_min = self.base_sglang_port + (slot % 200) * 16
        sglang_max = sglang_min + 15
        triton_dir = self.run_dir / "triton_cache" / f"s{step:03d}_{node.id}"
        triton_dir.mkdir(parents=True, exist_ok=True)

        if node.type == "explore":
            b_id = node.branch_id or node.id
            wt_path = self.mvcc.ensure_branch_worktree(step, b_id)
        elif node.type == "probe":
            # Inherit worktree from upstream explore node
            wt_str = ""
            for dep in node.depends_on:
                if dep in upstream_outputs and upstream_outputs[dep].get("worktree_path"):
                    wt_str = str(upstream_outputs[dep]["worktree_path"])
                    break
            wt_path = Path(wt_str) if wt_str else self.mvcc.ensure_branch_worktree(step, node.branch_id or node.id)
        elif node.type == "verify":
            wt_str = ""
            for dep in node.depends_on:
                if dep in upstream_outputs and upstream_outputs[dep].get("worktree_path"):
                    wt_str = str(upstream_outputs[dep]["worktree_path"])
                    break
            wt_path = Path(wt_str) if wt_str else self.target_repo
        else:
            wt_path = self.target_repo

        cuda_str = ",".join(str(g) for g in gpu_ids)
        ns = ExecutionNamespace(
            slot_id=slot,
            gpu_ids=gpu_ids,
            cuda_visible_devices=cuda_str,
            master_port=master_port,
            sglang_port_min=sglang_min,
            sglang_port_max=sglang_max,
            triton_cache_dir=str(triton_dir),
            worktree_path=str(wt_path),
        )
        node.resources.namespace = ns
        return ns

    def execute_step(
        self,
        *,
        step: int,
        workflow_dict: dict[str, Any],
        executor_fn: NodeExecutorFn,
        should_pause_fn: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Schedule and execute all nodes in $G_t$, returning node results, Gantt, and $\\mathbf{\\Psi}_t$."""
        nodes = self.parse_workflow(workflow_dict)
        priorities = self._compute_bottom_level_priority(nodes)
        allocator = BuddyGPUAllocator(self.gpu_pool)

        step_t0 = time.time()
        pending: dict[str, DAGNode] = {n.id: n for n in nodes}
        running: dict[concurrent.futures.Future[dict[str, Any]], tuple[DAGNode, ExecutionNamespace, float]] = {}
        completed: dict[str, dict[str, Any]] = {}
        gantt_records: list[dict[str, Any]] = []

        first_gpu_active_t: float | None = None
        paused_early = False

        max_workers = max(self.max_parallel_agents + 2, 4)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            while pending or running:
                if should_pause_fn and should_pause_fn() and not running:
                    paused_early = True
                    break

                # Find ready nodes sorted by critical-path priority (and full-gang priority)
                ready = [
                    n
                    for n in pending.values()
                    if all(dep in completed for dep in n.depends_on)
                ]
                ready.sort(
                    key=lambda n: (1 if n.resources.gpus == 8 else 0, priorities[n.id]),
                    reverse=True,
                )

                launched_any = False
                if not (should_pause_fn and should_pause_fn()):
                    for node in ready:
                        if len(running) >= max_workers:
                            break
                        gpu_slice = allocator.try_acquire(node.resources.gpus, node.resources.affinity)
                        if gpu_slice is None:
                            continue

                        now = time.time()
                        if node.resources.gpus > 0 and first_gpu_active_t is None:
                            first_gpu_active_t = now

                        upstream = {dep: completed[dep] for dep in node.depends_on}
                        ns = self._allocate_namespace(step, node, gpu_slice, upstream)
                        del pending[node.id]
                        fut = pool.submit(executor_fn, node, ns, upstream)
                        running[fut] = (node, ns, now)
                        launched_any = True

                if not running:
                    if not pending:
                        break
                    time.sleep(0.02)
                    continue

                done, _ = concurrent.futures.wait(
                    list(running.keys()),
                    timeout=0.04 if not launched_any else 0.01,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for fut in done:
                    node, ns, start_ts = running.pop(fut)
                    end_ts = time.time()
                    allocator.release(ns.gpu_ids)
                    try:
                        res = fut.result()
                    except Exception as exc:
                        res = {
                            "status": "failed",
                            "error": str(exc),
                            "worktree_path": ns.worktree_path,
                        }

                    if node.type in ("explore", "probe") and Path(ns.worktree_path).exists():
                        mod_files = self.mvcc.compute_modified_files(Path(ns.worktree_path))
                        node.resources.modified_files = mod_files
                        res.setdefault("modified_files", mod_files)
                    res.setdefault("worktree_path", ns.worktree_path)
                    completed[node.id] = res

                    gantt_records.append(
                        {
                            "step": step,
                            "node_id": node.id,
                            "role": node.role,
                            "type": node.type,
                            "depends_on": node.depends_on,
                            "gpus_requested": node.resources.gpus,
                            "affinity": node.resources.affinity,
                            "gpu_ids": ns.gpu_ids,
                            "master_port": ns.master_port,
                            "sglang_ports": f"{ns.sglang_port_min}-{ns.sglang_port_max}",
                            "triton_cache_dir": ns.triton_cache_dir,
                            "worktree_path": ns.worktree_path,
                            "modified_files": res.get("modified_files", []),
                            "start_offset_s": round(start_ts - step_t0, 4),
                            "end_offset_s": round(end_ts - step_t0, 4),
                            "duration_s": round(end_ts - start_ts, 4),
                            "status": res.get("status", "ok"),
                            "rung_aborted": bool(res.get("rung_aborted", False)),
                            "speedup": res.get("speedup"),
                        }
                    )

        step_wall_s = max(round(time.time() - step_t0, 4), 1e-4)
        gang_wait_s, gpu_frag = allocator.metrics()
        cpu_bubble_s = (
            round(first_gpu_active_t - step_t0, 4)
            if first_gpu_active_t is not None
            else step_wall_s
        )

        probe_results = [
            completed[n.id] for n in nodes if n.type == "probe" and n.id in completed
        ]
        total_probes = len(probe_results)
        aborted_probes = sum(1 for r in probe_results if r.get("rung_aborted", False))
        rung_abort_rate = round(aborted_probes / total_probes, 4) if total_probes > 0 else 0.0

        merge_res = next(
            (completed[n.id] for n in nodes if n.type == "merge" and n.id in completed),
            {},
        )
        mvcc_info = merge_res.get("mvcc", {})

        telemetry = SchedulerTelemetry(
            step=step,
            step_wall_s=step_wall_s,
            gang_wait_s=gang_wait_s,
            gang_wait_ratio=round(min(1.0, gang_wait_s / step_wall_s), 4),
            gpu_fragmentation=gpu_frag,
            cpu_to_gpu_bubble_s=cpu_bubble_s,
            mvcc_conflict_rate=float(mvcc_info.get("mvcc_conflict_rate", 0.0)),
            mvcc_conflicts=int(mvcc_info.get("conflicting_pairs", 0)),
            mvcc_merged_branches=len(mvcc_info.get("merged_branches", [])),
            rung_abort_rate=rung_abort_rate,
            rung_aborted_probes=aborted_probes,
            total_probes=total_probes,
            conflicting_files=list(mvcc_info.get("conflicting_files", [])),
        )

        return {
            "paused_early": paused_early,
            "completed_nodes": completed,
            "gantt": gantt_records,
            "telemetry": telemetry,
        }
