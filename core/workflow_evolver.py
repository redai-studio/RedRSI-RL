"""Closed-Loop Multi-Agent Workflow DAG Evolver (`core/workflow_evolver.py`).

Implements $\\mathbf{\\Psi}_t \\times \\text{Perf}_t \\rightarrow G_{t+1}$:
Mutates `workflow/workflow.yaml` across RSI steps using BOTH round performance metrics
AND scheduler telemetry from `DAGResourceScheduler`:
  1. High 8-GPU gang wait (`gang_wait_ratio > threshold`) or missing probes:
     inserts 1G/2G NVLink pre-filter `probe_*` nodes ahead of `merge_mvcc`/`verify_full`.
  2. MVCC write-set conflicts (`mvcc_conflict_rate > 0` or `conflicting_files` non-empty):
     partitions `scope_globs` across parallel `explore_*` branches so explorers operate
     on disjoint file subsystems!
  3. Round performance plateau vs GPU fragmentation / rung abort rate:
     adapts parallel fork width $K \\in [K_{\\min}, K_{\\max}]$ (`explore_k` + `probe_k`).
  4. High CPU-to-GPU bubble (`cpu_to_gpu_bubble_s > threshold`):
     streamlines/compresses slow `plan` stages so GPU slices engage earlier.

Persists every evolved workflow snapshot to:
  - `workflow/workflow.yaml` (active workflow)
  - `workflow/history/workflow_step_<NNN>.yaml` + `workflow/history/workflow_diff_<NNN>.json`
  - `<run_dir>/workflow_history/workflow_step_<NNN>.yaml` + `workflow_diff_<NNN>.json`
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

from core.dag_scheduler import SchedulerTelemetry
from core.yaml_lite import save_yaml_file

DISJOINT_SCOPE_PARTITIONS = [
    ("Triton Kernel & Epilogue Explorer", ["kernels/*.py"]),
    ("Distributed Parallelism & Training Loop Explorer", ["train.py"]),
    ("Model Architecture & Attention Explorer", ["model/*.py"]),
    ("Runtime Autotune & Config Explorer", ["rsi_optim_config.json"]),
]


class WorkflowEvolver:
    """Mutates `workflow.yaml` in closed loop from $\\mathbf{\\Psi}_t$ and round performance.

    Supports:
      - Repo-adaptive disjoint scope partitioning & saturation-triggered coupled scope re-merging
      - Structural validation (acyclic + mandatory post-merge verification node)
      - Best-topology tracking ($W^*$) with automatic revert on empirical regression
    """

    def __init__(
        self,
        workflow_path: Path,
        repo_history_dir: Path,
        run_history_dir: Path,
        target_repo: Path | None = None,
    ) -> None:
        self.workflow_path = workflow_path.resolve()
        self.repo_history_dir = repo_history_dir.resolve()
        self.run_history_dir = run_history_dir.resolve()
        self.target_repo = target_repo.resolve() if target_repo is not None else None
        self.repo_history_dir.mkdir(parents=True, exist_ok=True)
        self.run_history_dir.mkdir(parents=True, exist_ok=True)
        # Best-yield topology tracking ($W^*$) for automatic regression rollback
        self._best_workflow: dict[str, Any] | None = None
        self._best_yield: float = -1.0
        self._best_passed: bool = False
        self._plateau_streak: int = 0
        self._regression_streak: int = 0

    def _discover_scope_partitions(self) -> list[tuple[str, list[str]]]:
        """Adaptively partition real repository subsystems; fall back to defaults for toy repos."""
        if self.target_repo is None or not self.target_repo.exists():
            return list(DISJOINT_SCOPE_PARTITIONS)
        ignored = {".git", "__pycache__", ".venv", "venv", "runs", "logs", "tests", "docs", "node_modules"}
        subdirs: list[Path] = []
        for child in sorted(self.target_repo.iterdir()):
            if child.is_dir() and child.name not in ignored and not child.name.startswith("."):
                # Only include directories containing code/config files
                if any(child.rglob("*.py")) or any(child.rglob("*.sh")) or any(child.rglob("*.cu")):
                    subdirs.append(child)
        # If there's a single package dir (e.g. `relax/`), expand its immediate subpackages
        if len(subdirs) <= 2:
            expanded: list[Path] = []
            for d in subdirs:
                subs = [
                    c for c in sorted(d.iterdir())
                    if c.is_dir() and c.name not in ignored and not c.name.startswith(".")
                    and (any(c.rglob("*.py")) or any(c.rglob("*.sh")))
                ]
                if len(subs) >= 2:
                    expanded.extend(subs[:4])
                else:
                    expanded.append(d)
            subdirs = expanded
        if len(subdirs) < 2:
            return list(DISJOINT_SCOPE_PARTITIONS)
        partitions: list[tuple[str, list[str]]] = []
        for d in subdirs[:4]:
            rel = str(d.relative_to(self.target_repo)).replace("\\", "/")
            partitions.append((f"{rel} Subsystem Specialist", [f"{rel}/**/*.py", f"{rel}/**/*.sh"]))
        return partitions

    @staticmethod
    def _validate_workflow_structure(wf: dict[str, Any]) -> tuple[bool, str]:
        """Verify mutated workflow is acyclic and preserves mandatory post-merge verification."""
        nodes = wf.get("nodes", [])
        if not isinstance(nodes, list) or not nodes:
            return False, "empty_nodes"
        ids = {str(n.get("id", "")) for n in nodes}
        if not any(n.get("type") == "explore" for n in nodes):
            return False, "missing_explore"
        verify_nodes = [n for n in nodes if n.get("type") == "verify"]
        if not verify_nodes:
            return False, "missing_mandatory_verify"
        # Check dependencies exist and graph is acyclic (Kahn's algorithm)
        indeg: dict[str, int] = {nid: 0 for nid in ids}
        adj: dict[str, list[str]] = {nid: [] for nid in ids}
        for n in nodes:
            nid = str(n.get("id", ""))
            for dep in n.get("depends_on", []):
                if dep not in ids:
                    return False, f"dangling_dep:{nid}->{dep}"
                adj[dep].append(nid)
                indeg[nid] += 1
        q = [nid for nid, d in indeg.items() if d == 0]
        visited = 0
        while q:
            cur = q.pop()
            visited += 1
            for nxt_id in adj[cur]:
                indeg[nxt_id] -= 1
                if indeg[nxt_id] == 0:
                    q.append(nxt_id)
        if visited != len(ids):
            return False, "cycle_detected"
        return True, "ok"

    def evolve(
        self,
        *,
        step: int,
        current_workflow: dict[str, Any],
        telemetry: SchedulerTelemetry,
        eval_metrics: dict[str, Any],
        improved: bool,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Compute $G_{t+1}$ and record diff + YAML snapshots."""
        policy = dict(current_workflow.get("evolution_policy", {}))
        if not policy.get("enable_self_evolution", True):
            diff = {
                "step": step,
                "mutated": False,
                "reason": "enable_self_evolution is false",
                "mutations": [],
            }
            self._persist_snapshots(step, current_workflow, diff)
            return current_workflow, diff

        round_speedup = float(eval_metrics.get("speedup", 0.0) or 0.0)
        round_passed = bool(eval_metrics.get("accepted", False) or (eval_metrics.get("smoke_ok") and eval_metrics.get("parity_ok")))

        # Track best-yield workflow topology W*
        if (round_passed and not self._best_passed) or (
            round_passed == self._best_passed and round_speedup >= self._best_yield
        ):
            self._best_workflow = copy.deepcopy(current_workflow)
            self._best_yield = round_speedup
            self._best_passed = round_passed
            self._regression_streak = 0
        elif self._best_workflow is not None:
            regressed = (self._best_passed and not round_passed) or (round_speedup < self._best_yield * 0.95)
            if regressed:
                self._regression_streak += 1
            else:
                self._regression_streak = 0

        self._plateau_streak = 0 if improved else (self._plateau_streak + 1)

        # Automatic revert to highest-yield prior topology W* if mutated workflow regresses
        if (
            self._best_workflow is not None
            and self._regression_streak >= 2
            and int(current_workflow.get("version", 1)) != int(self._best_workflow.get("version", 1))
        ):
            reverted = copy.deepcopy(self._best_workflow)
            reverted["version"] = int(current_workflow.get("version", 1)) + 1
            self._regression_streak = 0
            diff = {
                "step": step,
                "timestamp": time.time(),
                "from_version": int(current_workflow.get("version", 1)),
                "to_version": int(reverted["version"]),
                "mutated": True,
                "reverted_to_best": True,
                "node_count_before": len(current_workflow.get("nodes", [])),
                "node_count_after": len(reverted.get("nodes", [])),
                "telemetry": telemetry.to_dict(),
                "round_speedup": round_speedup,
                "improved": improved,
                "mutations": [
                    {
                        "rule": "revert_to_best_topology",
                        "trigger": f"regression_streak>=2 (yield={round_speedup} < best={self._best_yield})",
                        "action": f"Reverted mutated workflow to highest-yield prior topology W* (v{self._best_workflow.get('version', 1)})",
                    }
                ],
            }
            self._persist_snapshots(step, reverted, diff)
            return reverted, diff

        nxt = copy.deepcopy(current_workflow)
        nodes: list[dict[str, Any]] = list(nxt.get("nodes", []))
        mutations: list[dict[str, Any]] = []

        min_k = int(policy.get("min_fork_width", 1))
        max_k = int(policy.get("max_fork_width", 4))
        gang_thresh = float(policy.get("gang_wait_probe_threshold", 0.18))
        bubble_thresh = float(policy.get("bubble_prune_threshold_s", 2.0))

        explore_nodes = [n for n in nodes if n.get("type") == "explore"]
        probe_nodes = [n for n in nodes if n.get("type") == "probe"]
        cur_k = len(explore_nodes)

        # Rule 1: High gang wait or missing pre-filter probes -> insert/downsize fast probes
        # (never downsize explicit full_node probes required by multi-die/multi-GPU exclusive jobs)
        if explore_nodes and not probe_nodes:
            nodes = self._insert_prefilter_probes(nodes, probe_gpus=2)
            mutations.append(
                {
                    "rule": "insert_prefilter_probes",
                    "trigger": f"missing_probes (gang_wait_ratio={telemetry.gang_wait_ratio})",
                    "action": "Inserted 2-GPU NVLink pre-filter probe nodes before WorktreeMVCC merge",
                }
            )
            probe_nodes = [n for n in nodes if n.get("type") == "probe"]
        elif telemetry.gang_wait_ratio > gang_thresh and probe_nodes:
            downsized = False
            for p in probe_nodes:
                res = p.setdefault("resources", {})
                if str(res.get("affinity", "")) == "full_node" or int(res.get("gpus", 2)) >= 8:
                    res["affinity"] = "full_node"
                    continue
                if int(res.get("gpus", 2)) > 1:
                    res["gpus"] = 1
                    res["affinity"] = "none"
                    res["est_duration_s"] = round(float(res.get("est_duration_s", 3.0)) * 0.75, 2)
                    downsized = True
            if downsized:
                mutations.append(
                    {
                        "rule": "downsize_probe_gpus_on_gang_wait",
                        "trigger": f"gang_wait_ratio={telemetry.gang_wait_ratio} > {gang_thresh}",
                        "action": "Downsized speculative probes to 1-GPU fast rung to relieve gang barrier wait",
                    }
                )

        # Rule 2: MVCC conflict > 0 -> partition file scopes across parallel explorers (repo-adaptive)
        if policy.get("mvcc_partition_on_conflict", True) and (
            telemetry.mvcc_conflict_rate > 0.0 or len(telemetry.conflicting_files) > 0
        ):
            nodes = self._partition_scopes(nodes)
            mutations.append(
                {
                    "rule": "partition_mvcc_scopes",
                    "trigger": (
                        f"mvcc_conflict_rate={telemetry.mvcc_conflict_rate}, "
                        f"files={telemetry.conflicting_files}"
                    ),
                    "action": "Partitioned scope_globs across parallel explore/probe branches into disjoint repo subsystems",
                }
            )
        # Rule 2b: Re-merge coupled scopes on saturation when isolated per-module gains stall
        elif self._plateau_streak >= 2 and cur_k >= 2 and telemetry.mvcc_conflict_rate == 0.0:
            merged_any = self._remerge_coupled_scopes(nodes)
            if merged_any:
                mutations.append(
                    {
                        "rule": "remerge_coupled_scopes_on_saturation",
                        "trigger": f"plateau_streak={self._plateau_streak}, mvcc_conflict_rate=0.0",
                        "action": "Coalesced adjacent disjoint scope_globs to enable cross-module co-optimization",
                    }
                )

        # Rule 3: Fork-width adaptation K based on round improvement, fragmentation, and rung aborts
        target_k = cur_k
        if (not improved) and telemetry.gpu_fragmentation < 0.35 and cur_k < max_k:
            target_k = cur_k + 1
            mutations.append(
                {
                    "rule": "expand_fork_width_on_plateau",
                    "trigger": (
                        f"improved={improved}, speedup={eval_metrics.get('speedup', 1.0)}, "
                        f"gpu_fragmentation={telemetry.gpu_fragmentation}"
                    ),
                    "action": f"Expanded parallel explore/probe fork width K: {cur_k} -> {target_k}",
                }
            )
        elif (
            telemetry.gpu_fragmentation > 0.45 or telemetry.rung_abort_rate > 0.70
        ) and cur_k > min_k:
            target_k = cur_k - 1
            mutations.append(
                {
                    "rule": "contract_fork_width_on_contention",
                    "trigger": (
                        f"gpu_fragmentation={telemetry.gpu_fragmentation}, "
                        f"rung_abort_rate={telemetry.rung_abort_rate}"
                    ),
                    "action": f"Contracted parallel explore/probe fork width K: {cur_k} -> {target_k}",
                }
            )
        elif step == 1 and cur_k < max_k and policy.get("plateau_expand_fork", True):
            # Proactive specialization after baseline warmup step if headroom exists
            target_k = min(max_k, cur_k + 1)
            mutations.append(
                {
                    "rule": "specialize_parallel_subsystems",
                    "trigger": f"post_step1_headroom (gpu_fragmentation={telemetry.gpu_fragmentation})",
                    "action": f"Specialized parallel subsystem explorers K: {cur_k} -> {target_k} with disjoint scopes",
                }
            )

        if target_k != cur_k:
            nodes = self._resize_fork_width(nodes, target_k)

        # Rule 4: Prune/streamline slow CPU planner when cpu_to_gpu_bubble_s exceeds threshold
        if telemetry.cpu_to_gpu_bubble_s > bubble_thresh:
            for n in nodes:
                if n.get("type") == "plan":
                    res = n.setdefault("resources", {})
                    old_timeout = int(res.get("timeout_s", 90))
                    new_timeout = max(30, int(old_timeout * 0.75))
                    if new_timeout < old_timeout:
                        res["timeout_s"] = new_timeout
                        res["est_duration_s"] = round(max(0.5, float(res.get("est_duration_s", 1.5)) * 0.75), 2)
                        mutations.append(
                            {
                                "rule": "compress_planner_bubble",
                                "trigger": f"cpu_to_gpu_bubble_s={telemetry.cpu_to_gpu_bubble_s} > {bubble_thresh}",
                                "action": f"Tightened planner {n['id']} budget ({old_timeout}s -> {new_timeout}s)",
                            }
                        )

        nxt["nodes"] = nodes
        if mutations:
            valid, reason = self._validate_workflow_structure(nxt)
            if not valid:
                mutations.append(
                    {
                        "rule": "reject_invalid_mutation",
                        "trigger": f"structural_check_failed:{reason}",
                        "action": "Preserved current valid workflow topology",
                    }
                )
                nxt = copy.deepcopy(current_workflow)
            else:
                nxt["version"] = int(current_workflow.get("version", 1)) + 1

        diff = {
            "step": step,
            "timestamp": time.time(),
            "from_version": int(current_workflow.get("version", 1)),
            "to_version": int(nxt.get("version", 1)),
            "mutated": len(mutations) > 0,
            "node_count_before": len(current_workflow.get("nodes", [])),
            "node_count_after": len(nodes),
            "telemetry": telemetry.to_dict(),
            "round_speedup": eval_metrics.get("speedup", 1.0),
            "improved": improved,
            "mutations": mutations,
        }
        self._persist_snapshots(step, nxt, diff)
        return nxt, diff

    def _insert_prefilter_probes(
        self, nodes: list[dict[str, Any]], probe_gpus: int = 2
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        probe_ids: list[str] = []
        explore_ids = {n["id"] for n in nodes if n.get("type") == "explore"}

        for n in nodes:
            if n.get("type") == "explore":
                out.append(n)
                idx = n["id"].rsplit("_", 1)[-1]
                pid = f"probe_{idx}"
                probe_ids.append(pid)
                out.append(
                    {
                        "id": pid,
                        "role": f"{probe_gpus}-GPU Speculative Parity & Throughput Probe #{idx}",
                        "type": "probe",
                        "depends_on": [n["id"]],
                        "resources": {
                            "gpus": probe_gpus,
                            "affinity": "nvlink_pair" if probe_gpus == 2 else "none",
                            "timeout_s": 120,
                            "mem_gb": probe_gpus * 20,
                            "est_duration_s": 2.5,
                        },
                        "scope_globs": list(n.get("scope_globs", ["kernels/*.py"])),
                    }
                )
            elif n.get("type") in ("merge", "verify"):
                deps = [d for d in n.get("depends_on", []) if d not in explore_ids]
                if n.get("type") == "merge":
                    deps.extend(probe_ids)
                elif not deps:
                    deps.extend(probe_ids)
                n["depends_on"] = deps
                out.append(n)
            else:
                out.append(n)
        return out

    def _partition_scopes(self, nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        partitions = self._discover_scope_partitions()
        explore_idx = 0
        branch_scopes: dict[str, list[str]] = {}
        for n in nodes:
            if n.get("type") == "explore":
                role_label, globs = partitions[explore_idx % len(partitions)]
                n["role"] = f"{role_label} #{explore_idx}"
                n["scope_globs"] = list(globs)
                branch_scopes[n["id"]] = list(globs)
                explore_idx += 1

        for n in nodes:
            if n.get("type") == "probe":
                for dep in n.get("depends_on", []):
                    if dep in branch_scopes:
                        n["scope_globs"] = list(branch_scopes[dep])
        return nodes

    @staticmethod
    def _remerge_coupled_scopes(nodes: list[dict[str, Any]]) -> bool:
        """Coalesce adjacent disjoint scopes when isolated module optimization saturates."""
        explores = [n for n in nodes if n.get("type") == "explore"]
        if len(explores) < 2:
            return False
        all_globs: list[str] = []
        for n in explores:
            for g in n.get("scope_globs", []):
                if g not in all_globs:
                    all_globs.append(g)
        if len(all_globs) < 2:
            return False
        changed = False
        branch_scopes: dict[str, list[str]] = {}
        for idx, n in enumerate(explores):
            cur = list(n.get("scope_globs", []))
            partner = explores[(idx + 1) % len(explores)]
            merged = list(dict.fromkeys(cur + list(partner.get("scope_globs", []))))
            if len(merged) > len(cur):
                n["scope_globs"] = merged
                changed = True
            branch_scopes[n["id"]] = n["scope_globs"]
        if changed:
            for n in nodes:
                if n.get("type") == "probe":
                    for dep in n.get("depends_on", []):
                        if dep in branch_scopes:
                            n["scope_globs"] = list(branch_scopes[dep])
        return changed

    def _resize_fork_width(self, nodes: list[dict[str, Any]], target_k: int) -> list[dict[str, Any]]:
        partitions = self._discover_scope_partitions()
        plan_nodes = [n for n in nodes if n.get("type") == "plan"]
        root_id = plan_nodes[0]["id"] if plan_nodes else "plan_root"

        existing_probes = [n for n in nodes if n.get("type") == "probe"]
        probe_gpus = int(existing_probes[0]["resources"].get("gpus", 2)) if existing_probes else 2
        probe_aff = str(existing_probes[0]["resources"].get("affinity", "nvlink_pair")) if existing_probes else "nvlink_pair"

        new_explores: list[dict[str, Any]] = []
        new_probes: list[dict[str, Any]] = []
        probe_ids: list[str] = []

        for idx in range(target_k):
            role_label, globs = partitions[idx % len(partitions)]
            eid = f"explore_{idx}"
            pid = f"probe_{idx}"
            probe_ids.append(pid)
            new_explores.append(
                {
                    "id": eid,
                    "role": f"{role_label} #{idx}",
                    "type": "explore",
                    "depends_on": [root_id],
                    "resources": {
                        "gpus": 0,
                        "affinity": "none",
                        "timeout_s": 120,
                        "mem_gb": 4,
                        "est_duration_s": 2.4,
                    },
                    "scope_globs": list(globs),
                }
            )
            new_probes.append(
                {
                    "id": pid,
                    "role": f"{probe_gpus}-GPU Speculative Probe #{idx}",
                    "type": "probe",
                    "depends_on": [eid],
                    "resources": {
                        "gpus": probe_gpus,
                        "affinity": probe_aff,
                        "timeout_s": 140,
                        "mem_gb": probe_gpus * 20,
                        "est_duration_s": 2.8,
                    },
                    "scope_globs": list(globs),
                }
            )

        tail_nodes: list[dict[str, Any]] = []
        for n in nodes:
            if n.get("type") in ("plan", "explore", "probe"):
                continue
            if n.get("type") == "merge":
                n["depends_on"] = list(probe_ids)
            tail_nodes.append(n)

        return [*plan_nodes, *new_explores, *new_probes, *tail_nodes]

    def _persist_snapshots(
        self, step: int, workflow_dict: dict[str, Any], diff: dict[str, Any]
    ) -> None:
        save_yaml_file(self.workflow_path, workflow_dict)

        yaml_name = f"workflow_step_{step:03d}.yaml"
        diff_name = f"workflow_diff_{step:03d}.json"

        save_yaml_file(self.repo_history_dir / yaml_name, workflow_dict)
        (self.repo_history_dir / diff_name).write_text(json.dumps(diff, indent=2), encoding="utf-8")

        save_yaml_file(self.run_history_dir / yaml_name, workflow_dict)
        (self.run_history_dir / diff_name).write_text(json.dumps(diff, indent=2), encoding="utf-8")
