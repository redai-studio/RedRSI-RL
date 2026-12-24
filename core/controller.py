"""Stateful Infra-RSI Controller (`core/controller.py`).

Orchestrates closed-loop Recursive Self-Improvement over a target Git repository:
  - Auto-detects `Relax` Runtime Autotune Server (`ONLINE` hot-swap + 5-tier autotune
    vs `OFFLINE` process evaluation mode).
  - Synthesizes task evaluators via `PlanAgent` when given natural-language specs.
  - Executes multi-agent `workflow/workflow.yaml` via `DAGResourceScheduler` (2D Buddy
    GPU slices, isolated worktrees/ports/Triton caches, speculative rung preemption,
    8-GPU gang barrier, and 3-way `WorktreeMVCC` merge).
  - Mutates `workflow/workflow.yaml` in closed loop via `WorkflowEvolver` ($\\mathbf{\\Psi}_t \\rightarrow G_{t+1}$).
  - Supports context-preserving **Pause**, **Resume**, and **Live Human Instruction Injection**.
"""
from __future__ import annotations

import dataclasses
import getpass
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from codex_api.client import CodexClient, CodexConfig
from core.dag_scheduler import DAGNode, DAGResourceScheduler, ExecutionNamespace
from core.memory_bank import MemoryBank
from core.metrics_schema import load_metrics_schema, save_metrics_schema
from core.relax_autotune import DEFAULT_RELAX_URL, RelaxAutotuneClient
from core.sample_repo import ensure_sample_target_repo
from core.workflow_evolver import WorkflowEvolver
from core.yaml_lite import load_yaml_file, save_yaml_file
from evaluation.base_evaluator import validate_eval_contract
from evaluation.gate_runner import (
    execute_gate_chain,
    execute_single_gate,
    is_goal_instruction,
    stage_manual_gate_into_run,
    strip_goal_prefix,
)
from evaluation.plan_agent import PlanAgent, _normalize_agent_stages, plan_stages_with_agent


@dataclass
class RSIRunConfig:
    """Complete configuration for an Infra-RSI campaign."""

    run_id: str = ""
    task_name: str = ""
    author: str = ""
    recipe: str = ""
    target_repo: str = ""
    eval_script: str = "evaluation/eval_dapo_math500.py"
    eval_prompt: str = ""
    gate_scripts: list[str] = field(default_factory=list)
    workflow_path: str = ""
    reset_default_workflow: bool = False
    enable_self_evolution: bool = True
    max_steps: int = 4
    gpu_ids: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4, 5, 6, 7])
    max_parallel_agents: int = 4
    relax_server_url: str = field(
        default_factory=lambda: os.environ.get("RELAX_AUTOTUNE_SERVER", DEFAULT_RELAX_URL)
    )
    relax_bearer_token: str = field(
        default_factory=lambda: os.environ.get("RELAX_BEARER_TOKEN", "")
    )
    codex_mode: str = "auto"
    codex_model: str = field(
        default_factory=lambda: os.environ.get("CODEX_MODEL", "gpt-5.4")
    )
    codex_api_key: str = field(
        default_factory=lambda: os.environ.get("CODEX_API_KEY")
        or os.environ.get("OPENAI_API_KEY", "")
    )
    codex_base_url: str = field(
        default_factory=lambda: os.environ.get("CODEX_BASE_URL", "https://api.openai.com/v1")
    )
    codex_proxy: str = field(
        default_factory=lambda: os.environ.get("CODEX_PROXY")
        or os.environ.get("HTTPS_PROXY", "")
    )
    logs_root: str = "logs"
    step_delay_s: float = 0.05
    pause_after_step: int = 0  # Optional deterministic pause hook (e.g. pause after step N)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        if d.get("codex_api_key"):
            k = d["codex_api_key"]
            d["codex_api_key"] = f"{k[:4]}...{k[-4:]}" if len(k) > 8 else "***"
        return d


def send_control_command(
    run_dir: str | Path,
    action: str,
    *,
    instruction: str = "",
    sticky: bool = False,
    gate_spec: dict[str, Any] | None = None,
    gate_mode: str = "append",
    source: str = "cli",
) -> dict[str, Any]:
    """Append `pause`, `stop`, `resume`, `inject`, or `inject_gate` command to `control_inbox.jsonl`."""
    r_dir = Path(run_dir).resolve()
    if not r_dir.exists():
        raise FileNotFoundError(f"Run directory does not exist: {r_dir}")

    msg: dict[str, Any] = {
        "timestamp": time.time(),
        "action": action,
        "instruction": instruction.strip(),
        "sticky": sticky,
        "source": source,
    }
    if gate_spec is not None:
        msg["gate_spec"] = gate_spec
        msg["gate_mode"] = gate_mode

    inbox = r_dir / "control_inbox.jsonl"
    with inbox.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(msg, ensure_ascii=False) + "\n")

    # Also reflect immediate metadata if run is currently paused/idle/running
    state_file = r_dir / "state.json"
    if state_file.exists():
        try:
            state = json.loads(state_file.read_text(encoding="utf-8"))
            if action == "inject" and instruction.strip():
                queued = list(state.get("queued_steering", []))
                queued.append(instruction.strip())
                state["queued_steering"] = queued
                state["updated_at"] = time.time()
                state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
                events_file = r_dir / "events.jsonl"
                with events_file.open("a", encoding="utf-8") as ef:
                    ef.write(
                        json.dumps(
                            {
                                "timestamp": time.time(),
                                "type": "human_steering_queued",
                                "source": source,
                                "instruction": instruction.strip(),
                            }
                        )
                        + "\n"
                    )
            elif action == "inject_gate" and gate_spec is not None:
                queued_g = list(state.get("queued_gates", []))
                queued_g.append({"mode": gate_mode, "gate": gate_spec})
                state["queued_gates"] = queued_g
                if state.get("status") != "running":
                    cur_gates = list(state.get("active_gates", []))
                    if gate_mode == "replace":
                        cur_gates = [gate_spec]
                    else:
                        cur_gates.append(gate_spec)
                    state["active_gates"] = cur_gates
                state["updated_at"] = time.time()
                state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
                events_file = r_dir / "events.jsonl"
                with events_file.open("a", encoding="utf-8") as ef:
                    ef.write(
                        json.dumps(
                            {
                                "timestamp": time.time(),
                                "type": "gate_injection_queued",
                                "source": source,
                                "gate_mode": gate_mode,
                                "gate_name": gate_spec.get("name"),
                                "gate_kind": gate_spec.get("kind"),
                                "gate_path": gate_spec.get("path"),
                            }
                        )
                        + "\n"
                    )
            elif action in ("pause", "stop") and state.get("status") == "running":
                state["pause_requested"] = True
                if action == "stop":
                    state["stop_requested"] = True
                state["updated_at"] = time.time()
                state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
        except Exception:
            pass
    return msg


def inject_gate_into_run(
    run_dir: str | Path,
    *,
    gate_path: str = "",
    gate_code: str = "",
    gate_filename: str = "",
    goal: str = "",
    mode: str = "append",
    execute_now: bool = True,
    source: str = "cli",
) -> dict[str, Any]:
    """Stage a `/goal` agent-synthesized gate or human `.sh`/`.py` gate into `run_dir`,
    optionally execute an immediate live verification against `target_repo`, and enqueue it."""
    r_dir = Path(run_dir).resolve()
    if not r_dir.exists():
        raise FileNotFoundError(f"Run directory does not exist: {r_dir}")

    norm_mode = "replace" if str(mode).lower() == "replace" else "append"
    state_p = r_dir / "state.json"
    cfg_p = r_dir / "config.json"
    st_data: dict[str, Any] = json.loads(state_p.read_text(encoding="utf-8")) if state_p.is_file() else {}
    cfg_data: dict[str, Any] = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}

    target_repo_str = str(st_data.get("target_repo") or cfg_data.get("target_repo") or "")
    target_repo = Path(target_repo_str).resolve() if target_repo_str else None
    baseline_metrics = dict(st_data.get("baseline_metrics") or {})

    clean_goal = strip_goal_prefix(goal)
    if clean_goal:
        if target_repo is None or not target_repo.exists():
            raise ValueError("Cannot synthesize /goal gate without a valid target_repo in run folder")
        codex_mode = str(cfg_data.get("codex_mode") or os.environ.get("CODEX_MODE", "auto"))
        codex_model = str(cfg_data.get("codex_model") or os.environ.get("CODEX_MODEL", "gpt-5.4"))
        plan_agent = PlanAgent(
            codex_client=CodexClient(CodexConfig(mode=codex_mode, model=codex_model)),
            evaluation_root=r_dir / "gates",
        )
        synth = plan_agent.synthesize(clean_goal, target_repo)
        gate_spec: dict[str, Any] = {
            "gate_id": f"agent_goal_{synth.task_slug}",
            "kind": "agent_goal",
            "format": "py",
            "name": f"/goal ({synth.task_slug})",
            "goal": clean_goal,
            "path": synth.eval_suite_path,
            "original_path": f"/goal: {clean_goal[:80]}",
            "generated_files": synth.generated_files,
            "parity_tol": synth.parity_tol,
            "target_speedup": synth.target_speedup,
            "source": source,
            "injected_at": time.time(),
        }
    else:
        gate_spec = stage_manual_gate_into_run(
            r_dir,
            source_path=gate_path if gate_path.strip() else None,
            inline_code=gate_code,
            filename=gate_filename,
            source=source,
        )

    cur_phase = str(st_data.get("current_phase") or "auto")
    live_exec: dict[str, Any] | None = None
    if execute_now and target_repo is not None and target_repo.exists():
        live_exec = execute_single_gate(
            gate_spec,
            target_repo,
            target_repo=target_repo,
            run_dir=r_dir,
            rung="full",
            phase=cur_phase,
            baseline_metrics=baseline_metrics,
        )

    ctrl_msg = send_control_command(
        r_dir,
        "inject_gate",
        gate_spec=gate_spec,
        gate_mode=norm_mode,
        source=source,
    )
    return {
        "ok": True,
        "run_dir": str(r_dir),
        "mode": norm_mode,
        "gate": gate_spec,
        "live_exec": live_exec,
        "control": ctrl_msg,
    }


class RSIController:
    """Lifecycle-managed Recursive Self-Improvement runner."""

    def __init__(
        self,
        config: RSIRunConfig,
        *,
        resumed_checkpoint: dict[str, Any] | None = None,
    ) -> None:
        self.config = config
        if not self.config.run_id:
            ts = time.strftime("%Y%m%d_%H%M%S")
            stem = Path(self.config.eval_script or "custom").stem.replace("eval_", "")
            self.config.run_id = f"rsi_{stem}_{ts}"

        logs_base = Path(self.config.logs_root)
        if not logs_base.is_absolute():
            logs_base = REPO_ROOT / logs_base
        self.run_dir = (logs_base / self.config.run_id).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "workflow_history").mkdir(parents=True, exist_ok=True)

        # Resolve or create target Git repository
        if not self.config.target_repo:
            stem = Path(self.config.eval_script or "sample").stem.replace("eval_", "")
            default_repo = logs_base / "sample_repos" / f"{stem}_{self.config.run_id}"
            self.target_repo = ensure_sample_target_repo(default_repo, scenario_name=stem)
            self.config.target_repo = str(self.target_repo)
        else:
            t_path = Path(self.config.target_repo)
            if not t_path.is_absolute():
                t_path = (REPO_ROOT / t_path).resolve()
            if not (t_path / ".git").exists():
                self.target_repo = ensure_sample_target_repo(t_path, scenario_name="custom_repo")
            else:
                self.target_repo = t_path.resolve()
            self.config.target_repo = str(self.target_repo)

        # Resolve seed workflow YAML (`--workflow <custom.yaml>` or default `workflow/default_workflow.yaml`)
        # and initialize an isolated per-run evolving copy at `<run_dir>/workflow.yaml`.
        default_wf = (REPO_ROOT / "workflow" / "default_workflow.yaml").resolve()
        legacy_active_wf = (REPO_ROOT / "workflow" / "workflow.yaml").resolve()
        raw_wf_arg = (self.config.workflow_path or "").strip()

        if not raw_wf_arg:
            seed_wf = default_wf
        else:
            cand_p = Path(raw_wf_arg).expanduser()
            if not cand_p.is_absolute():
                cwd_cand = (Path.cwd() / cand_p).resolve()
                cand_p = cwd_cand if cwd_cand.is_file() else (REPO_ROOT / cand_p).resolve()
            else:
                cand_p = cand_p.resolve()

            if cand_p == legacy_active_wf and (self.config.reset_default_workflow or not cand_p.is_file()):
                seed_wf = default_wf
            elif resumed_checkpoint and (self.run_dir / "seed_workflow.yaml").is_file() and not cand_p.is_file():
                seed_wf = (self.run_dir / "seed_workflow.yaml").resolve()
            else:
                if not cand_p.is_file():
                    raise FileNotFoundError(
                        f"Specified --workflow YAML file does not exist: {raw_wf_arg}"
                    )
                seed_wf = cand_p

        # Validate seed workflow structure & node resource tuples upfront
        seed_wf_dict = load_yaml_file(seed_wf)
        if not isinstance(seed_wf_dict, dict) or not isinstance(seed_wf_dict.get("nodes"), list) or not seed_wf_dict["nodes"]:
            raise ValueError(f"Workflow YAML {seed_wf} must define a non-empty `nodes:` list")
        for raw_node in seed_wf_dict["nodes"]:
            DAGNode.from_dict(raw_node)

        self.seed_workflow_path: Path = seed_wf
        self.workflow_path: Path = (self.run_dir / "workflow.yaml").resolve()
        if not resumed_checkpoint or not self.workflow_path.is_file():
            shutil.copy2(self.seed_workflow_path, self.run_dir / "seed_workflow.yaml")
            shutil.copy2(self.seed_workflow_path, self.workflow_path)

        # Initialize dual-backend MemoryBank (JSON verl/slime bank + optional Memory Skill)
        self.memory_bank = MemoryBank(run_dir=self.run_dir)
        # Ensure launch-time metrics_schema.json exists for WebUI contract
        if not (self.run_dir / "metrics_schema.json").is_file():
            env_schema_raw = os.environ.get("REDRSI_LAUNCH_METRICS_SCHEMA", "").strip()
            launch_schema = None
            if env_schema_raw:
                try:
                    launch_schema = json.loads(env_schema_raw)
                except Exception:
                    launch_schema = None
            if not isinstance(launch_schema, dict):
                launch_schema = load_metrics_schema(
                    self.run_dir,
                    state={"task_name": self.config.task_name, "recipe": self.config.eval_script},
                )
            save_metrics_schema(self.run_dir, launch_schema)

        # Initialize CodexClient with persistent session_history.jsonl
        self.session_file = self.run_dir / "session_history.jsonl"
        self.control_inbox_file = self.run_dir / "control_inbox.jsonl"
        self.codex = CodexClient(
            CodexConfig(
                mode=self.config.codex_mode,
                model=self.config.codex_model,
                api_key=self.config.codex_api_key,
                base_url=self.config.codex_base_url,
                proxy=self.config.codex_proxy,
                session_file=str(self.session_file),
                control_inbox_file=None,  # Controller mediates inbox for pause/resume/inject
            )
        )

        # Initialize Relax Runtime Autotune client
        self.relax_client = RelaxAutotuneClient(
            server_url=self.config.relax_server_url,
            bearer_token=self.config.relax_bearer_token,
            fallback_inbox_dir=self.run_dir / "relax_inbox",
        )

        # Initialize DAG scheduler & Workflow evolver
        self.scheduler = DAGResourceScheduler(
            target_repo=self.target_repo,
            run_dir=self.run_dir,
            gpu_pool=self.config.gpu_ids,
            max_parallel_agents=self.config.max_parallel_agents,
        )
        self.evolver = WorkflowEvolver(
            workflow_path=self.workflow_path,
            repo_history_dir=self.run_dir / "workflow_history",
            run_history_dir=self.run_dir / "workflow_history",
            target_repo=self.target_repo,
        )

        self._pause_requested = False
        self._stop_requested = False
        self._consumed_control_lines = 0
        self.start_step = 1
        self.baseline_metrics: dict[str, Any] = {}
        self.best_metrics: dict[str, Any] = {}
        self.working_metrics: dict[str, Any] = {}
        head_sha = self.scheduler.mvcc.get_head_commit()
        self.base_commit: str = head_sha
        self.working_commit: str = head_sha
        self.verified_best_commit: str = ""
        self.best_commit: str = head_sha
        self.experience_bank: list[dict[str, Any]] = []
        self.steering_history: list[str] = []
        self.active_gates: list[dict[str, Any]] = []
        self.stage_plan: dict[str, Any] = {"determined_by": "pending_agent_planning", "stages": []}
        self.stage_index: int = 0
        self._rounds_in_stage: int = 0
        self.current_phase: str = "auto"
        self.all_gantt_steps: list[dict[str, Any]] = []

        if not self.config.author:
            self.config.author = (
                os.environ.get("RELAX_RSI_AUTHOR")
                or os.environ.get("REDRSI_AUTHOR")
                or getpass.getuser()
            )
        if not self.config.task_name:
            self.config.task_name = self.config.recipe or Path(self.config.eval_script or "custom").stem.replace("eval_", "")

        (self.run_dir / "config.json").write_text(
            json.dumps(self.config.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        if resumed_checkpoint:
            self._restore_from_checkpoint(resumed_checkpoint)

    @classmethod
    def from_resume(
        cls,
        run_id_or_dir: str | Path,
        *,
        logs_root: str | Path = "logs",
        extra_steps: int = 0,
    ) -> "RSIController":
        """Reload an existing paused/interrupted run from `checkpoint.json` or `state.json`."""
        cand = Path(run_id_or_dir)
        if cand.exists() and cand.is_dir():
            r_dir = cand.resolve()
        else:
            base = Path(logs_root)
            if not base.is_absolute():
                base = REPO_ROOT / base
            r_dir = (base / str(run_id_or_dir)).resolve()
            if not r_dir.exists():
                for fallback_root in (REPO_ROOT / "runs", REPO_ROOT / "logs"):
                    alt = (fallback_root / str(run_id_or_dir)).resolve()
                    if alt.exists() and alt.is_dir():
                        r_dir = alt
                        break

        ckpt_file = r_dir / "checkpoint.json"
        state_file = r_dir / "state.json"
        if ckpt_file.exists():
            ckpt = json.loads(ckpt_file.read_text(encoding="utf-8"))
        elif state_file.exists():
            ckpt = json.loads(state_file.read_text(encoding="utf-8"))
        else:
            raise FileNotFoundError(f"No checkpoint.json or state.json found in {r_dir}")

        cfg_raw = dict(ckpt.get("config", {}))
        cfg_raw.pop("codex_api_key", None)
        cfg_raw["pause_after_step"] = 0  # Clear one-shot pause trigger on resume
        cfg = RSIRunConfig(**{k: v for k, v in cfg_raw.items() if k in RSIRunConfig.__dataclass_fields__})
        if extra_steps > 0:
            cfg.max_steps += extra_steps
        return cls(cfg, resumed_checkpoint=ckpt)

    def _restore_from_checkpoint(self, ckpt: dict[str, Any]) -> None:
        self.start_step = int(ckpt.get("next_step", int(ckpt.get("current_step", 0)) + 1))
        self.baseline_metrics = dict(ckpt.get("baseline_metrics", {}))
        self.best_metrics = dict(ckpt.get("best_metrics", {}))
        self.working_metrics = dict(ckpt.get("working_metrics", self.best_metrics))
        self.base_commit = str(ckpt.get("base_commit", self.base_commit))
        self.best_commit = str(ckpt.get("best_commit", self.best_commit))
        self.working_commit = str(ckpt.get("working_commit", self.best_commit))
        self.verified_best_commit = str(
            ckpt.get(
                "verified_best_commit",
                self.best_commit if self.best_metrics.get("accepted", False) else "",
            )
        )
        self._consumed_control_lines = int(ckpt.get("consumed_control_lines", 0))
        self.steering_history = list(ckpt.get("steering_history", []))
        self.active_gates = [dict(g) for g in (ckpt.get("active_gates") or []) if isinstance(g, dict)]
        if isinstance(ckpt.get("stage_plan"), dict) and ckpt["stage_plan"].get("stages"):
            self.stage_plan = dict(ckpt["stage_plan"])
        self.stage_index = min(
            max(0, int(ckpt.get("stage_index", 0))),
            max(0, len(self.stage_plan.get("stages", [])) - 1),
        )
        self._rounds_in_stage = int(ckpt.get("rounds_in_stage", 0))
        self.current_phase = str(ckpt.get("current_phase") or self._active_stage()["id"])
        if ckpt.get("seed_workflow_path"):
            sp = Path(str(ckpt["seed_workflow_path"]))
            if sp.is_file():
                self.seed_workflow_path = sp.resolve()
        for q_instr in ckpt.get("queued_steering", []) or []:
            if str(q_instr).strip():
                self.codex.inject_steering(str(q_instr).strip(), source="checkpoint_restore", sticky=True)

        exp_file = self.run_dir / "experience_bank.json"
        if exp_file.exists():
            try:
                self.experience_bank = json.loads(exp_file.read_text(encoding="utf-8"))
            except Exception:
                self.experience_bank = list(ckpt.get("experience_bank", []))

        gantt_file = self.run_dir / "dag_gantt.json"
        if gantt_file.exists():
            try:
                g_data = json.loads(gantt_file.read_text(encoding="utf-8"))
                self.all_gantt_steps = list(g_data.get("steps", []))
            except Exception:
                pass

        saved_wf = self.run_dir / "active_workflow_checkpoint.yaml"
        if saved_wf.exists():
            shutil.copy2(saved_wf, self.workflow_path)

    # ------------------------------------------------------------------
    # Logging, Events, Control Inbox, & State Checkpointing
    # ------------------------------------------------------------------
    def _save_node_detail(self, step: int, node_id: str, detail: dict[str, Any]) -> None:
        """Persist per-node execution details for ComfyUI-style Workflow Canvas inspector."""
        try:
            nd_dir = self.run_dir / "node_details"
            nd_dir.mkdir(parents=True, exist_ok=True)
            safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(node_id))
            (nd_dir / f"step_{step:03d}_{safe_id}.json").write_text(
                json.dumps(detail, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except Exception:
            pass

    def _log_event(self, event_type: str, **payload: Any) -> None:
        rec = {
            "timestamp": time.time(),
            "run_id": self.config.run_id,
            "type": event_type,
            **payload,
        }
        with (self.run_dir / "events.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _poll_control_inbox(self) -> None:
        if not self.control_inbox_file.exists():
            return
        lines = self.control_inbox_file.read_text(encoding="utf-8").splitlines()
        while self._consumed_control_lines < len(lines):
            raw = lines[self._consumed_control_lines].strip()
            self._consumed_control_lines += 1
            if not raw:
                continue
            try:
                cmd = json.loads(raw)
            except json.JSONDecodeError:
                continue

            action = str(cmd.get("action", "")).lower()
            source = str(cmd.get("source", "external"))
            if action == "pause":
                self._pause_requested = True
                self._log_event("pause_requested", source=source)
            elif action == "stop":
                self._stop_requested = True
                self._pause_requested = True
                self._log_event("stop_requested", source=source)
            elif action == "resume":
                self._pause_requested = False
                self._stop_requested = False
                self._log_event("resume_signal_received", source=source)
            elif action == "inject":
                instr = str(cmd.get("instruction", "")).strip()
                if instr:
                    if is_goal_instruction(instr):
                        clean_goal = strip_goal_prefix(instr)
                        if clean_goal:
                            self._synthesize_and_apply_goal_gate(clean_goal, mode="replace", source=source)
                    else:
                        self.codex.inject_steering(
                            instr,
                            source=source,
                            sticky=bool(cmd.get("sticky", True)),
                        )
                        self.steering_history.append(instr)
                        self._log_event("human_injected", source=source, instruction=instr)
            elif action == "inject_gate":
                g_spec = cmd.get("gate_spec")
                g_mode = str(cmd.get("gate_mode", "append")).lower()
                if isinstance(g_spec, dict) and g_spec.get("path"):
                    self._apply_injected_gate(g_spec, mode=g_mode, source=source)
            elif action == "repair_gate":
                fb = str(cmd.get("instruction", "") or cmd.get("feedback", "")).strip()
                if fb:
                    self._repair_active_goal_gate(feedback=fb, source=source)

    def _synthesize_and_apply_goal_gate(
        self, clean_goal: str, *, mode: str = "replace", source: str = "plan_agent"
    ) -> dict[str, Any]:
        plan_agent = PlanAgent(
            codex_client=self.codex,
            evaluation_root=self.run_dir / "gates",
        )
        synth = plan_agent.synthesize(clean_goal, self.target_repo)
        if synth.stages:
            self.stage_plan = {
                "determined_by": synth.stage_strategy,
                "stages": list(synth.stages),
            }
            self.stage_index = 0
            self.current_phase = self._active_stage()["id"]
        gate_spec = {
            "gate_id": f"agent_goal_{synth.task_slug}",
            "kind": "agent_goal",
            "format": "py",
            "name": f"/goal ({synth.task_slug})",
            "goal": clean_goal,
            "path": synth.eval_suite_path,
            "original_path": f"/goal: {clean_goal[:80]}",
            "generated_files": synth.generated_files,
            "parity_tol": synth.parity_tol,
            "target_speedup": synth.target_speedup,
            "source": source,
            "injected_at": time.time(),
        }
        self._log_event(
            "plan_agent_synthesized",
            task_slug=synth.task_slug,
            eval_suite_path=synth.eval_suite_path,
            generated_files=synth.generated_files,
            parity_tol=synth.parity_tol,
        )
        self._apply_injected_gate(gate_spec, mode=mode, source=source)
        return gate_spec

    def _working_diff_stat(self, max_chars: int = 1800) -> str:
        """Return compact `git diff --stat` between `base_commit` and `working_commit`."""
        if not self.base_commit or not self.working_commit or self.base_commit == self.working_commit:
            return "(no working commits beyond base_commit yet)"
        proc = subprocess.run(
            ["git", "diff", "--stat", self.base_commit, self.working_commit],
            cwd=str(self.target_repo),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()[:max_chars]
        return "(diff stat unavailable)"

    def _repair_active_goal_gate(
        self,
        *,
        feedback: str,
        source: str = "auto_feedback",
        execution_evidence: str = "",
        kind: str = "infra_repair",
    ) -> dict[str, Any] | None:
        """Route execution/stage-evolver/human gate feedback back to PlanAgent to repair or co-evolve its gate."""
        goal_gate = next(
            (g for g in self.active_gates if g.get("kind") == "agent_goal" and g.get("path")),
            None,
        )
        if goal_gate is None:
            self._log_event(
                "plan_agent_gate_repair_skipped",
                source=source,
                reason="no_active_agent_goal_gate",
                feedback=feedback[:300],
            )
            return None

        gate_dir = Path(str(goal_gate["path"])).resolve().parent
        goal_prompt = str(goal_gate.get("goal") or self.config.eval_prompt or self.config.task_name)
        plan_agent = PlanAgent(
            codex_client=self.codex,
            evaluation_root=self.run_dir / "gates",
        )
        enriched_evidence = execution_evidence or ""
        diff_stat = self._working_diff_stat()
        if diff_stat and "WORKING_COMMIT_DIFF_STAT" not in enriched_evidence:
            enriched_evidence = (
                f"WORKING_COMMIT_DIFF_STAT ({self.base_commit[:10]}..{self.working_commit[:10]}):\n"
                f"{diff_stat}\n\n{enriched_evidence}"
            ).strip()
        try:
            res = plan_agent.repair_gate(
                gate_dir=gate_dir,
                goal_prompt=goal_prompt,
                target_repo=self.target_repo,
                feedback=feedback,
                execution_evidence=enriched_evidence,
            )
        except Exception as exc:
            self._log_event(
                "plan_agent_gate_repair_error",
                source=source,
                kind=kind,
                error=str(exc)[:500],
                feedback=feedback[:300],
            )
            return None
        if kind == "stage_upgrade":
            self._gate_upgrade_count = getattr(self, "_gate_upgrade_count", 0) + 1
            self._stage_saturated_streak = 0
        else:
            self._gate_repair_count = getattr(self, "_gate_repair_count", 0) + 1
        self._consecutive_smoke_failures = 0
        self._log_event(
            "plan_agent_gate_repaired",
            source=source,
            kind=kind,
            repair_count=getattr(self, "_gate_repair_count", 0),
            upgrade_count=getattr(self, "_gate_upgrade_count", 0),
            repaired=bool(res.get("repaired")),
            repaired_files=res.get("repaired_files", []),
            syntax_errors=res.get("syntax_errors", []),
            feedback=feedback[:400],
            summary=str(res.get("summary", ""))[:500],
        )
        return res

    def _audit_active_goal_gate_contract(self, *, source: str = "auto_contract_validator") -> bool:
        """Validate active `agent_goal` gate against GATE_CONTRACT_SPEC; auto-repair on violation."""
        goal_gate = next(
            (g for g in self.active_gates if g.get("kind") == "agent_goal" and g.get("path")),
            None,
        )
        if goal_gate is None:
            return False
        gate_dir = Path(str(goal_gate["path"])).resolve().parent
        violations = PlanAgent.validate_gate_contract(gate_dir)
        if not violations:
            return False
        self._log_event(
            "gate_contract_violation_detected",
            source=source,
            gate_dir=str(gate_dir),
            violations=violations,
        )
        feedback = (
            "AUTOMATED GATE CONTRACT VALIDATOR DETECTED STRUCTURAL VIOLATIONS:\n- "
            + "\n- ".join(violations)
            + "\nFix EVERY violation so standard CLI invocation (`--repo-path <dir> --rung <rung> --phase <phase> --json`) "
            "executes real checks/training autonomously by default without requiring extra flags."
        )
        self._repair_active_goal_gate(
            feedback=feedback,
            source=source,
            execution_evidence="\n".join(violations),
            kind="infra_repair",
        )
        return True

    def _maybe_auto_repair_goal_gate(
        self,
        *,
        step: int,
        eval_metrics: dict[str, Any],
        completed_nodes: dict[str, Any],
        improved: bool,
        stage_evolver_result: dict[str, Any] | None = None,
    ) -> None:
        """Automatically feed contract violations, stage-saturation deadlocks, or smoke failures back to PlanAgent."""
        if not any(g.get("kind") == "agent_goal" for g in self.active_gates):
            return
        se_res = stage_evolver_result or {}
        if se_res.get("decision") == "evolve_gate":
            # StageEvolver already triggered PlanAgent co-evolution this step.
            self._stage_saturated_streak = 0
            return

        # Path 0: Automated Gate Contract Violation check (e.g. hidden `--produce` opt-in flag)
        if getattr(self, "_gate_repair_count", 0) < 4 and self._audit_active_goal_gate_contract(
            source="auto_contract_validator"
        ):
            return

        # Path B: Stall-Triggered Code-Gate Co-Evolution.
        # When 0->1 working commits have accumulated and the current stage's subgates pass
        # repeatedly without advancing toward final acceptance, the early placeholder gate
        # is likely saturated (e.g., stub perf/full rejection) and must co-evolve with the repo.
        cur_stage_ok = bool(eval_metrics.get("stage_accepted", False))
        cur_final_ok = bool(eval_metrics.get("final_accepted", eval_metrics.get("accepted", False)))
        if cur_stage_ok and not cur_final_ok and not improved:
            self._stage_saturated_streak = getattr(self, "_stage_saturated_streak", 0) + 1
        else:
            self._stage_saturated_streak = 0

        upgrade_count = getattr(self, "_gate_upgrade_count", 0)
        se_reason = str(se_res.get("reason") or "")
        gate_stall_markers = (
            "无条件拒绝",
            "占位",
            "无成功路径",
            "placeholder",
            "stub",
            "eval_suite",
            "门禁",
            "门控",
            "perf_ok",
            "full rung",
            "full/final",
        )
        has_working_code = bool(self.base_commit and self.working_commit and self.base_commit != self.working_commit)
        if (
            not improved
            and not cur_final_ok
            and has_working_code
            and upgrade_count < 6
            and (
                (self._stage_saturated_streak >= 2 and self._rounds_in_stage >= 3)
                or (self._rounds_in_stage >= 2 and any(m in se_reason for m in gate_stall_markers))
            )
        ):
            feedback = (
                f"Step {step}: Code-Gate Co-Evolution triggered in stage `{self.current_phase}` "
                f"(rounds_in_stage={self._rounds_in_stage}, stage_accepted={cur_stage_ok}, final_accepted=False). "
                "The target repository has accumulated real implementation commits on working_commit, "
                "but the generated gate suite is still saturated or unconditionally rejecting full/perf verification. "
                "Inspect the newly added training/evaluation scripts in the target repository and upgrade the gate "
                "scripts (`01_smoke*`, `02_*`, `03_perf*`, `eval_suite.py`) to exercise real end-to-end training "
                "and final acceptance verification without weakening any scientific acceptance criteria."
            )
            self._repair_active_goal_gate(
                feedback=feedback,
                source="auto_stage_coevolution",
                execution_evidence=f"stage_evolver_reason: {se_reason}",
                kind="stage_upgrade",
            )
            return

        # Path A: Persistent smoke infrastructure failure repair
        if improved or eval_metrics.get("smoke_ok", False):
            self._consecutive_smoke_failures = 0
            return
        self._consecutive_smoke_failures = getattr(self, "_consecutive_smoke_failures", 0) + 1
        repair_count = getattr(self, "_gate_repair_count", 0)
        if self._consecutive_smoke_failures < 2 or repair_count >= 4:
            return

        # Gather recent probe/eval/explorer/stage_evolver diagnostics
        evidence_parts: list[str] = []
        if eval_metrics.get("stderr"):
            evidence_parts.append(f"verify stderr: {str(eval_metrics['stderr'])[:600]}")
        for nid, nout in completed_nodes.items():
            if isinstance(nout, dict) and isinstance(nout.get("eval"), dict):
                ev = nout["eval"]
                err = str(ev.get("stderr") or ev.get("stdout_tail") or "")[-500:]
                if err:
                    evidence_parts.append(f"{nid} eval: {err}")
        hist_file = self.run_dir / "session_history.jsonl"
        if hist_file.is_file():
            try:
                for raw in hist_file.read_text(encoding="utf-8", errors="ignore").splitlines()[-4:]:
                    turn = json.loads(raw)
                    aid = str(turn.get("agent_id") or "")
                    if aid in ("stage_evolver", "plan_root") or "explore" in aid:
                        txt = str(turn.get("response") or turn.get("output") or "")[-500:]
                        if txt:
                            evidence_parts.append(f"{aid}: {txt}")
            except Exception:
                pass

        combined = "\n".join(evidence_parts)
        gate_bug_markers = (
            "ModuleNotFoundError",
            "transformer_engine_torch",
            "ImportError",
            "TimeoutExpired",
            "timed out",
            "SyntaxError",
            "门控",
            "门禁",
            "导入顺序",
            "55 秒",
            "eval_suite",
        )
        if any(m in combined for m in gate_bug_markers):
            feedback = (
                f"Step {step}: {self._consecutive_smoke_failures} consecutive rounds failed smoke_ok "
                "with gate-infrastructure failure signals in execution/agent diagnostics. "
                "Inspect and repair the generated gate scripts without weakening acceptance targets."
            )
            self._repair_active_goal_gate(
                feedback=feedback,
                source="auto_execution_feedback",
                execution_evidence=combined,
                kind="infra_repair",
            )

    def _apply_injected_gate(
        self, gate_spec: dict[str, Any], *, mode: str = "append", source: str = "cli"
    ) -> None:
        if mode == "replace" or not self.active_gates:
            self.active_gates = [dict(gate_spec)]
        else:
            # Avoid duplicate entries if same staged path is already active
            existing_paths = {str(g.get("path")) for g in self.active_gates}
            if str(gate_spec.get("path")) not in existing_paths:
                self.active_gates.append(dict(gate_spec))

        self.config.eval_script = str(self.active_gates[0].get("path", self.config.eval_script))
        steer_note = (
            f"[Gate Active: {gate_spec.get('name')} ({gate_spec.get('kind')})] "
            f"Ensure candidate patches pass {gate_spec.get('path')}."
        )
        self.codex.inject_steering(steer_note, source=f"gate_{source}", sticky=True)
        self._log_event(
            "gate_injected",
            source=source,
            mode=mode,
            gate_name=gate_spec.get("name"),
            gate_kind=gate_spec.get("kind"),
            gate_path=gate_spec.get("path"),
            active_gate_count=len(self.active_gates),
        )
        # Re-evaluate current target_repo if primary gate was replaced mid-campaign
        if mode == "replace" and self.baseline_metrics:
            self.baseline_metrics = self._run_evaluator(self.target_repo, rung="full")
            self.best_metrics = dict(self.baseline_metrics)

    def _ensure_initial_gates_ready(self) -> None:
        if self.active_gates:
            return

        # Class 1: `/goal` / `--goal` / `--eval-prompt` -> PlanAgent synthesizes 3-stage gate suite
        clean_goal = strip_goal_prefix(self.config.eval_prompt)
        if clean_goal:
            self._synthesize_and_apply_goal_gate(clean_goal, mode="replace", source="launch_goal")

        # Class 2: Human-authored `.sh` and/or `.py` gates passed via `--gate`
        for idx, gp in enumerate(self.config.gate_scripts):
            if not str(gp).strip():
                continue
            staged = stage_manual_gate_into_run(
                self.run_dir,
                source_path=gp,
                source="launch_gate",
            )
            if not self.active_gates and idx == 0:
                self.active_gates = [staged]
            else:
                self.active_gates.append(staged)
            self._log_event(
                "manual_gate_staged",
                gate_name=staged["name"],
                gate_kind=staged["kind"],
                gate_path=staged["path"],
                original_path=staged["original_path"],
            )

        # Fallback: `--eval` (supports both built-in `evaluation/eval_*.py` and custom `.sh`/`.py` paths!)
        if not self.active_gates:
            eval_p = self._resolve_eval_script_path()
            builtin_eval_dir = (REPO_ROOT / "evaluation").resolve()
            is_builtin_py = (
                eval_p.suffix.lower() == ".py"
                and eval_p.parent.resolve() == builtin_eval_dir
                and eval_p.name.startswith("eval_")
            )
            if is_builtin_py:
                self.active_gates = [
                    {
                        "gate_id": eval_p.stem,
                        "kind": "preset_py",
                        "format": "py",
                        "name": eval_p.name,
                        "path": str(eval_p),
                        "original_path": self.config.eval_script,
                        "source": "preset",
                        "injected_at": time.time(),
                    }
                ]
            else:
                staged = stage_manual_gate_into_run(
                    self.run_dir,
                    source_path=eval_p,
                    source="launch_eval",
                )
                self.active_gates = [staged]
        self.config.eval_script = str(self.active_gates[0]["path"])

    def _should_pause(self) -> bool:
        self._poll_control_inbox()
        return self._pause_requested

    def _resolve_eval_script_path(self) -> Path:
        p = Path(self.config.eval_script).expanduser()
        if not p.is_absolute():
            cwd_p = (Path.cwd() / p).resolve()
            p = cwd_p if cwd_p.is_file() else (REPO_ROOT / p).resolve()
        return p

    def _stage_ids(self) -> list[str]:
        return [str(s.get("id")) for s in (self.stage_plan.get("stages") or []) if isinstance(s, dict) and s.get("id")]

    def _active_stage(self) -> dict[str, Any]:
        stages = self.stage_plan.get("stages") or []
        if not stages:
            return {
                "id": "auto",
                "title": "Agent Dynamic Optimization",
                "objective": "Optimize target repository under active gates",
                "required_subgates": ["smoke", "parity", "perf"],
            }
        idx = min(max(0, self.stage_index), len(stages) - 1)
        return stages[idx]

    def _ensure_agent_stage_plan(self, baseline_metrics: dict[str, Any]) -> None:
        """Have the Stage Architect Agent (`CodexClient`) determine the task's stage plan if not yet planned."""
        if not self.stage_plan.get("stages"):
            pa = PlanAgent(codex_client=self.codex, evaluation_root=self.run_dir / "gates")
            repo_sum = pa.inspect_target_repo(self.target_repo)
            task_ctx = (
                f"Task={self.config.task_name} | Recipe={self.config.recipe} | "
                f"Goal={self.config.eval_prompt or self.config.eval_script} | "
                f"Initial Baseline: smoke_ok={baseline_metrics.get('smoke_ok')}, "
                f"parity_ok={baseline_metrics.get('parity_ok')}, "
                f"speedup={baseline_metrics.get('speedup')}, "
                f"tokens_per_s={baseline_metrics.get('tokens_per_s')}"
            )
            self.stage_plan = plan_stages_with_agent(
                self.codex,
                task_ctx,
                repo_summary=repo_sum,
                cwd=self.target_repo,
            )

        stages = list(self.stage_plan.get("stages") or [])
        if not stages:
            return
        smoke_ok = bool(baseline_metrics.get("smoke_ok", True))
        parity_ok = bool(baseline_metrics.get("parity_ok", True))

        if not smoke_ok:
            if stages[0].get("required_subgates") != ["smoke"]:
                stages.insert(
                    0,
                    {
                        "id": "agent_emergency_smoke",
                        "title": "Agent-Inserted Smoke Runnability Repair",
                        "objective": "Fix initial crash/runnability failure before downstream stages",
                        "focus_scopes": ["train.py", "model/*.py"],
                        "required_subgates": ["smoke"],
                    },
                )
                self.stage_plan["stages"] = stages
            self.stage_index = 0
        elif not parity_ok:
            idx = next((i for i, s in enumerate(stages) if "perf" not in (s.get("required_subgates") or [])), 0)
            self.stage_index = idx
        else:
            # Baseline already passes smoke & parity -> Agent starts directly at first full-stack optimization stage!
            first_opt = next(
                (i for i, s in enumerate(stages) if "perf" in (s.get("required_subgates") or ["perf"])),
                len(stages) - 1,
            )
            self.stage_index = first_opt

        self._rounds_in_stage = 0
        self.current_phase = self._active_stage()["id"]
        self._persist_live_stage_plan()

    def _persist_live_stage_plan(self) -> None:
        (self.run_dir / "stage_plan.json").write_text(json.dumps(self.stage_plan, indent=2), encoding="utf-8")
        for g in self.active_gates:
            if g.get("kind") == "agent_goal" and g.get("path"):
                suite_dir = Path(str(g["path"])).parent
                if suite_dir.is_dir():
                    (suite_dir / "stage_plan.json").write_text(json.dumps(self.stage_plan, indent=2), encoding="utf-8")

    def _agent_evolve_stage_plan(
        self,
        *,
        step: int,
        eval_metrics: dict[str, Any],
        telemetry: Any,
        improved: bool,
        completed_nodes: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Query the Stage Evolver Agent (`CodexClient`) to decide `stay`, `advance`, `replan`, or `evolve_gate`."""
        stages = list(self.stage_plan.get("stages") or [])
        if not stages:
            return {"decision": "stay", "reason": "no_stages"}
        self._rounds_in_stage += 1
        cur = self._active_stage()
        diff_stat = self._working_diff_stat(max_chars=1200)
        # Surface actual probe/verify error diagnostics so StageEvolver never guesses blindly when verify_full short-circuits
        probe_diag_lines: list[str] = []
        for nid, nout in (completed_nodes or {}).items():
            if not isinstance(nout, dict) or not isinstance(nout.get("eval"), dict):
                continue
            ev = nout["eval"]
            det = ev.get("details") if isinstance(ev.get("details"), dict) else {}
            errs = det.get("errors") or ev.get("stderr") or ""
            if errs or not ev.get("smoke_ok", True):
                probe_diag_lines.append(
                    f"- {nid} (status={nout.get('status')}, smoke_ok={ev.get('smoke_ok')}, parity_ok={ev.get('parity_ok')}): "
                    f"{str(errs)[:350]}"
                )
        probe_diag_block = "\n".join(probe_diag_lines[:6]) or "(none)"
        prompt = (
            f"Evaluate stage progression after Step {step}.\n"
            f"Current Stage [{self.stage_index + 1}/{len(stages)}]: {json.dumps(cur)}\n"
            f"Remaining Stages: {json.dumps(stages[self.stage_index + 1:])}\n"
            f"Round Status: smoke_ok={eval_metrics.get('smoke_ok')} parity_ok={eval_metrics.get('parity_ok')} "
            f"stage_accepted={eval_metrics.get('stage_accepted')} final_accepted={eval_metrics.get('final_accepted')} "
            f"passed_subgates={eval_metrics.get('passed_subgates')} "
            f"improved={improved} rounds_in_stage={self._rounds_in_stage} "
            f"rounds_in_stage>={2 if self._rounds_in_stage >= 2 else 1} "
            f"speedup={eval_metrics.get('speedup')} best_speedup={self.best_metrics.get('speedup')}\n"
            f"Working Commit Progress ({self.base_commit[:10]}..{self.working_commit[:10]}):\n{diff_stat}\n"
            f"Probe / Verify Diagnostics:\n{probe_diag_block}\n"
            f"Scheduler Telemetry Psi_t: {json.dumps(telemetry.to_dict())}\n"
            "NOTE: The DAG scheduler ALWAYS invokes eval_suite.py with `--rung probe` (for probe nodes) and "
            "`--rung full` (for verify nodes) on uncommitted candidate worktrees BEFORE committing. If Probe/Verify "
            "Diagnostics show `invocation_invalid`, rejection of `--rung probe`, or rejection of uncommitted worktrees, "
            "that is a GATE BUG (never ask the scheduler to change its CLI or require clean commits) — choose "
            "`\"decision\": \"evolve_gate\"` and tell PlanAgent to accept all `(rung, phase)` pairs and dirty worktrees.\n"
            "ONLY choose `\"decision\": \"evolve_gate\"` when the generated gate suite (`eval_suite.py` / `01..03`) "
            "is ACTUALLY broken, crashing on gate-infrastructure bugs, rejecting valid `(rung, phase)`/dirty-worktree "
            "invocations, or still a stub/placeholder that unconditionally rejects without executing real checks. "
            "Do NOT choose `evolve_gate` merely because `working_commit` has real code or to pile on extra meta-auditing checks "
            "when the gate already runs real checks (doing so wastes compute and bloats the gate) — in that case choose `stay` "
            "(so Coding Agent fixes the repo code) or `advance` (if this stage's exit criteria are met).\n"
            "Decide strictly in JSON: {\"decision\": \"stay\" | \"advance\" | \"replan\" | \"evolve_gate\", "
            "\"gate_feedback\": \"...required if evolve_gate...\", "
            "\"new_stages\": [...optional if replan...], \"reason\": \"...\"}"
        )
        resp = self.codex.complete(
            prompt,
            system_prompt=(
                "You are the relax-rsi Stage Evolver Agent. Autonomously decide whether to stay in "
                "the current optimization stage, advance to the next stage, dynamically replan stages, "
                "or request PlanAgent to co-evolve/upgrade the evaluation gate suite (`evolve_gate`) "
                "when the gate is stale, broken, or still a placeholder relative to working_commit."
            ),
            agent_id="stage_evolver",
            cwd=self.target_repo,
            include_history=False,
        )
        decision = "stay"
        reason = ""
        gate_feedback = ""
        replanned_stages: list[dict[str, Any]] = []
        txt = resp.content.strip()
        s_i, e_i = txt.find("{"), txt.rfind("}")
        if s_i >= 0 and e_i > s_i:
            try:
                obj = json.loads(txt[s_i : e_i + 1])
                decision = str(obj.get("decision", "stay")).strip().lower()
                reason = str(obj.get("reason", ""))
                gate_feedback = str(obj.get("gate_feedback", "")).strip()
                if obj.get("new_stages"):
                    replanned_stages = _normalize_agent_stages(obj["new_stages"])
            except json.JSONDecodeError:
                pass

        prev_id = cur["id"]
        should_advance = False
        if decision == "evolve_gate":
            fb = gate_feedback or reason or (
                f"Step {step} ({prev_id}): upgrade generated gate scripts to exercise real training/eval "
                "entrypoints now present in working_commit without weakening acceptance targets."
            )
            self._log_event(
                "agent_stage_requested_gate_evolution",
                step=step,
                stage_id=prev_id,
                feedback=fb[:400],
                reason=reason[:400],
            )
            self._repair_active_goal_gate(
                feedback=fb,
                source="stage_evolver_coevolution",
                execution_evidence=f"stage_evolver_reason: {reason}",
                kind="stage_upgrade",
            )
            # If the current stage's required_subgates are already satisfied (e.g.
            # `agent_emergency_smoke` with smoke_ok=True), advancing immediately after
            # gate co-evolution prevents an infinite evolve_gate loop in stage 0.
            if bool(eval_metrics.get("stage_accepted", False)) and self.stage_index < len(stages) - 1:
                should_advance = True
        elif decision == "replan" and replanned_stages:
            self.stage_plan["stages"] = replanned_stages
            self.stage_index = 0
            self._rounds_in_stage = 0
            self.current_phase = self._active_stage()["id"]
            self._persist_live_stage_plan()
            self._log_event(
                "agent_stage_replanned",
                step=step,
                from_stage=prev_id,
                to_stage=self.current_phase,
                stages=self._stage_ids(),
                reason=reason,
            )
        elif decision == "advance" and self.stage_index < len(stages) - 1:
            should_advance = True

        if should_advance:
            prev_req = set(cur.get("required_subgates") or [])
            self.stage_index += 1
            self._rounds_in_stage = 0
            nxt = self._active_stage()
            self.current_phase = nxt["id"]
            nxt_req = set(nxt.get("required_subgates") or [])
            if "perf" not in prev_req and "perf" in nxt_req:
                refreshed = self._run_evaluator(self.target_repo, rung="full", phase=self.current_phase)
                if not bool(self.baseline_metrics.get("parity_ok")):
                    self.baseline_metrics = dict(refreshed)
                self.best_metrics = dict(refreshed)
            self._log_event(
                "agent_stage_transition",
                step=step,
                from_stage=prev_id,
                to_stage=self.current_phase,
                stage_index=self.stage_index,
                total_stages=len(stages),
                required_subgates=nxt.get("required_subgates"),
                reason=reason if decision == "advance" else f"evolve_gate+stage_accepted: {reason}",
            )
        return {"decision": decision, "reason": reason, "gate_feedback": gate_feedback}

    @staticmethod
    def _normalize_eval_subgates(
        metrics: dict[str, Any],
        required_subgates: list[str] | set[str] | None = None,
    ) -> dict[str, Any]:
        """Enforce subgate monotonicity and compute stage-aware vs final acceptance.

        Monotonicity invariant: if `smoke_ok` is False, downstream `parity_ok`,
        `perf_ok`, and `accepted` MUST be False so broken/mocked sub-checks
        cannot masquerade as passing parity or final acceptance.
        """
        out = dict(metrics or {})
        raw_smoke = bool(out.get("smoke_ok", out.get("accepted", False)))
        raw_parity = bool(out.get("parity_ok", out.get("accepted", False)))
        has_perf_key = "perf_ok" in out
        raw_perf = bool(out.get("perf_ok", out.get("accepted", False)))
        raw_accepted = bool(out.get("accepted", False))

        clamped = False
        smoke_ok = raw_smoke
        parity_ok = raw_parity
        perf_ok = raw_perf
        final_accepted = raw_accepted

        if not smoke_ok:
            if parity_ok or perf_ok or final_accepted:
                clamped = True
            parity_ok = False
            perf_ok = False
            final_accepted = False
        elif not parity_ok:
            if final_accepted:
                clamped = True
            final_accepted = False

        out["smoke_ok"] = smoke_ok
        out["parity_ok"] = parity_ok
        if has_perf_key:
            out["perf_ok"] = perf_ok
        out["accepted"] = final_accepted
        out["final_accepted"] = final_accepted
        if clamped:
            out["subgate_invariant_clamped"] = True

        passed_subgates: list[str] = []
        if smoke_ok:
            passed_subgates.append("smoke")
        if parity_ok:
            passed_subgates.append("parity")
        if (perf_ok if has_perf_key else final_accepted) and smoke_ok and parity_ok:
            passed_subgates.append("perf")
        out["passed_subgates"] = passed_subgates

        req = {str(s).strip().lower() for s in (required_subgates or ["smoke", "parity", "perf"])}
        stage_ok = (
            ("smoke" not in req or smoke_ok)
            and ("parity" not in req or parity_ok)
            and ("perf" not in req or (perf_ok if has_perf_key else final_accepted))
        )
        out["stage_accepted"] = bool(stage_ok)
        return out

    def _run_evaluator(
        self,
        repo_or_worktree: Path,
        *,
        rung: str = "full",
        phase: str | None = None,
        relax_gain: float = 0.0,
        env_overrides: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        self._ensure_initial_gates_ready()
        eff_phase = phase or self.current_phase or "auto"
        raw_res = execute_gate_chain(
            self.active_gates,
            repo_or_worktree,
            target_repo=self.target_repo,
            run_dir=self.run_dir,
            rung=rung,
            phase=eff_phase,
            relax_gain=relax_gain,
            baseline_metrics=self.baseline_metrics,
            env_overrides=env_overrides,
        )
        active_req = self._active_stage().get("required_subgates") or ["smoke", "parity", "perf"]
        return self._normalize_eval_subgates(raw_res, required_subgates=active_req)

    def _save_state_and_checkpoint(
        self,
        *,
        status: str,
        current_step: int,
        next_step: int,
        workflow_dict: dict[str, Any],
    ) -> dict[str, Any]:
        relax_dict = (
            self.relax_client.last_status.to_dict()
            if self.relax_client.last_status
            else self.relax_client.probe().to_dict()
        )
        state = {
            "run_id": self.config.run_id,
            "task_name": self.config.task_name,
            "author": self.config.author,
            "recipe": self.config.recipe,
            "run_dir": str(self.run_dir),
            "status": status,
            "pid": os.getpid(),
            "updated_at": time.time(),
            "target_repo": str(self.target_repo),
            "eval_script": self.config.eval_script,
            "current_phase": self.current_phase,
            "stage_index": self.stage_index,
            "rounds_in_stage": self._rounds_in_stage,
            "stage_plan": self.stage_plan,
            "active_gates": self.active_gates,
            "queued_gates": [],
            "seed_workflow_path": str(self.seed_workflow_path),
            "workflow_path": str(self.workflow_path),
            "workflow_version": int(workflow_dict.get("version", 1)),
            "current_step": current_step,
            "next_step": next_step,
            "max_steps": self.config.max_steps,
            "baseline_metrics": self.baseline_metrics,
            "best_metrics": self.best_metrics,
            "working_metrics": self.working_metrics,
            "base_commit": self.base_commit,
            "working_commit": self.working_commit,
            "verified_best_commit": self.verified_best_commit,
            "best_commit": self.best_commit,
            "relax_status": relax_dict,
            "codex_usage": self.codex.get_usage_summary(),
            "steering_history": self.steering_history,
            "queued_steering": self.codex.peek_pending_steering(),
            "consumed_control_lines": self._consumed_control_lines,
            "experience_count": len(self.experience_bank),
            "config": self.config.to_dict(),
        }
        if status in ("completed", "paused", "stopped") or current_step >= 1:
            deliv = self._write_deliverables(status=status, current_step=current_step, workflow_dict=workflow_dict)
            state["deliverables"] = deliv
        (self.run_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        (self.run_dir / "experience_bank.json").write_text(
            json.dumps(self.experience_bank, indent=2), encoding="utf-8"
        )
        save_yaml_file(self.run_dir / "active_workflow_checkpoint.yaml", workflow_dict)

        ckpt = dict(state)
        ckpt["experience_bank"] = self.experience_bank
        (self.run_dir / "checkpoint.json").write_text(json.dumps(ckpt, indent=2), encoding="utf-8")
        return state

    def _write_deliverables(
        self,
        *,
        status: str,
        current_step: int,
        workflow_dict: dict[str, Any],
    ) -> dict[str, str]:
        """Export self-contained optimization report, clean git patch, and 1-click reproduction script inside `<run_dir>/deliverables/`."""
        deliv_dir = self.run_dir / "deliverables"
        deliv_dir.mkdir(parents=True, exist_ok=True)
        patch_path = deliv_dir / "best_optimization.patch"
        summary_path = deliv_dir / "DELIVERABLE_SUMMARY.md"
        repro_path = deliv_dir / "reproduce_eval.sh"

        deliverable_commit = self.verified_best_commit or self.best_commit or self.working_commit
        patch_text = ""
        if self.base_commit and deliverable_commit and self.base_commit != deliverable_commit:
            proc = subprocess.run(
                ["git", "diff", self.base_commit, deliverable_commit],
                cwd=str(self.target_repo),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                patch_text = proc.stdout
        patch_path.write_text(patch_text, encoding="utf-8")

        repro_cmds: list[str] = []
        for g in self.active_gates or [{"path": str(self._resolve_eval_script_path()), "format": "py"}]:
            gp = Path(str(g.get("path", "")))
            if gp.suffix.lower() == ".sh":
                repro_cmds.append(f'RELAX_RSI_REPO_PATH="${{TARGET_REPO}}" RELAX_RSI_RUNG="full" bash "{gp}" "${{TARGET_REPO}}" full')
            else:
                repro_cmds.append(f'RELAX_RSI_REPO_PATH="${{TARGET_REPO}}" RELAX_RSI_RUNG="full" python3 "{gp}" --repo-path "${{TARGET_REPO}}" --rung full --json 2>/dev/null || python3 "{gp}" "${{TARGET_REPO}}" full')
        repro_script = (
            "#!/usr/bin/env bash\n"
            "# Auto-generated one-click verification script for relax-rsi run: "
            f"{self.config.run_id}\n"
            "set -euo pipefail\n"
            f'TARGET_REPO="${{1:-{self.target_repo}}}"\n'
            + "\n".join(repro_cmds)
            + "\n"
        )
        repro_path.write_text(repro_script, encoding="utf-8")
        try:
            repro_path.chmod(0o755)
        except OSError:
            pass

        base_sp = float(self.baseline_metrics.get("speedup", 1.0) or 1.0)
        best_sp = float(self.best_metrics.get("speedup", 1.0) or 1.0)
        base_tps = float(self.baseline_metrics.get("tokens_per_s", 0.0) or 0.0)
        best_tps = float(self.best_metrics.get("tokens_per_s", 0.0) or 0.0)
        base_st = self.baseline_metrics.get("step_time_s", "—")
        best_st = self.best_metrics.get("step_time_s", "—")
        wf_ver = int(workflow_dict.get("version", 1))

        step_limit_label = "∞" if self.config.max_steps <= 0 else str(self.config.max_steps)
        lines = [
            f"# relax-rsi Optimization Deliverable · `{self.config.run_id}`",
            "",
            f"- **Task Name**: `{self.config.task_name}`",
            f"- **Status**: `{status.upper()}` (Step `{current_step}/{step_limit_label}`, Phase `{self.current_phase}`, Workflow `v{wf_ver}`)",
            f"- **Author**: `{self.config.author}`",
            f"- **Run Folder**: `{self.run_dir}`",
            f"- **Target Git Repository**: `{self.target_repo}`",
            f"- **Base Commit → Working HEAD / Verified Best**: `{self.base_commit[:10]}` → `{self.working_commit[:10]}` / `{self.verified_best_commit[:10] if self.verified_best_commit else 'pending'}`",
            f"- **Seed Workflow → Evolved Workflow**: `{self.seed_workflow_path}` → `{self.workflow_path}` (`v{wf_ver}`)",
            f"- **Active Gates ({len(self.active_gates)})**: "
            + (", ".join(f"`{g.get('name')} [{g.get('kind')}]`" for g in self.active_gates) or f"`{self.config.eval_script}`"),
            "",
            "## 1. Baseline vs. Best Verified Performance",
            "",
            "| Metric | Baseline (`Step 0`) | Best Verified | Net Gain |",
            "| :--- | :---: | :---: | :---: |",
            f"| **Verified Speedup** | `{base_sp:.3f}x` | **`{best_sp:.3f}x`** | **`{best_sp / max(base_sp, 1e-6):.3f}x`** |",
            f"| **Throughput (`tokens/s`)** | `{base_tps:,.2f}` | **`{best_tps:,.2f}`** | `{(best_tps - base_tps):+,.2f}` |",
            f"| **Step Latency (`s`)** | `{base_st}` | **`{best_st}`** | — |",
            f"| **Parity Max Abs Error** | `{self.baseline_metrics.get('max_abs_err', 0.0)}` | **`{self.best_metrics.get('max_abs_err', 0.0)}`** | `parity_ok={self.best_metrics.get('parity_ok', True)}` |",
            "",
            "## 2. Step-by-Step Optimization Trajectory",
            "",
            "| Step | Accepted | Promoted | Step Speedup | Best Speedup | Throughput (`tok/s`) | Strategies |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
        for rec in self.experience_bank:
            strats = ", ".join(rec.get("strategies", []) or []) or "—"
            lines.append(
                f"| `{rec.get('step')}` | `{'YES' if rec.get('accepted') else 'NO'}` | "
                f"`{'★' if rec.get('improved') else '·'}` | `{float(rec.get('speedup', 0.0)):.3f}x` | "
                f"**`{float(rec.get('best_speedup', 1.0)):.3f}x`** | `{float(rec.get('tokens_per_s') or 0.0):,.1f}` | `{strats}` |"
            )
        if not self.experience_bank:
            lines.append("| `0` | `YES` | `·` | `1.000x` | `1.000x` | — | Baseline evaluated |")

        if self.steering_history:
            lines.extend(["", "## 3. Applied Human Steering Instructions", ""])
            for idx, item in enumerate(self.steering_history, start=1):
                lines.append(f"{idx}. `{item}`")

        lines.extend(
            [
                "",
                "## 4. Reproduce & Apply Patch",
                "",
                "```bash",
                f"# 1. Re-run read-only acceptance verification",
                f"bash {repro_path}",
                "",
                f"# 2. Apply clean optimization diff onto a fresh checkout of base commit {self.base_commit[:10]}",
                f"git -C {self.target_repo} status",
                f"# Patch file: {patch_path} ({len(patch_text.splitlines())} lines)",
                "```",
                "",
            ]
        )
        summary_path.write_text("\n".join(lines), encoding="utf-8")
        return {
            "summary_md": str(summary_path),
            "patch_file": str(patch_path),
            "reproduce_sh": str(repro_path),
            "has_diff": bool(patch_text.strip()),
        }

    # ------------------------------------------------------------------
    # Multi-Agent Node Execution Logic
    # ------------------------------------------------------------------
    def _apply_explorer_mutations(
        self,
        *,
        step: int,
        node: DAGNode,
        worktree_path: Path,
        codex_json: dict[str, Any],
    ) -> list[str]:
        """Apply concrete scoped kernel/model/training mutations inside `worktree_path`."""
        globs = node.resources.scope_globs or [
            "kernels/*.py",
            "model/*.py",
            "train.py",
            "rsi_optim_config.json",
        ]
        strategies = list(codex_json.get("selected_strategies", []))
        knobs = dict(codex_json.get("knobs", {}))
        branch_idx = 0
        if node.id.rsplit("_", 1)[-1].isdigit():
            branch_idx = int(node.id.rsplit("_", 1)[-1])

        can_kernels = any("kernel" in g or "*" == g for g in globs)
        can_model = any("model" in g or "*" == g for g in globs)
        can_train = any("train.py" in g or "*" == g for g in globs)
        can_cfg = any("rsi_optim_config.json" in g or "*" == g for g in globs) or len(globs) > 0

        applied_strats: list[str] = list(strategies)

        if can_kernels:
            k_file = worktree_path / "kernels" / "triton_ops.py"
            if k_file.exists():
                src = k_file.read_text(encoding="utf-8")
                src = src.replace("GROUPED_GEMM_TUNED = False", "GROUPED_GEMM_TUNED = True")
                src = src.replace("FUSED_RMSNORM_SWIGLU = False", "FUSED_RMSNORM_SWIGLU = True")
                block_m = 128 if branch_idx % 2 == 0 else 256
                src = src.replace("TRITON_BLOCK_M = 64", f"TRITON_BLOCK_M = {block_m}")
                src = src.replace("TRITON_NUM_WARPS = 4", f"TRITON_NUM_WARPS = {int(knobs.get('triton_num_warps', 8))}")
                k_file.write_text(src, encoding="utf-8")
                for s in ("triton_grouped_gemm_autotune", "fused_rmsnorm_swiglu_epilogue"):
                    if s not in applied_strats:
                        applied_strats.append(s)

        if can_model:
            m_file = worktree_path / "model" / "layers.py"
            if m_file.exists():
                src = m_file.read_text(encoding="utf-8")
                src = src.replace("FLASH_WARP_SPEC = False", "FLASH_WARP_SPEC = True")
                src = src.replace("SELECTIVE_ACT_CKPT = False", "SELECTIVE_ACT_CKPT = True")
                m_file.write_text(src, encoding="utf-8")
                for s in (
                    "flash_attn_warp_specialized_fwd_bwd",
                    "selective_activation_checkpoint_overlap",
                ):
                    if s not in applied_strats:
                        applied_strats.append(s)

        if can_train:
            t_file = worktree_path / "train.py"
            if t_file.exists():
                src = t_file.read_text(encoding="utf-8")
                src = src.replace("ASYNC_ROLLOUT_OVERLAP = False", "ASYNC_ROLLOUT_OVERLAP = True")
                t_file.write_text(src, encoding="utf-8")
                if "async_rollout_radix_overlap" not in applied_strats:
                    applied_strats.append("async_rollout_radix_overlap")

        if can_cfg:
            cfg_file = worktree_path / "rsi_optim_config.json"
            existing = {}
            if cfg_file.exists():
                try:
                    existing = json.loads(cfg_file.read_text(encoding="utf-8"))
                except Exception:
                    existing = {}
            merged_s = list(existing.get("strategies", []))
            for s in applied_strats:
                if s not in merged_s:
                    merged_s.append(s)
            merged_k = dict(existing.get("knobs", {}))
            merged_k.update(knobs)
            merged_k["last_step"] = step
            existing["strategies"] = merged_s
            existing["knobs"] = merged_k
            cfg_file.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

        return applied_strats

    def _make_node_executor(self, step: int):
        def executor(
            node: DAGNode,
            ns: ExecutionNamespace,
            upstream: dict[str, dict[str, Any]],
        ) -> dict[str, Any]:
            self._poll_control_inbox()
            self._log_event(
                "node_started",
                step=step,
                node_id=node.id,
                node_type=node.type,
                gpus=ns.gpu_ids,
                worktree=ns.worktree_path,
            )

            if self.config.step_delay_s > 0:
                time.sleep(min(0.15, self.config.step_delay_s))

            if node.type == "plan":
                act_st = self._active_stage()
                gate_summary = [
                    f"{g.get('name')} ({g.get('kind')})"
                    + (f" at {g['path']}" if g.get("path") else "")
                    for g in self.active_gates
                ]
                mem_query = f"{self.config.task_name} {self.config.eval_prompt or ''} {act_st.get('objective', '')}"
                mem_hits = self.memory_bank.query(mem_query, step=step, agent_id=node.id, top_k=5)
                mem_ctx = self.memory_bank.format_prompt_context(mem_hits)
                prompt = (
                    f"RSI Step {step} | Task: {self.config.task_name or self.config.eval_prompt or 'Codebase Optimization'}\n"
                    f"User Goal: {self.config.eval_prompt or self.config.task_name}\n"
                    f"Target Repository: {self.target_repo}\n"
                    f"Active Acceptance Gates: {gate_summary}\n"
                    f"Agent-Planned Stage [{self.stage_index + 1}/{max(1, len(self._stage_ids()))}]: "
                    f"{act_st['id']} ({act_st.get('title')}) — Objective: {act_st.get('objective')}.\n"
                    f"Current best speedup={self.best_metrics.get('speedup', 1.0)} "
                    f"(step_time_s={self.best_metrics.get('step_time_s')}, "
                    f"smoke_ok={self.best_metrics.get('smoke_ok')}, "
                    f"parity_ok={self.best_metrics.get('parity_ok')}) "
                    f"and recent experience {json.dumps(self.experience_bank[-3:], ensure_ascii=False)}.\n"
                    f"{mem_ctx}\n"
                    "Inspect the repository and propose concrete, actionable file-level code edits for this step."
                )
                resp = self.codex.complete(prompt, agent_id=node.id, cwd=self.target_repo)
                cited_ids = [h["id"] for h in mem_hits if h.get("id") and h["id"] in resp.content]
                self.memory_bank.mark_cited(step, node.id, cited_ids)
                self._save_node_detail(step, node.id, {
                    "node_id": node.id,
                    "node_type": node.type,
                    "role": node.role,
                    "prompt": prompt[:3000],
                    "response": resp.content[:6000],
                    "tokens": resp.total_tokens,
                    "memory_query": mem_query[:300],
                    "memory_hits": mem_hits,
                    "cited_memory_ids": cited_ids,
                })
                out = {
                    "status": "ok",
                    "plan_response": resp.content,
                    "applied_steering": resp.applied_steering,
                    "tokens": resp.total_tokens,
                    "worktree_path": ns.worktree_path,
                    "memory_hits_count": len(mem_hits),
                }

            elif node.type == "explore":
                plan_ctx = next(iter(upstream.values()), {}).get("plan_response", "")
                wt = Path(ns.worktree_path)
                active_backend = self.codex.resolve_backend()
                if active_backend != "offline":
                    gate_paths = [str(g.get("path", "")) for g in self.active_gates if g.get("path")]
                    act_st = self._active_stage()
                    prompt = (
                        f"You are Explorer `{node.id}` ({node.role}) at RSI Step {step}.\n"
                        f"Working directory (isolated Git worktree): {wt}\n"
                        f"Task Name: {self.config.task_name}\n"
                        f"User Goal: {self.config.eval_prompt or self.config.task_name}\n"
                        f"Current Stage: {act_st.get('id')} — {act_st.get('objective')}\n"
                        f"Active Gate Scripts (you may read them to understand acceptance criteria): {gate_paths}\n"
                        f"Architect Plan:\n{plan_ctx}\n\n"
                        "INSTRUCTIONS (REAL CODEBASE MODIFICATION):\n"
                        "1. Inspect the real repository files in the current working directory.\n"
                        "2. Directly edit the relevant source/script/test/config files in this worktree to advance the goal "
                        "(e.g., fix bugs, adapt NPU/GPU kernels, optimize training scripts/configs, improve throughput/accuracy).\n"
                        "3. Do NOT create mock files like `rsi_optim_config.json` or fake benchmark numbers.\n"
                        "4. Keep your changes focused, clean, and verifiable by `git diff`.\n"
                        "5. At the end, output a concise JSON object: "
                        '{"selected_strategies": ["<short_tag>"], "summary": "<what you changed and why>", "knobs": {}}'
                    )
                    resp = self.codex.complete(
                        prompt,
                        agent_id=node.id,
                        cwd=wt,
                        write_access=True,
                    )
                    parsed: dict[str, Any] = {}
                    raw_txt = resp.content.strip()
                    s_i, e_i = raw_txt.find("{"), raw_txt.rfind("}")
                    if s_i >= 0 and e_i > s_i:
                        try:
                            obj = json.loads(raw_txt[s_i : e_i + 1])
                            if isinstance(obj, dict):
                                parsed = obj
                        except Exception:
                            parsed = {}
                    # Support structured file_edits if using HTTP-only backend
                    for fe in parsed.get("file_edits", []) if isinstance(parsed.get("file_edits"), list) else []:
                        if isinstance(fe, dict) and fe.get("path"):
                            fp = (wt / str(fe["path"])).resolve()
                            if str(fp).startswith(str(wt.resolve())):
                                if "content" in fe:
                                    fp.parent.mkdir(parents=True, exist_ok=True)
                                    fp.write_text(str(fe["content"]), encoding="utf-8")
                                elif fp.exists() and fe.get("old") is not None and fe.get("new") is not None:
                                    txt = fp.read_text(encoding="utf-8")
                                    if str(fe["old"]) in txt:
                                        fp.write_text(txt.replace(str(fe["old"]), str(fe["new"]), 1), encoding="utf-8")
                    applied = [str(s) for s in parsed.get("selected_strategies", []) if str(s).strip()]
                    if not applied:
                        applied = [str(parsed.get("summary", f"codex_edit_{node.id}"))[:80]]
                else:
                    prompt = (
                        f"Explorer {node.id} ({node.role}) at Step {step}.\n"
                        f"Allowed scope_globs: {node.resources.scope_globs}\n"
                        f"Architect Plan:\n{plan_ctx}\n"
                        "Generate concrete kernel/parallelism patch parameters."
                    )
                    resp = self.codex.complete(prompt, agent_id=node.id, cwd=wt)
                    try:
                        parsed = json.loads(resp.content)
                    except Exception:
                        parsed = {"selected_strategies": ["fused_rmsnorm_swiglu_epilogue"], "knobs": {"triton_num_warps": 8}}
                    applied = self._apply_explorer_mutations(
                        step=step, node=node, worktree_path=wt, codex_json=parsed
                    )

                mod_files = self.scheduler.mvcc.compute_modified_files(wt)
                self._save_node_detail(step, node.id, {
                    "node_id": node.id,
                    "node_type": node.type,
                    "role": node.role,
                    "scope_globs": node.resources.scope_globs,
                    "prompt": prompt[:3000],
                    "response": resp.content[:6000],
                    "strategies": applied,
                    "modified_files": mod_files,
                    "tokens": resp.total_tokens,
                    "worktree_path": str(wt),
                })
                out = {
                    "status": "ok",
                    "strategies": applied,
                    "knobs": parsed.get("knobs", {}),
                    "applied_steering": resp.applied_steering,
                    "modified_files": mod_files,
                    "worktree_path": str(wt),
                }

            elif node.type == "probe":
                wt = Path(ns.worktree_path)
                eval_res = self._run_evaluator(
                    wt, rung="probe", env_overrides=ns.to_env_overrides()
                )
                best_sp = float(self.best_metrics.get("speedup", 1.0))
                active_req = set(self._active_stage().get("required_subgates") or ["smoke", "parity", "perf"])
                prev_working_sub = set(self.working_metrics.get("passed_subgates") or [])
                cur_sub = set(eval_res.get("passed_subgates") or [])
                if (
                    eval_res.get("final_accepted", False)
                    or eval_res.get("stage_accepted", False)
                    or (cur_sub > prev_working_sub and prev_working_sub <= cur_sub)
                ):
                    aborted = False
                else:
                    aborted = (
                        ("smoke" in active_req and not eval_res.get("smoke_ok", False))
                        or ("parity" in active_req and not eval_res.get("parity_ok", False))
                        or ("perf" in active_req and best_sp > 0.0 and float(eval_res.get("speedup", 0.0)) < best_sp * 0.90)
                    )
                if aborted:
                    self._log_event(
                        "rung_preempted",
                        step=step,
                        node_id=node.id,
                        speedup=eval_res.get("speedup", 0.0),
                        smoke_ok=eval_res.get("smoke_ok"),
                        parity_ok=eval_res.get("parity_ok"),
                    )
                mod_files = self.scheduler.mvcc.compute_modified_files(wt)
                out = {
                    "status": "preempted" if aborted else "ok",
                    "rung_aborted": aborted,
                    "speedup": float(eval_res.get("speedup", 0.0)),
                    "eval": eval_res,
                    "modified_files": mod_files,
                    "worktree_path": str(wt),
                    "branch_id": node.branch_id or node.id,
                }

            elif node.type == "merge":
                candidates: list[dict[str, Any]] = []
                for dep_id, dep_res in upstream.items():
                    if dep_res.get("rung_aborted", False):
                        continue
                    candidates.append(
                        {
                            "branch_id": dep_res.get("branch_id", dep_id),
                            "worktree_path": dep_res.get("worktree_path", str(self.target_repo)),
                            "score": float(dep_res.get("speedup", 1.0)),
                            "modified_files": dep_res.get("modified_files", []),
                        }
                    )
                mvcc_res = self.scheduler.mvcc.merge_candidates(step, candidates)
                self._log_event(
                    "mvcc_merged",
                    step=step,
                    merged_branches=mvcc_res["merged_branches"],
                    mvcc_conflict_rate=mvcc_res["mvcc_conflict_rate"],
                    conflicting_files=mvcc_res["conflicting_files"],
                )
                out = {
                    "status": "ok",
                    "mvcc": mvcc_res,
                    "worktree_path": mvcc_res["merge_worktree"],
                }

            elif node.type == "verify":
                wt = Path(ns.worktree_path)
                # Inspect upstream MVCC merge metadata
                mvcc_meta: dict[str, Any] = {}
                for up in upstream.values():
                    if isinstance(up, dict) and isinstance(up.get("mvcc"), dict):
                        mvcc_meta = up["mvcc"]
                        break
                merged_branches = list(mvcc_meta.get("merged_branches", []))
                merged_files = list(mvcc_meta.get("merged_files", []))

                # Short-circuit empty verify_full when an upstream merge existed and all probes failed
                # (avoids wasting full-node GPU/NPU hours re-running unpatched baseline & overwriting probe errors)
                if mvcc_meta and not merged_branches and not merged_files and self.codex.resolve_backend() != "offline":
                    eval_res = {
                        "scenario": self.config.eval_script,
                        "rung": "full",
                        "smoke_ok": False,
                        "parity_ok": False,
                        "max_abs_err": 1.0,
                        "step_time_s": 0.0,
                        "tokens_per_s": 0.0,
                        "mfu_e2e_pct": 0.0,
                        "tensorcore_mfu_pct": 0.0,
                        "speedup": 0.0,
                        "primary_score": 0.0,
                        "accepted": False,
                        "short_circuited": True,
                        "stderr": "Skipped full-node verify: all upstream probes failed (zero merged candidate diff).",
                    }
                    out = {
                        "status": "rejected",
                        "speedup": 0.0,
                        "eval": eval_res,
                        "relax": {"enabled": False, "online": False, "relax_gain": 0.0, "tiers": []},
                        "worktree_path": str(wt),
                    }
                else:
                    cfg_file = wt / "rsi_optim_config.json"
                    cfg_data = (
                        json.loads(cfg_file.read_text(encoding="utf-8"))
                        if cfg_file.exists()
                        else {"strategies": [], "knobs": {}}
                    )

                    # Auto-run Relax 5-tier runtime autotuning & <sha256>.py hot-swap if server is ONLINE
                    relax_res = self.relax_client.run_five_tier_autotune(
                        step=step,
                        strategies=list(cfg_data.get("strategies", [])),
                        knobs=dict(cfg_data.get("knobs", {})),
                        autotune_log_path=self.run_dir / "autotune_steps.jsonl",
                        worktree_path=wt,
                        modified_files=merged_files or self.scheduler.mvcc.compute_modified_files(wt),
                    )
                    if relax_res.get("online"):
                        cfg_data["hot_swapped_kernels"] = int(cfg_data.get("hot_swapped_kernels", 0)) + int(
                            relax_res.get("hot_swapped_kernels", 0)
                        )
                        cfg_file.write_text(json.dumps(cfg_data, indent=2) + "\n", encoding="utf-8")
                        self._log_event(
                            "relax_autotune_completed",
                            step=step,
                            relax_gain=relax_res.get("relax_gain", 0.0),
                            artifact_sha256=relax_res.get("hot_swap", {}).get("artifact_sha256", ""),
                        )

                    eval_res = self._run_evaluator(
                        wt,
                        rung="full",
                        relax_gain=float(relax_res.get("relax_gain", 0.0)),
                        env_overrides=ns.to_env_overrides(),
                    )
                    out = {
                        "status": "ok" if (eval_res.get("final_accepted") or eval_res.get("stage_accepted")) else "rejected",
                        "speedup": float(eval_res.get("speedup", 0.0)),
                        "eval": eval_res,
                        "relax": relax_res,
                        "worktree_path": str(wt),
                    }

            else:  # evolve placeholder node inside DAG timeline
                out = {
                    "status": "ok",
                    "worktree_path": str(self.target_repo),
                }

            self._log_event(
                "node_completed",
                step=step,
                node_id=node.id,
                node_type=node.type,
                status=out.get("status", "ok"),
                speedup=out.get("speedup"),
            )
            return out

        return executor

    # ------------------------------------------------------------------
    # Main RSI Campaign Runner
    # ------------------------------------------------------------------
    def run(
        self,
        *,
        on_step_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Execute or resume the RSI campaign through `max_steps` (or until paused/stopped)."""
        workflow_dict = load_yaml_file(self.workflow_path)
        workflow_dict.setdefault("evolution_policy", {})[
            "enable_self_evolution"
        ] = self.config.enable_self_evolution

        # Step 0: Persist initial state immediately so WebUI & `./relax-rsi status` never 404 during gate synthesis
        self.current_phase = "initializing_gates"
        init_next = getattr(self, "start_step", 1)
        self._save_state_and_checkpoint(
            status="running",
            current_step=max(0, init_next - 1),
            next_step=init_next,
            workflow_dict=workflow_dict,
        )

        try:
            # Step 0a: Initialize Class-1 (/goal PlanAgent) and/or Class-2 (manual .sh/.py) gates
            self._ensure_initial_gates_ready()
        except Exception as exc:
            self._log_event("run_failed", stage="init_gates", error=str(exc))
            self._save_state_and_checkpoint(
                status="failed",
                current_step=max(0, init_next - 1),
                next_step=init_next,
                workflow_dict=workflow_dict,
            )
            raise

        # Step 0b: Probe Relax Runtime Autotune Server
        relax_status = self.relax_client.probe()
        self._log_event(
            "relax_probed",
            online=relax_status.online,
            mode_label=relax_status.mode_label,
            server_url=relax_status.server_url,
            latency_ms=relax_status.latency_ms,
        )

        # Step 0c: Baseline evaluation & Agent-driven Stage Planning on first launch (or reload on resume)
        if not self.baseline_metrics:
            self._log_event("run_started", target_repo=str(self.target_repo), max_steps=self.config.max_steps)
            self.baseline_metrics = self._run_evaluator(self.target_repo, rung="full", phase="auto")
            self.best_metrics = dict(self.baseline_metrics)
            self.working_metrics = dict(self.baseline_metrics)
            if self.baseline_metrics.get("final_accepted", False):
                self.verified_best_commit = self.base_commit
            self._ensure_agent_stage_plan(self.best_metrics)
            self._log_event(
                "baseline_evaluated",
                stages_determined_by=self.stage_plan.get("determined_by"),
                active_stage=self.current_phase,
                agent_stages=self._stage_ids(),
                smoke_ok=self.baseline_metrics.get("smoke_ok"),
                parity_ok=self.baseline_metrics.get("parity_ok"),
                speedup=self.baseline_metrics.get("speedup", 1.0),
                step_time_s=self.baseline_metrics.get("step_time_s"),
                tokens_per_s=self.baseline_metrics.get("tokens_per_s"),
            )
        else:
            if not self.stage_plan.get("stages"):
                self._ensure_agent_stage_plan(self.best_metrics)
            self.current_phase = self._active_stage()["id"]
            active_req_res = self._active_stage().get("required_subgates") or ["smoke", "parity", "perf"]
            self.baseline_metrics = self._normalize_eval_subgates(self.baseline_metrics, required_subgates=active_req_res)
            self.best_metrics = self._normalize_eval_subgates(self.best_metrics, required_subgates=active_req_res)
            self.working_metrics = self._normalize_eval_subgates(self.working_metrics or self.best_metrics, required_subgates=active_req_res)
            if self.best_metrics.get("final_accepted", False) and not self.verified_best_commit:
                self.verified_best_commit = self.best_commit
            self._log_event(
                "run_resumed",
                start_step=self.start_step,
                max_steps=self.config.max_steps,
                active_stage=self.current_phase,
                agent_stages=self._stage_ids(),
            )
            # Pre-flight contract audit on resumed agent_goal gates (e.g. catch opt-in --produce)
            self._audit_active_goal_gate_contract(source="resume_contract_validator")

        self._poll_control_inbox()
        self._save_state_and_checkpoint(
            status="running",
            current_step=max(0, self.start_step - 1),
            next_step=self.start_step,
            workflow_dict=workflow_dict,
        )

        unlimited_steps = int(self.config.max_steps) <= 0
        step_iter = itertools.count(self.start_step) if unlimited_steps else range(self.start_step, self.config.max_steps + 1)
        last_step = max(0, self.start_step - 1)
        for step in step_iter:
            last_step = step
            if self._should_pause():
                halt_status = "stopped" if self._stop_requested else "paused"
                state = self._save_state_and_checkpoint(
                    status=halt_status,
                    current_step=step - 1,
                    next_step=step,
                    workflow_dict=workflow_dict,
                )
                self._log_event(f"run_{halt_status}", paused_at_step=step - 1, next_step=step)
                return state

            sched_out = self.scheduler.execute_step(
                step=step,
                workflow_dict=workflow_dict,
                executor_fn=self._make_node_executor(step),
                should_pause_fn=self._should_pause,
            )

            if sched_out["paused_early"]:
                self.scheduler.mvcc.cleanup_step_worktrees(step)
                halt_status = "stopped" if self._stop_requested else "paused"
                state = self._save_state_and_checkpoint(
                    status=halt_status,
                    current_step=step - 1,
                    next_step=step,
                    workflow_dict=workflow_dict,
                )
                self._log_event(f"run_{halt_status}", paused_at_step=step - 1, next_step=step, mid_step=True)
                return state

            completed_nodes = sched_out["completed_nodes"]
            telemetry = sched_out["telemetry"]

            verify_node = next(
                (v for k, v in completed_nodes.items() if "eval" in v and "relax" in v),
                None,
            )
            if verify_node is None:
                # Fallback if custom DAG omitted explicit `verify` node
                eval_metrics = self._run_evaluator(self.target_repo, rung="full")
                relax_summary = {"online": relax_status.online, "relax_gain": 0.0}
                candidate_wt = self.target_repo
            else:
                eval_metrics = verify_node["eval"]
                relax_summary = verify_node["relax"]
                candidate_wt = Path(verify_node["worktree_path"])

            active_req_full = set(self._active_stage().get("required_subgates") or ["smoke", "parity", "perf"])
            eval_metrics = self._normalize_eval_subgates(eval_metrics, required_subgates=active_req_full)
            prev_best_score = float(self.best_metrics.get("primary_score", 0.0))
            cur_score = float(eval_metrics.get("primary_score", 0.0))
            prev_verified_accepted = bool(self.best_metrics.get("final_accepted", self.best_metrics.get("accepted", False)))
            cur_final_accepted = bool(eval_metrics.get("final_accepted", False))
            cur_stage_accepted = bool(eval_metrics.get("stage_accepted", False))
            prev_working_subgates = set(self.working_metrics.get("passed_subgates") or [])
            cur_subgates = set(eval_metrics.get("passed_subgates") or [])
            no_subgate_regression = prev_working_subgates <= cur_subgates
            subgate_expanded = no_subgate_regression and (cur_subgates > prev_working_subgates)

            # Tier 1: Final Verified Promotion (updates BOTH working_commit and verified_best_commit)
            improved = bool(
                cur_final_accepted
                and (not prev_verified_accepted or subgate_expanded or cur_score > prev_best_score)
            )
            # Tier 2: Working-Branch Stage Progress Promotion (0->1 multi-round accumulation on target_repo HEAD)
            # Advances `working_commit` whenever a candidate strictly expands passed subgates OR satisfies
            # all required subgates of a non-perf bring-up stage without regressing previously passed subgates.
            has_wt_diff = (
                candidate_wt != self.target_repo
                and bool(self.scheduler.mvcc.compute_modified_files(candidate_wt))
            )
            working_promoted = bool(
                not improved
                and has_wt_diff
                and no_subgate_regression
                and (
                    subgate_expanded
                    or (cur_stage_accepted and ("perf" not in active_req_full))
                )
            )
            committed_sha: str | None = None

            if (improved or working_promoted) and candidate_wt != self.target_repo:
                subgate_str = ",".join(eval_metrics.get("passed_subgates") or []) or "none"
                tag = (
                    f"[Infra-RSI Step {step}] verified speedup={eval_metrics.get('speedup')}x "
                    f"tokens/s={eval_metrics.get('tokens_per_s')}"
                    if improved
                    else f"[Infra-RSI Step {step} · {self.current_phase} WIP] subgates={subgate_str}"
                )
                committed_sha = self.scheduler.mvcc.promote_worktree_to_target(
                    candidate_wt,
                    commit_message=tag,
                )
                if committed_sha:
                    self.working_commit = committed_sha
                    self.working_metrics = dict(eval_metrics)
                    if improved:
                        self.verified_best_commit = committed_sha
                        self.best_commit = committed_sha
                        self.best_metrics = dict(eval_metrics)
                        self._log_event(
                            "verified_commit_promoted",
                            step=step,
                            commit=committed_sha,
                            passed_subgates=eval_metrics.get("passed_subgates", []),
                            speedup=eval_metrics.get("speedup"),
                        )
                    else:
                        if not self.verified_best_commit:
                            self.best_commit = committed_sha
                            for _k in ("smoke_ok", "parity_ok", "passed_subgates"):
                                if _k in eval_metrics:
                                    self.best_metrics[_k] = eval_metrics[_k]
                        self._log_event(
                            "working_commit_promoted",
                            step=step,
                            stage_id=self.current_phase,
                            commit=committed_sha,
                            passed_subgates=eval_metrics.get("passed_subgates", []),
                            stage_accepted=cur_stage_accepted,
                        )
            stage_evolver_res = self._agent_evolve_stage_plan(
                step=step,
                eval_metrics=eval_metrics,
                telemetry=telemetry,
                improved=improved,
                completed_nodes=completed_nodes,
            )
            self._maybe_auto_repair_goal_gate(
                step=step,
                eval_metrics=eval_metrics,
                completed_nodes=completed_nodes,
                improved=improved,
                stage_evolver_result=stage_evolver_res,
            )

            # Closed-Loop Workflow Evolution (Psi_t + Perf_t -> G_{t+1})
            workflow_dict, wf_diff = self.evolver.evolve(
                step=step,
                current_workflow=workflow_dict,
                telemetry=telemetry,
                eval_metrics=eval_metrics,
                improved=improved,
            )
            if wf_diff.get("mutated"):
                self._log_event(
                    "workflow_evolved",
                    step=step,
                    to_version=wf_diff["to_version"],
                    mutations=wf_diff["mutations"],
                )

            # Update Experience Bank & Gantt & steps.jsonl
            applied_steering_step: list[str] = []
            for n_out in completed_nodes.values():
                for st in n_out.get("applied_steering", []):
                    if st not in applied_steering_step:
                        applied_steering_step.append(st)

            exp_entry = {
                "step": step,
                "accepted": bool(eval_metrics.get("accepted", False)),
                "improved": improved,
                "speedup": eval_metrics.get("speedup", 1.0),
                "best_speedup": self.best_metrics.get("speedup", 1.0),
                "step_time_s": eval_metrics.get("step_time_s"),
                "tokens_per_s": eval_metrics.get("tokens_per_s"),
                "max_abs_err": eval_metrics.get("max_abs_err"),
                "strategies": eval_metrics.get("details", {}).get("strategies", []),
                "applied_steering": applied_steering_step,
            }
            self.experience_bank.append(exp_entry)

            self.all_gantt_steps = [
                s for s in self.all_gantt_steps if int(s.get("step", -1)) != step
            ]
            self.all_gantt_steps.append(
                {
                    "step": step,
                    "workflow_version": wf_diff["from_version"],
                    "telemetry": telemetry.to_dict(),
                    "nodes": sched_out["gantt"],
                }
            )
            (self.run_dir / "dag_gantt.json").write_text(
                json.dumps({"run_id": self.config.run_id, "steps": self.all_gantt_steps}, indent=2),
                encoding="utf-8",
            )

            step_record = {
                "step": step,
                "timestamp": time.time(),
                "eval_metrics": eval_metrics,
                "best_speedup": self.best_metrics.get("speedup", 1.0),
                "improved": improved,
                "accepted": bool(eval_metrics.get("accepted", False)),
                "committed_sha": committed_sha,
                "telemetry": telemetry.to_dict(),
                "workflow_version": wf_diff["to_version"],
                "workflow_mutations": wf_diff.get("mutations", []),
                "relax_autotune": {
                    "online": relax_summary.get("online", False),
                    "relax_gain": relax_summary.get("relax_gain", 0.0),
                    "hot_swapped_kernels": relax_summary.get("hot_swapped_kernels", 0),
                },
                "applied_steering": applied_steering_step,
                "codex_usage": self.codex.get_usage_summary(),
            }
            with (self.run_dir / "steps.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(step_record, ensure_ascii=False) + "\n")

            # Write verified round lesson into the repository JSON Memory Bank + run audit log
            try:
                sp_val = eval_metrics.get("speedup")
                outcome_tag = "promoted" if improved else ("accepted" if eval_metrics.get("accepted") else "rejected")
                self.memory_bank.write_lesson(
                    step=step,
                    task_name=self.config.task_name or "redrsi_task",
                    title=f"Step {step} ({outcome_tag}): speedup={sp_val} wf=W{wf_diff['to_version']}",
                    summary=f"commit={committed_sha[:10] if committed_sha else 'none'} | smoke_ok={eval_metrics.get('smoke_ok')} | parity_ok={eval_metrics.get('parity_ok')} | tok/s={eval_metrics.get('tokens_per_s')}",
                    outcome=outcome_tag,
                    speedup=float(sp_val) if sp_val is not None else None,
                    tags=[self.config.task_name or "redrsi", outcome_tag, f"W{wf_diff['to_version']}"],
                    persist_to_repo_bank=True,
                )
            except Exception:
                pass

            self._log_event(
                "step_completed",
                step=step,
                speedup=eval_metrics.get("speedup"),
                best_speedup=self.best_metrics.get("speedup"),
                improved=improved,
                workflow_version=wf_diff["to_version"],
            )

            if on_step_callback is not None:
                try:
                    on_step_callback(step_record)
                except Exception:
                    pass

            self.scheduler.mvcc.cleanup_step_worktrees(step)

            # Check deterministic `--pause-after-step` or live `--pause` / `--stop` inbox command
            if self._stop_requested:
                state = self._save_state_and_checkpoint(
                    status="stopped",
                    current_step=step,
                    next_step=step + 1,
                    workflow_dict=workflow_dict,
                )
                self._log_event("run_stopped", stopped_at_step=step, next_step=step + 1)
                return state

            if (self.config.pause_after_step and step == self.config.pause_after_step) or self._should_pause():
                if unlimited_steps or step < self.config.max_steps:
                    halt_status = "stopped" if self._stop_requested else "paused"
                    state = self._save_state_and_checkpoint(
                        status=halt_status,
                        current_step=step,
                        next_step=step + 1,
                        workflow_dict=workflow_dict,
                    )
                    self._log_event(f"run_{halt_status}", paused_at_step=step, next_step=step + 1)
                    return state

            self._save_state_and_checkpoint(
                status="running",
                current_step=step,
                next_step=step + 1,
                workflow_dict=workflow_dict,
            )

        final_state = self._save_state_and_checkpoint(
            status="completed",
            current_step=last_step,
            next_step=last_step + 1,
            workflow_dict=workflow_dict,
        )
        self._log_event(
            "run_completed",
            best_speedup=self.best_metrics.get("speedup", 1.0),
            best_tokens_per_s=self.best_metrics.get("tokens_per_s", 0.0),
            best_commit=self.best_commit,
        )
        return final_state
