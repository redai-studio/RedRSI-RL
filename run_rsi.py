#!/usr/bin/env python3
"""Top-Level One-Click Entrypoint for Infra-RSI (`run_rsi.py`).

Runs directly from repository root with standard Python 3 (`sys.path` self-configured,
zero `pip install` or `setup.py` required).

Examples:
  # Launch interactive TUI configurator
  python3 run_rsi.py --tui

  # Run a multi-step RSI campaign on DAPO Math-500
  python3 run_rsi.py --eval evaluation/eval_dapo_math500.py --steps 4

  # Synthesize evaluators from natural language via PlanAgent and run RSI
  python3 run_rsi.py --target-repo /path/to/repo \
    --eval-prompt "Optimize MoE grouped GEMM with max_abs_err <= 1e-3 and >= 1.25x speedup"

  # Pause, inject live human steering, and resume an active/paused run
  python3 run_rsi.py --run-id <run_id> --pause
  python3 run_rsi.py --run-id <run_id> --inject "Focus on grouped GEMM warp specialization"
  python3 run_rsi.py --resume <run_id>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.controller import (
    RSIRunConfig,
    RSIController,
    inject_gate_into_run,
    send_control_command,
)
from evaluation.gate_runner import strip_goal_prefix


def _find_latest_run_dir(logs_root: Path) -> Path | None:
    if not logs_root.exists():
        return None
    candidates = [
        d for d in logs_root.iterdir() if d.is_dir() and (d / "state.json").exists()
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda d: (d / "state.json").stat().st_mtime, reverse=True)
    return candidates[0]


def _resolve_control_run_dir(run_id: str, logs_root: Path) -> Path:
    if run_id:
        cand = Path(run_id)
        if cand.exists() and cand.is_dir():
            return cand.resolve()
        for root in (logs_root, REPO_ROOT / "runs", REPO_ROOT / "logs"):
            rc = (root / run_id).resolve()
            if rc.exists() and rc.is_dir():
                return rc
        return (logs_root / run_id).resolve()
    for root in (logs_root, REPO_ROOT / "runs", REPO_ROOT / "logs"):
        latest = _find_latest_run_dir(root)
        if latest is not None:
            return latest
    raise FileNotFoundError(f"No active or recent runs found under {logs_root}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Infra-RSI Standalone Recursive Self-Improvement Runner")
    p.add_argument("--config", default="", help="Load RSIRunConfig JSON file saved by TUI or user")
    p.add_argument("--tui", action="store_true", help="Launch interactive terminal config TUI before running")

    # Lifecycle control actions
    p.add_argument("--run-id", default="", help="Run ID (for new run or --pause / --inject target)")
    p.add_argument("--resume", default="", metavar="RUN_ID", help="Context-preserving resume of a paused run")
    p.add_argument("--pause", action="store_true", help="Send context-preserving pause command to --run-id (or latest run)")
    p.add_argument("--stop", action="store_true", help="Send graceful stop & deliverable packaging command to --run-id (or latest run)")
    p.add_argument("--inject", default="", metavar="INSTRUCTION", help="Inject live human steering instruction into active/paused run or initial run")
    p.add_argument("--inject-gate", default="", metavar="GATE_SCRIPT", help="Inject & execute a human-authored .sh or .py gate into an active/paused run")
    p.add_argument("--gate-mode", choices=["append", "replace"], default="append", help="Mode for --inject-gate (append | replace)")
    p.add_argument("--pause-after-step", type=int, default=0, help="Automatically checkpoint & pause after step N")

    # Core campaign settings
    p.add_argument("--target-repo", default="", help="Target Git repository path to optimize")
    p.add_argument("--gate", dest="gate_scripts", action="append", default=[], help="Human-authored .sh or .py gate script path (repeatable)")
    p.add_argument("--eval", dest="eval_script", default="evaluation/eval_dapo_math500.py", help="Evaluation gate script (.py or .sh)")
    p.add_argument("--eval-prompt", "--goal", dest="eval_prompt", default="", help="Natural-language /goal evaluation spec (inline text or .md/.txt file) for PlanAgent")
    p.add_argument("--workflow", dest="workflow_path", default="", help="Seed workflow YAML to start evolving from (defaults to workflow/default_workflow.yaml)")
    p.add_argument("--reset-workflow", action="store_true", help="Copy workflow/default_workflow.yaml to workflow/workflow.yaml before starting")
    p.add_argument("--no-evolve", action="store_true", help="Disable closed-loop workflow.yaml self-evolution")
    p.add_argument("--steps", type=int, default=4, help="Maximum RSI steps")
    p.add_argument("--extra-steps", type=int, default=0, help="Additional steps to add when using --resume")
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="Comma-separated GPU IDs")
    p.add_argument("--max-parallel", type=int, default=4, help="Max parallel agent workers")
    p.add_argument("--step-delay", type=float, default=0.05, help="Optional pacing delay per node in seconds")

    # Codex & Relax settings
    p.add_argument("--codex-mode", default=os.environ.get("CODEX_MODE", "auto"), choices=["auto", "cli", "http", "offline"])
    p.add_argument("--codex-model", default=os.environ.get("CODEX_MODEL", "gpt-5.4"))
    p.add_argument("--codex-base-url", default=os.environ.get("CODEX_BASE_URL", "https://api.openai.com/v1"))
    p.add_argument("--codex-proxy", default=os.environ.get("CODEX_PROXY", ""))
    p.add_argument("--relax-url", default=os.environ.get("RELAX_AUTOTUNE_SERVER", "http://127.0.0.1:18990"))
    p.add_argument("--logs-root", default="logs", help="Directory storing run logs & checkpoints")
    return p


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    norm_argv: list[str] = []
    for tok in raw_argv:
        low = tok.strip().lower()
        if low == "/goal":
            norm_argv.append("--goal")
        elif low.startswith("/goal:") or low.startswith("/goal "):
            norm_argv.extend(["--goal", strip_goal_prefix(tok)])
        else:
            norm_argv.append(tok)

    parser = build_parser()
    args = parser.parse_args(norm_argv)

    logs_root = Path(args.logs_root)
    if not logs_root.is_absolute():
        logs_root = (REPO_ROOT / logs_root).resolve()

    # 1. Interactive TUI launcher
    if args.tui:
        raise RuntimeError("Legacy TUI removed; use `redrsi-rl init` / `redrsi-rl up`")

        return run_tui_flow(initial_args=args)

    # 2. External `--pause` or `--stop` command on an active run
    if args.pause or args.stop:
        target_dir = _resolve_control_run_dir(args.run_id, logs_root)
        act = "stop" if args.stop else "pause"
        msg = send_control_command(target_dir, act, source="cli")
        print(json.dumps({"ok": True, "run_dir": str(target_dir), "control": msg}, indent=2))
        return 0

    # 2b. External `--inject-gate` command on an active/paused run
    if args.inject_gate:
        target_dir = _resolve_control_run_dir(args.run_id, logs_root)
        res = inject_gate_into_run(
            target_dir,
            gate_path=args.inject_gate,
            mode=args.gate_mode,
            execute_now=True,
            source="run_rsi_cli",
        )
        print(json.dumps(res, indent=2))
        return 0

    # 3. External `--inject` command on an existing run when `--run-id` exists (and not starting a new run)
    if args.inject and not args.resume and (
        (args.run_id and _resolve_control_run_dir(args.run_id, logs_root).exists() and (_resolve_control_run_dir(args.run_id, logs_root) / "state.json").exists())
        or (not args.run_id and not args.target_repo and not args.eval_prompt and (_find_latest_run_dir(logs_root) is not None or _find_latest_run_dir(REPO_ROOT / "runs") is not None) and "--steps" not in (argv or sys.argv[1:]) and "--eval" not in (argv or sys.argv[1:]))
    ):
        target_dir = _resolve_control_run_dir(args.run_id, logs_root)
        msg = send_control_command(target_dir, "inject", instruction=args.inject, sticky=True, source="cli")
        print(json.dumps({"ok": True, "run_dir": str(target_dir), "control": msg}, indent=2))
        return 0

    # 4. Context-preserving `--resume <run_id>`
    if args.resume:
        ctrl = RSIController.from_resume(
            args.resume,
            logs_root=logs_root,
            extra_steps=args.extra_steps,
        )
        if args.inject:
            send_control_command(ctrl.run_dir, "inject", instruction=args.inject, sticky=True, source="cli_resume")
        state = ctrl.run()
        print(json.dumps(state, indent=2))
        return 0

    # 5. Start new RSI campaign (from --config JSON or CLI flags)
    if args.config:
        cfg_data = json.loads(Path(args.config).read_text(encoding="utf-8"))
        cfg = RSIRunConfig(**{k: v for k, v in cfg_data.items() if k in RSIRunConfig.__dataclass_fields__})
    else:
        gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
        cfg = RSIRunConfig(
            run_id=args.run_id,
            target_repo=args.target_repo,
            eval_script=args.eval_script,
            eval_prompt=strip_goal_prefix(args.eval_prompt),
            gate_scripts=list(args.gate_scripts or []),
            workflow_path=args.workflow_path,
            reset_default_workflow=args.reset_workflow,
            enable_self_evolution=not args.no_evolve,
            max_steps=args.steps,
            gpu_ids=gpu_ids,
            max_parallel_agents=args.max_parallel,
            relax_server_url=args.relax_url,
            codex_mode=args.codex_mode,
            codex_model=args.codex_model,
            codex_base_url=args.codex_base_url,
            codex_proxy=args.codex_proxy,
            logs_root=str(logs_root),
            step_delay_s=args.step_delay,
            pause_after_step=args.pause_after_step,
        )

    ctrl = RSIController(cfg)
    if args.inject:
        send_control_command(ctrl.run_dir, "inject", instruction=args.inject, sticky=True, source="cli_init")

    state = ctrl.run()
    print(json.dumps(state, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
