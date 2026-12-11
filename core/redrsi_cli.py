#!/usr/bin/env python3
"""Unified Human-First CLI for RedRSI-RL (`redrsi-rl`).

Commands:
  - `redrsi-rl run <repo> [--cmd "..."] [--goal "..."] [--watch ...] [--gpus ...]`
  - `redrsi-rl up [redrsi.yaml]`
  - `redrsi-rl init`
  - `redrsi-rl status [run_id]`
  - `redrsi-rl ui [--port 18880]`
  - `redrsi-rl direct "<instruction>" [--run-id <id>]`
  - `redrsi-rl resume <run_id>`
  - `redrsi-rl export <run_id> [--out <dir>]`

Key Design:
  - **No custom gate required**:
    * With `--cmd`: automatically wraps the Relax training command in an Auto-Gate
      that runs baseline, parses Relax native `=> step k` / `=> perf k` metrics,
      checks curve similarity (no NaN / no degradation), and emits `GATE_CURVE` + `GATE_METRIC`.
    * With `--goal` (0->1 implementation + optimization): delegates directly to
      PlanAgent to synthesize the fail-fast short-circuit gate chain
      `[impl_gates -> opt_gates]` and launches immediately without blocking prompts.
  - **Launch-time metrics contract**: `--watch` (or `redrsi.yaml: watch`) persists
    `<run_dir>/metrics_schema.json` upfront so unreported metrics render as `"无此数据"`.
  - **3-Channel Agent Backend**: `codex` (Codex CLI account), `openai` (custom endpoint + key),
    `anthropic` (custom endpoint + key).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.metrics_schema import build_metrics_schema, save_metrics_schema
from core.yaml_lite import load_yaml_file

AUTO_GATE_TEMPLATE = """#!/usr/bin/env bash
# Auto-generated RedRSI-RL Relax Metric Gate (no manual gate scripting required)
set -uo pipefail
REPO_DIR="${{RSI_REPO_DIR:-$(pwd)}}"
RUNG="${{RSI_RUNG:-full}}"
STEP_ID="${{RSI_STEP:-0}}"
BRANCH="${{RSI_BRANCH:-main}}"
STATE_DIR="${{REDRSI_RUN_DIR:-${{RELAX_RSI_RUN_DIR:-${{RSI_RUN_DIR:-/tmp/redrsi_auto_gate_shared}}}}}}"
mkdir -p "$STATE_DIR"
BASE_JSON="$STATE_DIR/auto_gate_baseline.json"
LOG_FILE="$STATE_DIR/train_${{RUNG}}_s${{STEP_ID}}_${{BRANCH}}.log"

cd "$REPO_DIR"
TRAIN_CMD={train_cmd_quoted}

echo "[RedRSI Auto-Gate] Executing training in $REPO_DIR (rung=$RUNG): $TRAIN_CMD"
set +e
bash -lc "$TRAIN_CMD" > "$LOG_FILE" 2>&1
RC=$?
set -e

python3 - "$LOG_FILE" "$RC" "$BASE_JSON" "$RUNG" <<'PY'
import json, math, re, sys
from pathlib import Path

log_path, rc_str, base_path, rung = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4]
rc = int(rc_str)
text = Path(log_path).read_text(encoding="utf-8", errors="replace") if Path(log_path).is_file() else ""

# Parse Relax native `=> step k: {{...}}` and `=> perf k: {{...}}` plus generic key=val logs
step_curves = {{}}
perf_step_times = []
perf_toks = []
perf_mfu = []
nan_seen = False

for line in text.splitlines():
    if re.search(r"\\b(nan|inf)\\b", line, re.I) and ("loss" in line.lower() or "grad" in line.lower()):
        nan_seen = True
    m_step = re.search(r"=>\\s*(?:step|rollout)\\s+(\\d+)\\s*:\\s*(\\{{.*\\}})", line)
    if m_step:
        st = int(m_step.group(1))
        try:
            obj = json.loads(m_step.group(2).replace("'", '"'))
            if isinstance(obj, dict):
                curve_pt = {{"step": st}}
                for k, v in obj.items():
                    if isinstance(v, (int, float)) and not math.isnan(v) and not math.isinf(v):
                        step_curves.setdefault(k, []).append((st, float(v)))
                        curve_pt[k] = float(v)
                if len(curve_pt) > 1:
                    print("GATE_CURVE " + json.dumps(curve_pt, ensure_ascii=False))
        except Exception:
            pass
    m_perf = re.search(r"=>\\s*perf\\s+(\\d+)\\s*:\\s*(\\{{.*\\}})", line)
    if m_perf:
        try:
            obj = json.loads(m_perf.group(2).replace("'", '"'))
            if isinstance(obj, dict):
                st_t = None
                for tk in ("step_time_s", "step_time", "perf/step_time", "perf/total_time", "iter_time", "time_s"):
                    if tk in obj and float(obj[tk]) > 0:
                        st_t = float(obj[tk])
                        perf_step_times.append(st_t)
                        break
                if st_t is None:
                    rt = float(obj.get("perf/rollout_time") or 0.0)
                    at = float(obj.get("perf/actor_train_time") or 0.0)
                    if rt + at > 0:
                        st_t = rt + at
                        perf_step_times.append(st_t)
                tok_found = False
                for pk in ("tokens_per_s", "tok_s", "throughput", "samples_per_s", "perf/step_token_per_s", "perf/actor_train_tok_per_s"):
                    if pk in obj and float(obj[pk]) > 0:
                        perf_toks.append(float(obj[pk]))
                        tok_found = True
                        break
                if not tok_found and obj.get("perf/actor_train_tokens") and st_t and st_t > 0:
                    perf_toks.append(float(obj["perf/actor_train_tokens"]) / st_t)
                for mk in ("mfu", "mfu_e2e_pct", "perf/mfu", "model_flops_utilization"):
                    if mk in obj and float(obj[mk]) > 0:
                        perf_mfu.append(float(obj[mk]))
                        break
        except Exception:
            pass

smoke_ok = (rc == 0) and (not nan_seen)
step_time_s = sum(perf_step_times[-3:]) / len(perf_step_times[-3:]) if perf_step_times else 0.0
tokens_per_s = sum(perf_toks[-3:]) / len(perf_toks[-3:]) if perf_toks else 0.0
mfu_pct = sum(perf_mfu[-3:]) / len(perf_mfu[-3:]) if perf_mfu else 0.0

# Compare against baseline (if exists) or record baseline on first successful run
parity_ok = smoke_ok
max_abs_err = 0.0
speedup = 1.0 if smoke_ok else 0.0

if smoke_ok:
    if not base_path.is_file():
        base_path.write_text(json.dumps({{
            "step_time_s": step_time_s,
            "tokens_per_s": tokens_per_s,
            "curves": step_curves,
        }}, indent=2), encoding="utf-8")
    else:
        base = json.loads(base_path.read_text(encoding="utf-8"))
        b_tok = float(base.get("tokens_per_s") or 0.0)
        b_st = float(base.get("step_time_s") or 0.0)
        if b_tok > 0 and tokens_per_s > 0:
            speedup = round(tokens_per_s / b_tok, 4)
        elif b_st > 0 and step_time_s > 0:
            speedup = round(b_st / step_time_s, 4)
        # Curve similarity check:
        # - Loss metrics: strict two-sided |cur - base| <= tol
        # - Reward metrics: one-sided regression check max(0, base - cur) so higher reward is never rejected
        b_curves = base.get("curves") or {{}}
        loss_diffs = []
        reward_regressions = []
        for k in ("train/loss", "loss", "reward/mean", "reward"):
            if k in step_curves and k in b_curves:
                b_map = {{int(s): float(v) for s, v in b_curves[k]}}
                for s, v in step_curves[k]:
                    if int(s) in b_map:
                        bv = b_map[int(s)]
                        cv = float(v)
                        if "reward" in k:
                            reward_regressions.append(max(0.0, bv - cv))
                        else:
                            loss_diffs.append(abs(cv - bv))
        tol_loss = float({default_tol})
        tol_reward = max(tol_loss, 0.15)
        all_errs = loss_diffs + reward_regressions
        if all_errs:
            max_abs_err = round(max(all_errs), 6)
            loss_ok = (max(loss_diffs) <= tol_loss) if loss_diffs else True
            reward_ok = (max(reward_regressions) <= tol_reward) if reward_regressions else True
            parity_ok = bool(loss_ok and reward_ok)

accepted = bool(smoke_ok and parity_ok)
metric_out = {{
    "smoke_ok": smoke_ok,
    "parity_ok": parity_ok,
    "accepted": accepted,
}}
if smoke_ok:
    if max_abs_err > 0 or base_path.is_file():
        metric_out["max_abs_err"] = max_abs_err
    if step_time_s > 0:
        metric_out["step_time_s"] = round(step_time_s, 4)
    if tokens_per_s > 0:
        metric_out["tokens_per_s"] = round(tokens_per_s, 2)
    if mfu_pct > 0:
        metric_out["mfu_e2e_pct"] = round(mfu_pct, 2)
    if speedup > 0:
        metric_out["speedup"] = speedup

print("GATE_METRIC " + json.dumps(metric_out, ensure_ascii=False))
sys.exit(0 if accepted else 1)
PY
"""


def _write_auto_gate_script(train_cmd: str, default_tol: float = 0.05) -> Path:
    fd, tmp_name = tempfile.mkstemp(prefix="redrsi_autogate_", suffix=".sh")
    os.close(fd)
    p = Path(tmp_name)
    content = AUTO_GATE_TEMPLATE.format(
        train_cmd_quoted=shlex.quote(train_cmd),
        default_tol=repr(float(default_tol)),
    )
    p.write_text(content, encoding="utf-8")
    p.chmod(0o755)
    return p


def _apply_backend_env(args: argparse.Namespace, cfg: dict[str, Any] | None = None) -> None:
    agent_cfg = (cfg or {}).get("agent") or {}
    backend = getattr(args, "backend", None) or agent_cfg.get("backend") or ""
    model = getattr(args, "model", None) or agent_cfg.get("model") or ""
    api_base = getattr(args, "api_base", None) or agent_cfg.get("api_base") or ""
    api_key = getattr(args, "api_key", None) or agent_cfg.get("api_key") or ""
    mem_skill_cmd = getattr(args, "memory_skill_cmd", None) or (cfg or {}).get("memory_skill_cmd") or ""
    mem_skill_url = getattr(args, "memory_skill_url", None) or (cfg or {}).get("memory_skill_url") or ""

    if backend:
        b = backend.strip().lower()
        if b == "codex":
            os.environ["CODEX_MODE"] = "cli"
        elif b == "openai":
            os.environ["CODEX_MODE"] = "openai"
            os.environ["CODEX_ENDPOINT_STYLE"] = "chat_completions"
        elif b == "anthropic":
            os.environ["CODEX_MODE"] = "anthropic"
            os.environ["CODEX_ENDPOINT_STYLE"] = "anthropic"
        else:
            os.environ["CODEX_MODE"] = b
    if model:
        os.environ["CODEX_MODEL"] = str(model)
    if api_base:
        os.environ["CODEX_BASE_URL"] = str(api_base)
    if api_key:
        os.environ["CODEX_API_KEY"] = str(api_key)
    if mem_skill_cmd:
        os.environ["REDRSI_MEMORY_SKILL_CMD"] = str(mem_skill_cmd)
    if mem_skill_url:
        os.environ["REDRSI_MEMORY_SKILL_URL"] = str(mem_skill_url)


def _delegate_to_launcher(argv: list[str]) -> int:
    launcher = REPO_ROOT / "core" / "cli_launcher.py"
    proc = subprocess.run([sys.executable, str(launcher)] + argv)
    return int(proc.returncode)


def _cmd_run(args: argparse.Namespace, cfg: dict[str, Any] | None = None) -> int:
    _apply_backend_env(args, cfg)
    cfg = cfg or {}

    repo = args.repo or cfg.get("repo") or str(REPO_ROOT / "Relax")
    name = args.name or cfg.get("name") or Path(repo).name
    train_cmd_raw = args.cmd or (cfg.get("eval") or {}).get("cmd") or ""
    # Expand shell-style ${VAR:-default} and $VAR in eval.cmd
    import re as _re
    def _expand_shell_env(s: str) -> str:
        def _rep(m: Any) -> str:
            var, default = m.group(1), m.group(2)
            return os.environ.get(var) or default
        s = _re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*):-([^}]*)\}", _rep, s)
        return os.path.expandvars(s)
    train_cmd = _expand_shell_env(str(train_cmd_raw)) if train_cmd_raw else ""
    repo_path = Path(repo).expanduser().resolve()
    if (repo_path / ".git").exists():
        import time as _t
        wt_root = Path(os.environ.get("RSI_RUNS_ROOT", str(REPO_ROOT / "runs"))) / "_worktrees"
        wt_root.mkdir(parents=True, exist_ok=True)
        iso_wt = wt_root / f"{name}_{_t.strftime('%Y%m%d_%H%M%S')}"
        try:
            subprocess.run(
                ["git", "-C", str(repo_path), "worktree", "add", "--detach", str(iso_wt), "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            )
            repo = str(iso_wt)
        except Exception:
            pass
    goal = args.goal or cfg.get("goal") or ""
    gate_text = args.gate_text or (cfg.get("eval") or {}).get("rule") or ""
    custom_gate = args.gate or (cfg.get("eval") or {}).get("gate") or ""
    gpus = args.gpus or str((cfg.get("hardware") or {}).get("gpus") or "0,1,2,3,4,5,6,7")
    if args.steps is not None:
        steps = int(args.steps)
    elif "steps" in cfg and cfg.get("steps") is not None:
        steps = int(cfg["steps"])
    else:
        steps = 0
    workflow = args.workflow or cfg.get("workflow") or ""
    task_type = args.task_type or cfg.get("task_type") or "rl"
    watch_raw = args.watch or cfg.get("watch") or []
    if isinstance(watch_raw, str):
        watch_list = [x.strip() for x in watch_raw.split(",") if x.strip()]
    else:
        watch_list = [str(x).strip() for x in watch_raw if str(x).strip()]

    mode = "optimization" if train_cmd else "implementation"
    schema = build_metrics_schema(
        watch=watch_list or None,
        task_type=task_type,
        mode=mode,
        gate_text=gate_text,
    )

    # Pass launch-time metrics_schema via env so controller writes it cleanly at startup
    os.environ["REDRSI_LAUNCH_METRICS_SCHEMA"] = json.dumps(schema, ensure_ascii=False)

    launcher_argv = [
        "run",
        "--name", str(name),
        "--target-repo", str(repo),
        "--steps", str(steps),
        "--gpus", str(gpus),
    ]
    if workflow:
        launcher_argv.extend(["--workflow", str(workflow)])
    if args.daemon:
        launcher_argv.append("--daemon")
    if args.no_webui:
        launcher_argv.append("--no-webui")
    if args.webui_port:
        launcher_argv.extend(["--webui-port", str(args.webui_port)])

    # Gate resolution: custom_gate > Auto-Gate(--cmd) > PlanAgent unified goal(--goal)
    if custom_gate:
        launcher_argv.extend(["--gate", str(custom_gate)])
    elif train_cmd:
        auto_gate_p = _write_auto_gate_script(train_cmd, default_tol=float(args.tol or 0.05))
        launcher_argv.extend(["--gate", str(auto_gate_p)])
    else:
        combined_goal = goal or f"Implement and optimize {name} in {repo}"
        if gate_text:
            combined_goal = f"{combined_goal}\n验收要求：{gate_text}"
        launcher_argv.extend(["--goal", combined_goal])

    if goal and (custom_gate or train_cmd):
        inject_txt = goal + (f"\n验收要求：{gate_text}" if gate_text else "")
        launcher_argv.extend(["--inject", inject_txt])

    return _delegate_to_launcher(launcher_argv)


def _cmd_up(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config).expanduser().resolve()
    if not cfg_path.is_file():
        print(f"[redrsi-rl] Error: config file not found: {cfg_path}", file=sys.stderr)
        return 1
    cfg = load_yaml_file(cfg_path)
    if not isinstance(cfg, dict):
        print(f"[redrsi-rl] Error: invalid YAML in {cfg_path}", file=sys.stderr)
        return 1
    # Resolve relative repo/workflow paths against config directory
    if cfg.get("repo") and not Path(str(cfg["repo"])).is_absolute():
        cand = (cfg_path.parent / str(cfg["repo"])).resolve()
        if cand.exists():
            cfg["repo"] = str(cand)
        else:
            cfg["repo"] = str((REPO_ROOT / str(cfg["repo"])).resolve())
    return _cmd_run(args, cfg=cfg)


def _cmd_init(args: argparse.Namespace) -> int:
    out = Path(args.output or "redrsi.yaml")
    template = """# RedRSI-RL Experiment Configuration
name: my-relax-experiment
repo: ./Relax
task_type: rl            # rl | sft | kernel
steps: 0
hardware:
  gpus: "0,1,2,3,4,5,6,7"
agent:
  backend: codex         # codex | openai | anthropic
  model: gpt-5.4
goal: |
  Optimize RL throughput while preserving training accuracy.
eval:
  # Provide `cmd` for optimization tasks (no custom gate needed),
  # or omit `cmd` for 0->1 implementation tasks (Agent builds fail-fast gate chain).
  cmd: "bash scripts/train.sh"
  rule: "实现时要求跑通且 Loss 下降；优化时要求与基线曲线一致且最大化吞吐"
watch:
  - reward/mean
  - train/loss
  - perf/tokens_per_s
  - perf/step_time_s
"""
    out.write_text(template, encoding="utf-8")
    print(f"[redrsi-rl] Wrote starter config -> {out.resolve()}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    runs_root = Path(os.environ.get("RSI_RUNS_ROOT", str(REPO_ROOT / "runs")))
    run_dir = runs_root / args.run_id
    if not run_dir.is_dir():
        print(f"[redrsi-rl] Run not found: {run_dir}", file=sys.stderr)
        return 1
    out_dir = Path(args.out or f"./export_{args.run_id}").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for rel in ("state.json", "steps.jsonl", "training_curves.jsonl", "metrics_schema.json", "memory_audit.jsonl", "workflow.yaml"):
        src = run_dir / rel
        if src.is_file():
            shutil.copy2(src, out_dir / rel)
    deliv = run_dir / "deliverables"
    if deliv.is_dir():
        shutil.copytree(deliv, out_dir / "deliverables", dirs_exist_ok=True)
    print(f"[redrsi-rl] Exported experiment artifacts & patch -> {out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="redrsi-rl",
        description="RedRSI-RL: Self-Evolving Multi-Agent Recursive Self-Improvement CLI",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # run
    p_run = sub.add_parser("run", help="Launch a new RedRSI-RL experiment")
    p_run.add_argument("repo", nargs="?", default="", help="Target repository path (default: ./Relax)")
    p_run.add_argument("--name", default="", help="Experiment name")
    p_run.add_argument("--cmd", default="", help="Training command (auto-wrapped with Relax metric gate)")
    p_run.add_argument("--goal", default="", help="Natural-language implementation/optimization goal")
    p_run.add_argument("--rule", dest="gate_text", default="", help="Unified natural-language acceptance rule (impl + opt)")
    p_run.add_argument("--gate", default="", help="Optional strict custom gate script")
    p_run.add_argument("--watch", default="", help="Comma-separated Relax metrics for WebUI dashboard")
    p_run.add_argument("--task-type", default="rl", choices=["rl", "sft", "kernel", "auto"])
    p_run.add_argument("--tol", type=float, default=0.05, help="Default curve similarity tolerance")
    p_run.add_argument("--gpus", default="", help="GPU/NPU IDs, e.g. 0,1,2,3,4,5,6,7")
    p_run.add_argument("--steps", type=int, default=None, help="Max RSI rounds (0 = unlimited)")
    p_run.add_argument("--workflow", default="", help="Seed workflow YAML path")
    p_run.add_argument("--backend", default="", choices=["", "codex", "openai", "anthropic"])
    p_run.add_argument("--model", default="", help="LLM model name (default: gpt-5.4)")
    p_run.add_argument("--api-base", default="", help="Custom OpenAI/Anthropic API endpoint")
    p_run.add_argument("--api-key", default="", help="Custom API key")
    p_run.add_argument("--memory-skill-cmd", default="", help="External Memory Skill CLI command")
    p_run.add_argument("--memory-skill-url", default="", help="External Memory Center HTTP endpoint")
    p_run.add_argument("--daemon", action="store_true", help="Run detached in background")
    p_run.add_argument("--no-webui", action="store_true", help="Disable auto-starting WebUI")
    p_run.add_argument("--webui-port", type=int, default=0)

    # up
    p_up = sub.add_parser("up", help="Launch experiment from redrsi.yaml")
    p_up.add_argument("config", nargs="?", default="redrsi.yaml", help="Path to redrsi.yaml")
    p_up.add_argument("--repo", default="")
    p_up.add_argument("--name", default="")
    p_up.add_argument("--cmd", default="")
    p_up.add_argument("--goal", default="")
    p_up.add_argument("--rule", dest="gate_text", default="")
    p_up.add_argument("--gate", default="")
    p_up.add_argument("--watch", default="")
    p_up.add_argument("--task-type", default="")
    p_up.add_argument("--tol", type=float, default=0.05)
    p_up.add_argument("--gpus", default="")
    p_up.add_argument("--steps", type=int, default=None, help="Max RSI rounds (0 = unlimited)")
    p_up.add_argument("--workflow", default="")
    p_up.add_argument("--backend", default="")
    p_up.add_argument("--model", default="")
    p_up.add_argument("--api-base", default="")
    p_up.add_argument("--api-key", default="")
    p_up.add_argument("--memory-skill-cmd", default="")
    p_up.add_argument("--memory-skill-url", default="")
    p_up.add_argument("--daemon", action="store_true")
    p_up.add_argument("--no-webui", action="store_true")
    p_up.add_argument("--webui-port", type=int, default=0)

    # init
    p_init = sub.add_parser("init", help="Generate starter redrsi.yaml")
    p_init.add_argument("-o", "--output", default="redrsi.yaml")

    # status / ui / direct / resume / export
    p_st = sub.add_parser("status", help="Show experiment status")
    p_st.add_argument("run_id", nargs="?", default="")

    p_ui = sub.add_parser("ui", help="Start standalone WebUI dashboard")
    p_ui.add_argument("--port", type=int, default=18880)

    p_dir = sub.add_parser("direct", help="Inject live human steering directive or gate-repair feedback into running experiment")
    p_dir.add_argument("instruction", help="Directive or gate-feedback text")
    p_dir.add_argument("--run-id", default="")
    p_dir.add_argument(
        "--gate-feedback",
        action="store_true",
        help="Route feedback to PlanAgent to repair broken auto-synthesized gate infrastructure (without weakening criteria)",
    )

    p_res = sub.add_parser("resume", help="Resume a paused/stopped experiment")
    p_res.add_argument("run_id")

    p_exp = sub.add_parser("export", help="Export best patch & experiment telemetry")
    p_exp.add_argument("run_id")
    p_exp.add_argument("--out", default="")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "up":
        return _cmd_up(args)
    if args.command == "init":
        return _cmd_init(args)
    if args.command == "status":
        return _delegate_to_launcher(["status"] + ([args.run_id] if args.run_id else []))
    if args.command == "ui":
        return _delegate_to_launcher(["webui", "--port", str(args.port)])
    if args.command == "direct":
        if getattr(args, "gate_feedback", False):
            from core.controller import send_control_command
            runs_root = REPO_ROOT / "runs"
            run_id = args.run_id
            if not run_id:
                cands = sorted(
                    [p for p in runs_root.iterdir() if p.is_dir() and (p / "state.json").is_file()],
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if not cands:
                    print("No active runs found under runs/", file=sys.stderr)
                    return 1
                run_id = cands[0].name
            run_dir = runs_root / run_id
            send_control_command(run_dir, "repair_gate", instruction=args.instruction)
            print(f"Queued PlanAgent gate-repair feedback for {run_id}: {args.instruction[:120]}")
            return 0
        cmd = ["inject", args.instruction]
        if args.run_id:
            cmd.extend(["--run-id", args.run_id])
        return _delegate_to_launcher(cmd)
    if args.command == "resume":
        return _delegate_to_launcher(["resume", args.run_id])
    if args.command == "export":
        return _cmd_export(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
