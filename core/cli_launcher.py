#!/usr/bin/env python3
"""Unified User-Facing CLI & Workspace Orchestrator for relax-rsi (`core/cli_launcher.py`).

Provides an `openrsi-infra (main)`-style unified startup & lifecycle experience while
preserving relax-rsi's core design principles:
  1. **Zero Cowork / External Platform Dependency**: Uses relax-rsi's standalone local WebUI
     (`webui/server.py`) reading experiment folders directly from disk (`runs/<run_id>/`).
  2. **1-Run-1-Folder Workspace (`runs/<run_id>/`)**: Every RSI campaign produces a
     self-contained directory containing telemetry, DAG Gantt, evolved `workflow.yaml`
     snapshots, and `deliverables/{DELIVERABLE_SUMMARY.md, best_optimization.patch, reproduce_eval.sh}`.
  3. **Seamless `recipes/*.sh` Compatibility**: Users can launch either via `./recipes/run_<task>.sh`
     or via `./relax-rsi run --recipe <task>` / `./relax-rsi run --target-repo ... /goal "..."`.
"""
from __future__ import annotations

import argparse
import datetime
import getpass
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.controller import (
    RSIRunConfig,
    RSIController,
    inject_gate_into_run,
    send_control_command,
)
from core.relax_autotune import DEFAULT_RELAX_URL, RelaxAutotuneClient
from evaluation.gate_runner import (
    generate_gate_template,
    is_goal_instruction,
    strip_goal_prefix,
)

DEFAULT_WEBUI_PORT = int(os.environ.get("RSI_WEBUI_PORT", "18880"))
DEFAULT_RUNS_ROOT = os.environ.get("RSI_RUNS_ROOT", str(REPO_ROOT / "runs"))

SCENARIO_PRESETS: dict[str, dict[str, str]] = {
    "dapo_math500": {
        "title": "DAPO-Math-500 Coupled / Distributed RL",
        "category": "Distributed RL (Full Pipeline)",
        "eval_script": "evaluation/eval_dapo_math500.py",
        "recipe_sh": "./recipes/run_dapo_math500.sh",
        "focus": "SGLang TP/concurrency + Megatron/Actor Triton kernels & KL parity",
    },
    "inkling2_mini": {
        "title": "Inkling-2-Mini 26.4B Sparse Looped-MoE",
        "category": "Sparse MoE Actor Synthesis",
        "eval_script": "evaluation/eval_inkling2_mini.py",
        "recipe_sh": "./recipes/run_inkling2_mini.sh",
        "focus": "Grouped GEMM, causal sconv, chunked vocab loss, & DDP overlap",
    },
    "clip_cov": {
        "title": "Clip-Cov Covariance-Regularized RL",
        "category": "0->1 RL Objective Onboarding",
        "eval_script": "evaluation/eval_clip_cov.py",
        "recipe_sh": "./recipes/run_clip_cov.sh",
        "focus": "4/4 covariance-clipping numerical gates, Triton loss, & offload",
    },
    "phi4_mini": {
        "title": "Phi-4-Mini LongRoPE GRPO Onboarding",
        "category": "0->1 Architecture Onboarding",
        "eval_script": "evaluation/eval_phi4_mini.py",
        "recipe_sh": "./recipes/run_phi4_mini.sh",
        "focus": "7/7 LongRoPE parity gates, eliminating host .item(), & CUDA Graphs",
    },
    "retool": {
        "title": "ReTool Multi-Turn Tool-Sandbox RL",
        "category": "Agentic Tool-Sandbox RL",
        "eval_script": "evaluation/eval_retool.py",
        "recipe_sh": "./recipes/run_retool.sh",
        "focus": "4/4 masked tool-response loss gates & async sandbox prefetch",
    },
    "squad": {
        "title": "SQuAD Data-Centric Post-Training QA",
        "category": "Data Curation & Co-Tuning",
        "eval_script": "evaluation/eval_squad.py",
        "recipe_sh": "./recipes/run_squad.sh",
        "focus": "Noisy span curation, QA head repair, & joint LR schedule co-tuning",
    },
}


# ---------------------------------------------------------------------------
# System & Workspace Helpers
# ---------------------------------------------------------------------------
def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _ensure_local_no_proxy() -> None:
    cur = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    items = [x.strip() for x in cur.split(",") if x.strip()]
    for host in ("127.0.0.1", "localhost"):
        if host not in items:
            items.append(host)
    joined = ",".join(items)
    os.environ["NO_PROXY"] = joined
    os.environ["no_proxy"] = joined


def is_port_open(host: str, port: int, timeout_s: float = 0.25) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout_s)
        return sock.connect_ex((host, port)) == 0


def detect_accelerator_info() -> tuple[str, list[int]]:
    """Detect NVIDIA GPUs (`nvidia-smi`) or Huawei Ascend NPUs (`npu-smi`)."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
            return f"{len(lines)} x {lines[0]} (CUDA)", list(range(len(lines)))
    except Exception:
        pass

    try:
        proc = subprocess.run(
            ["npu-smi", "info", "-l"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            chip_counts = [
                int(m.group(1))
                for m in re.finditer(r"Chip Count\s*:\s*(\d+)", proc.stdout)
            ]
            total_npus = sum(chip_counts)
            if total_npus <= 0:
                m_tot = re.search(r"Total Count\s*:\s*(\d+)", proc.stdout)
                if m_tot:
                    total_npus = int(m_tot.group(1))
            if total_npus > 0:
                card_cnt = len(chip_counts) or total_npus
                die_note = f" ({card_cnt} cards x {chip_counts[0]} dies)" if chip_counts and chip_counts[0] > 1 else ""
                return f"{total_npus} x Huawei Ascend NPU{die_note}", list(range(total_npus))
    except Exception:
        pass

    return "Local CPU / Simulated GPU Slice Mode", [0, 1, 2, 3, 4, 5, 6, 7]


def detect_gpu_summary() -> str:
    summary, _ = detect_accelerator_info()
    return summary


def resolve_runs_roots(primary_root: str | Path | None = None) -> list[Path]:
    roots: list[Path] = []
    candidates: list[Path] = []
    if primary_root:
        p = Path(primary_root)
        candidates.append(p if p.is_absolute() else (REPO_ROOT / p))
    candidates.append(Path(DEFAULT_RUNS_ROOT))
    if os.environ.get("RSI_LOGS_ROOT"):
        candidates.append(Path(os.environ["RSI_LOGS_ROOT"]))
    candidates.extend([REPO_ROOT / "runs", REPO_ROOT / "logs"])

    seen: set[Path] = set()
    for c in candidates:
        rc = c.resolve()
        if rc not in seen:
            seen.add(rc)
            roots.append(rc)
    return roots


def discover_runs(primary_root: str | Path | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_dirs: set[Path] = set()
    for root in resolve_runs_roots(primary_root):
        if not root.exists() or not root.is_dir():
            continue
        for d in root.iterdir():
            rd = d.resolve()
            if rd in seen_dirs or not rd.is_dir():
                continue
            state_p = rd / "state.json"
            if not state_p.is_file():
                continue
            seen_dirs.add(rd)
            try:
                st = json.loads(state_p.read_text(encoding="utf-8"))
            except Exception:
                continue

            pid = int(st.get("pid") or 0)
            pid_file = rd / "runner.pid"
            if pid_file.is_file():
                try:
                    pid = int(pid_file.read_text(encoding="utf-8").strip())
                except ValueError:
                    pass
            alive = is_pid_alive(pid)
            status = str(st.get("status", "unknown"))
            best = st.get("best_metrics") or {}
            records.append(
                {
                    "run_id": str(st.get("run_id") or rd.name),
                    "task_name": str(st.get("task_name") or st.get("recipe") or rd.name),
                    "status": status,
                    "pid": pid,
                    "pid_alive": alive,
                    "current_step": int(st.get("current_step", 0)),
                    "max_steps": int(st.get("max_steps", 0)),
                    "best_speedup": float(best.get("speedup", 1.0) or 1.0),
                    "tokens_per_s": float(best.get("tokens_per_s", 0.0) or 0.0),
                    "step_time_s": best.get("step_time_s"),
                    "workflow_version": int(st.get("workflow_version", 1)),
                    "updated_at": float(st.get("updated_at", state_p.stat().st_mtime)),
                    "run_dir": str(rd),
                    "target_repo": str(st.get("target_repo", "")),
                    "eval_script": str(st.get("eval_script", "")),
                    "state": st,
                }
            )
    records.sort(key=lambda r: r["updated_at"], reverse=True)
    return records


def resolve_run_dir(run_id_or_path: str, primary_root: str | Path | None = None) -> Path:
    if run_id_or_path:
        p = Path(run_id_or_path)
        if p.exists() and p.is_dir() and (p / "state.json").is_file():
            return p.resolve()
        for root in resolve_runs_roots(primary_root):
            cand = (root / run_id_or_path).resolve()
            if cand.is_dir() and (cand / "state.json").is_file():
                return cand
        raise FileNotFoundError(f"Run folder not found for {run_id_or_path!r}")

    runs = discover_runs(primary_root)
    if not runs:
        raise FileNotFoundError("No RSI run folders found under runs/ or logs/.")
    active = next((r for r in runs if r["status"] == "running"), runs[0])
    return Path(active["run_dir"])


def ensure_local_webui(
    *,
    runs_root: Path,
    host: str = "127.0.0.1",
    port: int = DEFAULT_WEBUI_PORT,
) -> str:
    runs_root.mkdir(parents=True, exist_ok=True)
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    if not is_port_open(connect_host, port):
        log_file = runs_root / "webui_server.log"
        extra_logs = REPO_ROOT / "logs"
        cmd = [
            sys.executable,
            str(REPO_ROOT / "webui" / "server.py"),
            "--host",
            host,
            "--port",
            str(port),
            "--logs-root",
            str(runs_root),
            "--extra-root",
            str(extra_logs),
        ]
        with log_file.open("a", encoding="utf-8") as fh:
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdin=subprocess.DEVNULL,
                stdout=fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        (runs_root / ".webui_server.pid").write_text(f"{proc.pid}\n", encoding="utf-8")
        for _ in range(15):
            if is_port_open(connect_host, port):
                break
            time.sleep(0.1)
    return f"http://{connect_host}:{port}"


# ---------------------------------------------------------------------------
# Subcommand 1: `./redrsi presets`
# ---------------------------------------------------------------------------
def cmd_presets(_args: argparse.Namespace) -> int:
    print("\n" + "═" * 86)
    print("  relax-rsi Built-In Post-Training & RL Scenario Presets (1-Run-1-Folder + WebUI)")
    print("═" * 86)
    for key, meta in SCENARIO_PRESETS.items():
        print(f"  • {key:<15} | {meta['title']} [{meta['category']}]")
        print(f"    ├─ Focus        : {meta['focus']}")
        print(f"    ├─ Recipe (.sh) : {meta['recipe_sh']} --steps 6")
        print(f"    └─ Unified CLI  : ./relax-rsi run --recipe {key} --steps 6")
    print("─" * 86)
    print("  Custom Git Repo   : ./relax-rsi run --target-repo /path/to/repo /goal \"Maximize tok/s with parity <= 1e-4\"")
    print("  Interactive TUI   : ./relax-rsi tui")
    print("═" * 86 + "\n")
    return 0


# ---------------------------------------------------------------------------
# Subcommand 2: `./relax-rsi check` (Zero-GPU Self-Check & Smoke Replay)
# ---------------------------------------------------------------------------
def cmd_check(_args: argparse.Namespace) -> int:
    t0 = time.time()
    print("\n" + "═" * 78)
    print("  relax-rsi Zero-GPU Environment & End-to-End Architecture Self-Check")
    print("═" * 78)

    checks: list[tuple[str, bool, str]] = []
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    checks.append(("Python >= 3.9 Runtime", sys.version_info >= (3, 9), f"Python {py_ver} ({sys.executable})"))

    git_bin = shutil.which("git")
    checks.append(("Git Worktree Engine", bool(git_bin), git_bin or "git missing"))

    from core.yaml_lite import dump_yaml, load_yaml, load_yaml_file

    wf_default = REPO_ROOT / "workflow" / "default_workflow.yaml"
    wf_obj = load_yaml_file(wf_default)
    rt_ok = load_yaml(dump_yaml(wf_obj)).get("name") == wf_obj.get("name")
    checks.append(("Declarative workflow.yaml Engine", rt_ok, f"{len(wf_obj.get('nodes', []))} DAG nodes loaded"))

    relax_probe = RelaxAutotuneClient(timeout_s=0.4).probe()
    checks.append(
        (
            "Relax Runtime Autotune Probe",
            True,
            f"{relax_probe.mode_label} ({relax_probe.server_url})",
        )
    )

    # Miniature 1-step deterministic offline replay in a temp workspace
    tmp_dir = Path(tempfile.mkdtemp(prefix="redrsi_selfcheck_"))
    try:
        wf_tmp = tmp_dir / "workflow.yaml"
        shutil.copy2(wf_default, wf_tmp)
        cfg = RSIRunConfig(
            run_id="selfcheck_smoke",
            task_name="Zero-GPU Replay Check",
            recipe="dapo_math500",
            eval_script="evaluation/eval_dapo_math500.py",
            workflow_path=str(wf_tmp),
            max_steps=1,
            codex_mode="offline",
            relax_server_url="http://127.0.0.1:19999",
            logs_root=str(tmp_dir / "runs"),
            step_delay_s=0.0,
        )
        ctrl = RSIController(cfg)
        final_st = ctrl.run()
        deliv_ok = (ctrl.run_dir / "deliverables" / "DELIVERABLE_SUMMARY.md").is_file()
        replay_ok = final_st.get("status") == "completed" and deliv_ok
        checks.append(
            (
                "1-Step DAG + WorktreeMVCC + Deliverable Replay",
                replay_ok,
                f"speedup={final_st.get('best_metrics', {}).get('speedup', 1.0):.2f}x, deliverables=OK",
            )
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    all_ok = True
    for name, ok, detail in checks:
        mark = "✓ PASS" if ok else "✗ FAIL"
        all_ok = all_ok and ok
        print(f"  [{mark}] {name:<44} : {detail}")

    elapsed = time.time() - t0
    print("─" * 78)
    if all_ok:
        print(f"  ✅ All {len(checks)} self-checks passed in {elapsed:.2f}s (0 GPU required). Ready to launch!")
    else:
        print(f"  ❌ One or more checks failed ({elapsed:.2f}s).")
    print("═" * 78 + "\n")
    return 0 if all_ok else 1


# ---------------------------------------------------------------------------
# Subcommand 3: `./redrsi list` & `./redrsi status [run_id]`
# ---------------------------------------------------------------------------
def _unicode_staircase(values: list[float]) -> str:
    if not values:
        return "—"
    blocks = "▁▂▃▄▅▆▇█"
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return blocks[4] * len(values)
    return "".join(blocks[min(7, int((v - lo) / (hi - lo) * 7.99))] for v in values)


def cmd_list(args: argparse.Namespace) -> int:
    runs = discover_runs(args.runs_root)
    webui_url = f"http://127.0.0.1:{args.webui_port}"
    print("\n" + "═" * 102)
    print(f"  relax-rsi Experiment Workspaces ({len(runs)} runs)  ·  Local WebUI: {webui_url}")
    print("═" * 102)
    if not runs:
        print("  No runs recorded yet. Try `./recipes/run_dapo_math500.sh --steps 4` or `./relax-rsi run --recipe dapo_math500`.")
        print("═" * 102 + "\n")
        return 0

    print(f"  {'RUN ID':<32} {'STATUS':<11} {'STEP':<7} {'BEST GAIN':<10} {'THROUGHPUT':<14} {'WF':<4} {'FOLDER'}")
    print("  " + "─" * 98)
    for r in runs:
        st_label = r["status"].upper()
        if r["status"] == "running" and not r["pid_alive"]:
            st_label = "STALE/IDLE"
        step_s = f"{r['current_step']}/{r['max_steps']}"
        gain_s = f"{r['best_speedup']:.2f}x"
        tps_s = f"{r['tokens_per_s']:,.1f} tok/s" if r["tokens_per_s"] > 0 else "—"
        wf_s = f"v{r['workflow_version']}"
        rel_dir = r["run_dir"]
        try:
            rel_dir = str(Path(r["run_dir"]).relative_to(REPO_ROOT))
        except ValueError:
            pass
        print(f"  {r['run_id']:<32} {st_label:<11} {step_s:<7} {gain_s:<10} {tps_s:<14} {wf_s:<4} {rel_dir}")
    print("═" * 102 + "\n")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    run_dir = resolve_run_dir(args.run_id, args.runs_root)
    st = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    steps: list[dict[str, Any]] = []
    steps_file = run_dir / "steps.jsonl"
    if steps_file.is_file():
        for ln in steps_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    steps.append(json.loads(ln))
                except json.JSONDecodeError:
                    pass

    base_m = st.get("baseline_metrics") or {}
    best_m = st.get("best_metrics") or {}
    curve_vals = [float(base_m.get("speedup", 1.0) or 1.0)] + [
        float(s.get("best_speedup", 1.0) or 1.0) for s in steps
    ]
    stair = _unicode_staircase(curve_vals)
    rid = st.get("run_id", run_dir.name)
    webui_link = f"http://127.0.0.1:{args.webui_port}/#run={rid}"
    deliv = st.get("deliverables") or {}

    seed_wf = st.get("seed_workflow_path", "")
    active_wf = st.get("workflow_path", "")
    active_gates = st.get("active_gates") or []

    st_plan = st.get("stage_plan") or {}
    st_ids = [str(s.get("id")) for s in (st_plan.get("stages") or []) if isinstance(s, dict) and s.get("id")]
    print("\n" + "═" * 82)
    print(f"  📊 relax-rsi Run Snapshot · `{rid}` ({st.get('status', 'unknown').upper()})")
    print("═" * 82)
    print(f"  Task Name        : {st.get('task_name', rid)}   (Author: {st.get('author', '—')})")
    print(f"  Workspace Folder : {run_dir}")
    print(f"  Target Git Repo  : {st.get('target_repo')}")
    print(f"  Commit Lineage   : {str(st.get('base_commit', ''))[:10]} -> {str(st.get('best_commit', ''))[:10]}")
    print(
        f"  Progress & Stage : Step {st.get('current_step', 0)}/{st.get('max_steps', 0)} · "
        f"Agent Stage `{st.get('current_phase', 'auto')}` · Workflow v{st.get('workflow_version', 1)}"
    )
    if st_ids:
        print(f"  Agent Stage Plan : {' -> '.join(st_ids)}  (by {st_plan.get('determined_by', 'agent')})")
    if seed_wf:
        print(f"  Workflow Seed    : {seed_wf} -> {active_wf}")
    if active_gates:
        g_summary = ", ".join(f"{g.get('name')} [{g.get('kind')}]" for g in active_gates)
        print(f"  Active Gates ({len(active_gates)}) : {g_summary}")
    print(f"  Relax Runtime    : {(st.get('relax_status') or {}).get('mode_label', 'OFFLINE')}")
    print("  " + "─" * 78)
    print(
        f"  Best Performance : {float(best_m.get('speedup', 1.0)):.3f}x speedup  |  "
        f"{float(best_m.get('tokens_per_s', 0.0)):,.1f} tok/s  |  "
        f"step_time={best_m.get('step_time_s', '—')}s"
    )
    print(f"  Staircase Curve  : [{stair}]  ({' -> '.join(f'{v:.2f}x' for v in curve_vals)})")
    if st.get("steering_history"):
        print(f"  Human Steering   : {st['steering_history']}")
    if deliv.get("summary_md"):
        print("  " + "─" * 78)
        print(f"  📄 Report        : {deliv.get('summary_md')}")
        print(f"  🩹 Git Patch     : {deliv.get('patch_file')}")
        print(f"  🔁 Reproduce     : {deliv.get('reproduce_sh')}")
    print(f"  🌐 Local WebUI   : {webui_link}")
    print("═" * 82 + "\n")
    return 0


# ---------------------------------------------------------------------------
# Subcommand 4: `./redrsi ui` (Standalone Local WebUI — Zero Cowork)
# ---------------------------------------------------------------------------
def cmd_ui(args: argparse.Namespace) -> int:
    runs_root = Path(args.runs_root).resolve()
    runs_root.mkdir(parents=True, exist_ok=True)
    if args.foreground:
        from webui.server import WebUIServer

        srv = WebUIServer(
            host=args.host,
            port=args.port,
            logs_root=runs_root,
            extra_roots=[REPO_ROOT / "logs", REPO_ROOT / "runs"],
        )
        print(f"🌐 [relax-rsi Standalone WebUI] Listening on {srv.url} (reading {runs_root} + logs/)", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            srv.shutdown()
        return 0

    url = ensure_local_webui(runs_root=runs_root, host=args.host, port=args.port)
    runs = discover_runs(runs_root)
    deep = f"{url}/#run={runs[0]['run_id']}" if runs else url
    print(f"🌐 [relax-rsi Standalone WebUI] Active in background: {deep}")
    print(f"   • Experiment folders scanned : {runs_root} (+ {REPO_ROOT / 'logs'})")
    print(f"   • Total discovered tasks     : {len(runs)}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand 5: Lifecycle Controls (`pause`, `inject`, `resume`, `stop`)
# ---------------------------------------------------------------------------
def cmd_pause(args: argparse.Namespace) -> int:
    run_dir = resolve_run_dir(args.run_id, args.runs_root)
    msg = send_control_command(run_dir, "pause", source="redrsi_cli")
    print(f"⏸  Sent context-preserving PAUSE to `{run_dir.name}` ({run_dir})")
    return 0 if msg else 1


def cmd_inject(args: argparse.Namespace) -> int:
    run_dir = resolve_run_dir(args.run_id, args.runs_root)
    if is_goal_instruction(args.instruction):
        res = inject_gate_into_run(
            run_dir,
            goal=args.instruction,
            mode="replace",
            execute_now=True,
            source="redrsi_cli_goal",
        )
        g = res["gate"]
        le = res.get("live_exec") or {}
        print(f"🎯 Synthesized & injected Class-1 `/goal` gate into `{run_dir.name}`:")
        print(f"   • Gate Suite : {g['path']}")
        if le:
            print(f"   • Live Check : {'PASS' if le.get('accepted') else 'FAIL'} (speedup={le.get('speedup', 0.0)}x, max_abs_err={le.get('max_abs_err')})")
        return 0

    msg = send_control_command(
        run_dir,
        "inject",
        instruction=args.instruction,
        sticky=True,
        source="redrsi_cli",
    )
    print(f"⚡ Injected live human steering into `{run_dir.name}`:")
    print(f"   \"{msg['instruction']}\"")
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    action = (getattr(args, "gate_action", "") or "inject").lower()
    target_arg = getattr(args, "gate_target", "") or ""

    if action == "init":
        out_path = Path(target_arg or "custom_gate.sh").expanduser()
        if out_path.suffix.lower() not in (".sh", ".py"):
            raise SystemExit("Gate template filename must end with .sh or .py (e.g. `./relax-rsi gate init my_gate.sh`)")
        if out_path.exists() and not getattr(args, "force", False):
            raise SystemExit(f"File already exists: {out_path} (pass --force to overwrite)")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(generate_gate_template(out_path.suffix), encoding="utf-8")
        out_path.chmod(0o755)
        print(f"✅ Created executable {out_path.suffix} gate template: {out_path.resolve()}")
        print(f"   • Launch with it : ./relax-rsi run --target-repo /path/to/repo --gate {out_path}")
        print(f"   • Inject mid-run : ./relax-rsi inject-gate {out_path} [--run-id <run_id>]")
        return 0

    if action == "list":
        run_dir = resolve_run_dir(args.run_id or target_arg, args.runs_root)
        st = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        gates = st.get("active_gates") or []
        print(f"\n🔒 Active Gates for `{run_dir.name}` (Agent active stage={st.get('current_phase', 'auto')}, {len(gates)} total):")
        for i, g in enumerate(gates, start=1):
            policy_label = " [mandatory human invariant]" if g.get("kind") in ("manual_sh", "manual_py") else " [stage-selective agent gate]"
            print(f"  {i}. [{g.get('kind')}] {g.get('name')}{policy_label} -> {g.get('path')}")
        print()
        return 0

    # Default: `inject` (either `--goal "..."` / `/goal "..."` or a `.sh` / `.py` gate file)
    run_dir = resolve_run_dir(args.run_id, args.runs_root)
    goal_text = (getattr(args, "goal", "") or "").strip()
    script_path = target_arg if action in ("inject", "") else action
    if is_goal_instruction(script_path) and not goal_text:
        goal_text = script_path
        script_path = ""

    if not goal_text and not script_path:
        raise SystemExit(
            "Provide either a `.sh`/`.py` gate script path (e.g. `./relax-rsi inject-gate ./my_gate.sh`) "
            "or `--goal \"...\"` (e.g. `./relax-rsi inject-gate /goal \"Verify parity <= 1e-4\"`)."
        )

    res = inject_gate_into_run(
        run_dir,
        gate_path=script_path,
        goal=goal_text,
        mode=args.mode,
        execute_now=not args.no_exec,
        source="relax_rsi_cli",
    )
    g = res["gate"]
    le = res.get("live_exec") or {}
    print("\n" + "═" * 80)
    print(f"  🔒 Injected Gate into `{run_dir.name}` (mode={res['mode'].upper()})")
    print("═" * 80)
    print(f"  • Gate Class & Name : [{g['kind']}] {g['name']}")
    print(f"  • Staged Gate Path  : {g['path']}")
    if le:
        verdict = "✅ PASS" if le.get("accepted") else "❌ REJECT"
        print(
            f"  • Live Verification : {verdict} (rc={le.get('returncode')}, "
            f"speedup={le.get('speedup', 0.0)}x, step_time={le.get('step_time_s')}s, "
            f"tokens/s={le.get('tokens_per_s')}, max_abs_err={le.get('max_abs_err')})"
        )
        if le.get("stdout_tail"):
            print(f"  • Gate Stdout Tail  : {le['stdout_tail'][:200]}")
        if le.get("stderr"):
            print(f"  • Gate Stderr       : {le['stderr'][:200]}")
    print("═" * 80 + "\n")
    return 0


def _spawn_detached_worker(cmd_argv: list[str], run_dir: Path) -> int:
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = run_dir / "daemon.log"
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with log_file.open("a", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            cmd_argv,
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    (run_dir / "runner.pid").write_text(f"{proc.pid}\n", encoding="utf-8")
    return proc.pid


def cmd_resume(args: argparse.Namespace) -> int:
    run_dir = resolve_run_dir(args.run_id, args.runs_root)
    runs_root = run_dir.parent
    webui_url = ""
    if not args.no_webui:
        webui_url = ensure_local_webui(runs_root=runs_root, port=args.webui_port)

    if args.daemon:
        argv = [
            sys.executable,
            str(REPO_ROOT / "run_rsi.py"),
            "--resume",
            str(run_dir),
            "--logs-root",
            str(runs_root),
            "--extra-steps",
            str(args.extra_steps),
        ]
        if args.inject:
            argv.extend(["--inject", args.inject])
        pid = _spawn_detached_worker(argv, run_dir)
        print(f"🚀 Resumed `{run_dir.name}` as SSH-safe background daemon (PID={pid})")
        print(f"   • Live log   : tail -f {run_dir / 'daemon.log'}")
        if webui_url:
            print(f"   • Local WebUI: {webui_url}/#run={run_dir.name}")
        return 0

    ctrl = RSIController.from_resume(run_dir, logs_root=runs_root, extra_steps=args.extra_steps)
    if args.inject:
        send_control_command(ctrl.run_dir, "inject", instruction=args.inject, sticky=True, source="cli_resume")
    print(f"▶  Resuming `{ctrl.config.run_id}` from Step {ctrl.start_step}/{ctrl.config.max_steps}...")
    if webui_url:
        print(f"🌐 Local WebUI: {webui_url}/#run={ctrl.config.run_id}")
    final_state = ctrl.run(on_step_callback=_make_live_step_printer(ctrl.config.max_steps))
    _print_completion_card(final_state, ctrl.run_dir, webui_url)
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    run_dir = resolve_run_dir(args.run_id, args.runs_root)
    send_control_command(run_dir, "stop", source="redrsi_cli")

    pid = 0
    pid_file = run_dir / "runner.pid"
    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
        except ValueError:
            pid = 0
    if not pid and (run_dir / "state.json").is_file():
        try:
            st0 = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
            pid = int(st0.get("pid") or 0)
        except Exception:
            pid = 0

    if pid and pid != os.getpid() and is_pid_alive(pid):
        print(f"⏳ Signaling daemon PID={pid} (`{run_dir.name}`) to checkpoint & package deliverables...", flush=True)
        for _ in range(25):
            if not is_pid_alive(pid):
                break
            try:
                cur_st = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
                if cur_st.get("status") in ("stopped", "paused", "completed"):
                    break
            except Exception:
                pass
            time.sleep(0.2)
        if is_pid_alive(pid):
            try:
                os.killpg(pid, signal.SIGTERM)
            except OSError:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass

    # Ensure state.json reflects stopped status, drains pending control inbox, and packages deliverables
    ctrl = RSIController.from_resume(run_dir, logs_root=run_dir.parent)
    ctrl._poll_control_inbox()
    wf_path = run_dir / "active_workflow_checkpoint.yaml"
    from core.yaml_lite import load_yaml_file

    wf_dict = load_yaml_file(wf_path) if wf_path.is_file() else load_yaml_file(REPO_ROOT / "workflow" / "default_workflow.yaml")
    st_cur = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    c_step = int(st_cur.get("current_step", 0))
    n_step = int(st_cur.get("next_step", c_step + 1))
    final_st = ctrl._save_state_and_checkpoint(
        status="stopped",
        current_step=c_step,
        next_step=n_step,
        workflow_dict=wf_dict,
    )
    deliv = final_st.get("deliverables") or {}
    print(f"✅ Run `{run_dir.name}` safely stopped and packaged!")
    print(f"   • Summary Report : {deliv.get('summary_md')}")
    print(f"   • Clean Patch    : {deliv.get('patch_file')}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand 6: `./redrsi run` (Unified Launch Flow + Pre-Launch Card)
# ---------------------------------------------------------------------------
def _make_live_step_printer(max_steps: int):
    def _printer(rec: dict[str, Any]) -> None:
        now_s = datetime.datetime.now().strftime("%H:%M:%S")
        step = int(rec.get("step", 0))
        em = rec.get("eval_metrics") or {}
        sp = float(em.get("speedup", 0.0) or 0.0)
        best_sp = float(rec.get("best_speedup", 1.0) or 1.0)
        tps = float(em.get("tokens_per_s", 0.0) or 0.0)
        wf_v = rec.get("workflow_version", 1)
        if rec.get("improved"):
            badge = "🟢 PROMOTED"
        elif rec.get("accepted"):
            badge = "🔵 VALID   "
        else:
            badge = "🔴 REJECTED"
        print(
            f"[{now_s}] [Step {step:02d}/{max_steps:02d}] {badge} | "
            f"trial={sp:.3f}x | best={best_sp:.3f}x | tok/s={tps:,.1f} | workflow=v{wf_v}",
            flush=True,
        )

    return _printer


def _print_completion_card(final_state: dict[str, Any], run_dir: Path, webui_url: str) -> None:
    rid = final_state.get("run_id", run_dir.name)
    status = str(final_state.get("status", "completed")).upper()
    best_m = final_state.get("best_metrics") or {}
    base_m = final_state.get("baseline_metrics") or {}
    deliv = final_state.get("deliverables") or {}
    print("\n" + "═" * 82)
    print(f"  🎉 relax-rsi Campaign {status} · `{rid}`")
    print("═" * 82)
    print(
        f"  📈 Verified Gain     : {float(base_m.get('speedup', 1.0)):.3f}x -> "
        f"{float(best_m.get('speedup', 1.0)):.3f}x  "
        f"({float(best_m.get('tokens_per_s', 0.0)):,.1f} tok/s, "
        f"step_time={best_m.get('step_time_s', '—')}s)"
    )
    print(f"  📁 Dedicated Folder  : {run_dir}")
    if deliv.get("summary_md"):
        print(f"  📄 Summary Report    : {deliv['summary_md']}")
        print(f"  🩹 Git Diff Patch    : {deliv['patch_file']}")
        print(f"  🔁 One-Click Repro   : {deliv['reproduce_sh']}")
    if webui_url:
        print(f"  🌐 Standalone WebUI  : {webui_url}/#run={rid}")
    print("═" * 82 + "\n")


def cmd_run(args: argparse.Namespace) -> int:
    if args.tui:
        raise RuntimeError("Legacy TUI removed; use `redrsi-rl init` / `redrsi-rl up`")

        return run_tui_flow(initial_args=args)

    runs_root = Path(args.runs_root)
    if not runs_root.is_absolute():
        runs_root = (REPO_ROOT / runs_root).resolve()
    runs_root.mkdir(parents=True, exist_ok=True)

    # Resolve recipe / preset defaults
    recipe_key = (args.recipe or "").strip().lower()
    if recipe_key and recipe_key not in SCENARIO_PRESETS:
        valid = ", ".join(SCENARIO_PRESETS.keys())
        raise SystemExit(f"Unknown --recipe {recipe_key!r}. Available presets: {valid}")

    preset_meta = SCENARIO_PRESETS.get(recipe_key, {})
    gate_scripts = [str(g).strip() for g in (getattr(args, "gate_scripts", None) or []) if str(g).strip()]
    raw_eval_arg = (args.eval_script or "").strip()
    if raw_eval_arg and raw_eval_arg.lower().endswith(".sh") and raw_eval_arg not in gate_scripts:
        gate_scripts.insert(0, raw_eval_arg)
    eval_script = raw_eval_arg or (gate_scripts[0] if gate_scripts else "") or preset_meta.get("eval_script") or "evaluation/eval_dapo_math500.py"
    goal_prompt = strip_goal_prefix(args.goal or args.eval_prompt or "")
    task_title = (
        args.name.strip()
        or preset_meta.get("title")
        or (f"Custom Goal: {goal_prompt[:42]}" if goal_prompt else Path(eval_script).stem.replace("eval_", ""))
    )
    author = (
        args.author.strip()
        or os.environ.get("RELAX_RSI_AUTHOR")
        or os.environ.get("REDRSI_AUTHOR")
        or getpass.getuser()
    )

    if recipe_key:
        stem = recipe_key
    elif args.name.strip():
        stem = re.sub(r"[^a-zA-Z0-9]+", "_", args.name.strip().lower()).strip("_")[:32] or "custom"
    elif goal_prompt:
        stem = re.sub(r"[^a-zA-Z0-9]+", "_", goal_prompt.strip().lower()).strip("_")[:28] or "goal"
    else:
        stem = Path(eval_script).stem.replace("eval_", "")
    run_id = args.run_id.strip() or f"rsi_{stem}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = (runs_root / run_id).resolve()

    # Validate explicit `--workflow <seed.yaml>` early so `--dry-run` and Launch Card show exact seed lineage
    raw_wf_arg = (args.workflow_path or "").strip()
    default_seed_wf = REPO_ROOT / "workflow" / "default_workflow.yaml"
    if raw_wf_arg:
        wf_cand = Path(raw_wf_arg).expanduser()
        wf_resolved = (Path.cwd() / wf_cand).resolve() if (not wf_cand.is_absolute() and (Path.cwd() / wf_cand).is_file()) else ((REPO_ROOT / wf_cand).resolve() if not wf_cand.is_absolute() else wf_cand.resolve())
        if not wf_resolved.is_file():
            raise SystemExit(f"Specified --workflow YAML file does not exist: {raw_wf_arg}")
        wf_display = f"Custom Seed ({wf_resolved}) -> {run_dir / 'workflow.yaml'}"
    else:
        wf_display = f"Default Seed ({default_seed_wf.relative_to(REPO_ROOT)}) -> {run_dir / 'workflow.yaml'}"

    if args.config:
        cfg_data = json.loads(Path(args.config).read_text(encoding="utf-8"))
        cfg = RSIRunConfig(**{k: v for k, v in cfg_data.items() if k in RSIRunConfig.__dataclass_fields__})
        if args.run_id:
            cfg.run_id = run_id
        run_id = cfg.run_id or run_id
        run_dir = (Path(cfg.logs_root if Path(cfg.logs_root).is_absolute() else REPO_ROOT / cfg.logs_root) / run_id).resolve()
    else:
        if args.gpus == "0,1,2,3,4,5,6,7":
            _, detected_ids = detect_accelerator_info()
            gpu_ids = detected_ids
        else:
            gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
        cfg = RSIRunConfig(
            run_id=run_id,
            task_name=task_title,
            author=author,
            recipe=recipe_key,
            target_repo=args.target_repo,
            eval_script=eval_script,
            eval_prompt=goal_prompt,
            gate_scripts=gate_scripts,
            workflow_path=raw_wf_arg,
            reset_default_workflow=not args.keep_workflow,
            enable_self_evolution=not args.no_evolve,
            max_steps=args.steps,
            gpu_ids=gpu_ids,
            max_parallel_agents=args.max_parallel,
            relax_server_url=args.relax_url,
            codex_mode=args.codex_mode,
            codex_model=args.codex_model,
            codex_base_url=args.codex_base_url,
            codex_proxy=args.codex_proxy,
            logs_root=str(runs_root),
            step_delay_s=args.step_delay,
            pause_after_step=args.pause_after_step,
        )

    relax_probe = RelaxAutotuneClient(server_url=cfg.relax_server_url, timeout_s=0.6).probe()
    gpu_summary = detect_gpu_summary()
    webui_preview = "Disabled (--no-webui)" if args.no_webui else f"http://127.0.0.1:{args.webui_port}/#run={run_id}"
    if cfg.eval_prompt and cfg.gate_scripts:
        eval_display = f"[Class 1 /goal] PlanAgent ({goal_prompt[:40]}...) + [Class 2 Manual] {', '.join(cfg.gate_scripts)}"
    elif cfg.eval_prompt:
        eval_display = f"[Class 1 · /goal Agent Gate] PlanAgent Auto-Synthesis ({goal_prompt[:52]}...)"
    elif cfg.gate_scripts:
        eval_display = f"[Class 2 · Manual .sh/.py Gate] {', '.join(cfg.gate_scripts)}"
    else:
        eval_display = cfg.eval_script
    repo_display = cfg.target_repo if cfg.target_repo else f"<auto-initialized sample repo inside {runs_root.name}/sample_repos/>"
    exec_mode = "SSH-Safe Detached Background Daemon (--daemon)" if args.daemon else "Foreground Live Stream"

    if not args.json_only:
        print("\n" + "═" * 82)
        print("  🚀 relax-rsi Post-Training & RL Optimization Launch Card")
        print("═" * 82)
        print(f"  📌 Task Name         : {cfg.task_name}  (author: {cfg.author})")
        print(f"  🆔 Run ID & Folder   : {run_id}  ->  {run_dir}")
        print(f"  🧭 Execution Mode    : {exec_mode}")
        print(f"  📦 Target Git Repo   : {repo_display} (isolated Git worktrees)")
        print(f"  🧪 Acceptance Gate   : {eval_display}")
        print(f"  🧬 Workflow DAG      : {wf_display} (self-evolve={'ON' if cfg.enable_self_evolution else 'OFF'}, steps={cfg.max_steps})")
        print(f"  🖥️ GPU Slice Pool    : GPUs {cfg.gpu_ids} ({gpu_summary}, max_parallel={cfg.max_parallel_agents})")
        print(f"  ⚡ Relax Hot-Swap    : {relax_probe.mode_label} ({cfg.relax_server_url})")
        print(f"  🧠 Codex LLM Backend : mode={cfg.codex_mode} · model={cfg.codex_model}")
        print(f"  🌐 Standalone WebUI  : {webui_preview}  (zero external platform required)")
        print("═" * 82)

    if args.dry_run:
        print("✓ [--dry-run] Launch configuration validated; exiting without starting trial execution.\n")
        return 0

    if not args.yes and not args.json_only and sys.stdin.isatty():
        try:
            ans = input("\n👉 Confirm and start relax-rsi campaign now? [Y/n]: ").strip().lower()
        except EOFError:
            ans = "y"
        if ans not in ("", "y", "yes"):
            print("Cancelled.")
            return 0

    webui_url = ""
    if not args.no_webui:
        webui_url = ensure_local_webui(runs_root=runs_root, port=args.webui_port)

    if args.daemon:
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg_file = run_dir / "launch_config.json"
        cfg_file.write_text(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        worker_argv = [
            sys.executable,
            str(REPO_ROOT / "run_rsi.py"),
            "--config",
            str(cfg_file),
            "--logs-root",
            str(runs_root),
        ]
        if args.inject:
            worker_argv.extend(["--inject", args.inject])
        pid = _spawn_detached_worker(worker_argv, run_dir)
        print(f"\n🛡️ Started detached relax-rsi background daemon (`{run_id}`, PID={pid})!")
        print(f"   • Dedicated Run Folder : {run_dir}")
        print(f"   • Live Daemon Log      : tail -f {run_dir / 'daemon.log'}")
        print(f"   • Terminal Snapshot    : ./relax-rsi status {run_id}")
        print(f"   • Pause / Steer / Stop : ./relax-rsi pause {run_id} | ./relax-rsi inject \"...\" --run-id {run_id} | ./relax-rsi stop {run_id}")
        if webui_url:
            print(f"   • Standalone WebUI     : {webui_url}/#run={run_id}\n")
        return 0

    ctrl = RSIController(cfg)
    if args.inject:
        send_control_command(ctrl.run_dir, "inject", instruction=args.inject, sticky=True, source="cli_init")

    cb = None if args.json_only else _make_live_step_printer(cfg.max_steps)
    final_state = ctrl.run(on_step_callback=cb)
    if args.json_only:
        print(json.dumps(final_state, indent=2))
    else:
        _print_completion_card(final_state, ctrl.run_dir, webui_url)
    return 0


def print_overview_banner() -> int:
    runs = discover_runs()
    print("\n" + "═" * 84)
    print("  relax-rsi · Self-Evolving Multi-Agent Post-Training & RL Optimizer")
    print("═" * 84)
    print("  1. Quick Self-Check (0 GPU, <3s) : ./relax-rsi check")
    print("  2. Browse Built-In Recipes       : ./relax-rsi presets")
    print("  3. One-Click Scenario Launch     : ./recipes/run_dapo_math500.sh --steps 6")
    print("                                  or ./relax-rsi run --recipe dapo_math500 [--workflow my_dag.yaml]")
    print("  4. Class-1 `/goal` Agent Gate    : ./relax-rsi run --target-repo /path/to/repo /goal \"Maximize tok/s, err<=1e-4\"")
    print("  5. Class-2 Manual .sh/.py Gate   : ./relax-rsi run --target-repo /path/to/repo --gate ./my_gate.sh")
    print("                                  or ./relax-rsi inject-gate ./my_gate.py [--run-id <id>]")
    print("  6. Interactive TUI & Local WebUI : ./relax-rsi tui   |   ./relax-rsi ui (http://127.0.0.1:18880)")
    print("  7. Inspect & Steer Active Runs   : ./relax-rsi list | status | pause | inject | inject-gate | resume | stop")
    print("─" * 84)
    if runs:
        latest = runs[0]
        print(
            f"  Latest Workspace : `{latest['run_id']}` [{latest['status'].upper()}] · "
            f"Step {latest['current_step']}/{latest['max_steps']} · "
            f"Best {latest['best_speedup']:.2f}x -> {latest['run_dir']}"
        )
    else:
        print("  Workspaces       : Each run creates an isolated folder under `runs/<run_id>/`.")
    print("═" * 84 + "\n")
    return 0


# ---------------------------------------------------------------------------
# Argument Parser Construction
# ---------------------------------------------------------------------------
def _add_run_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--recipe", "-r", default="", help="Built-in scenario preset (e.g. dapo_math500, inkling2_mini, clip_cov, phi4_mini, retool, squad)")
    p.add_argument("--name", default="", help="Human-readable task title shown in WebUI & deliverables")
    p.add_argument("--author", default="", help="Task author name")
    p.add_argument("--config", default="", help="Load RSIRunConfig JSON file")
    p.add_argument("--tui", action="store_true", help="Open interactive terminal TUI configurator before launch")
    p.add_argument("--run-id", default="", help="Explicit run_id (creates runs/<run_id>/)")
    p.add_argument("--target-repo", default="", help="Target Git repository path to optimize (uses isolated Git worktrees)")
    p.add_argument("--gate", dest="gate_scripts", action="append", default=[], help="Human-authored .sh or .py gate script path (repeatable for chained gates)")
    p.add_argument("--eval", dest="eval_script", default="", help="Evaluation gate script (.py or .sh)")
    p.add_argument("--goal", "--slo", dest="goal", default="", help="Natural-language /goal specification (PlanAgent synthesizes executable gate suite)")
    p.add_argument("--eval-prompt", default="", help="Alias for --goal (inline string or .md/.txt path)")
    p.add_argument("--workflow", dest="workflow_path", default="", help="Seed workflow YAML file to start evolving from (defaults to workflow/default_workflow.yaml)")
    p.add_argument("--keep-workflow", action="store_true", help="Keep current workflow/workflow.yaml instead of resetting from default_workflow.yaml")
    p.add_argument("--reset-workflow", action="store_true", help="Reset workflow/workflow.yaml from default_workflow.yaml (default behavior for fresh runs)")
    p.add_argument("--no-evolve", action="store_true", help="Disable closed-loop workflow.yaml self-evolution")
    p.add_argument("--steps", "--rounds", dest="steps", type=int, default=4, help="Maximum RSI optimization rounds")
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="Comma-separated GPU IDs")
    p.add_argument("--max-parallel", type=int, default=4, help="Max concurrent specialist agent branches")
    p.add_argument("--step-delay", type=float, default=0.05, help="Node pacing delay in seconds")
    p.add_argument("--pause-after-step", type=int, default=0, help="Deterministically checkpoint & pause after step N")
    p.add_argument("--inject", default="", help="Initial human steering instruction to seed Round 1")

    p.add_argument("--daemon", "-d", action="store_true", help="Run as SSH-disconnect-safe background daemon")
    p.add_argument("--yes", "-y", action="store_true", help="Skip interactive [Y/n] launch confirmation prompt")
    p.add_argument("--dry-run", action="store_true", help="Print launch confirmation card and exit without running")
    p.add_argument("--json-only", action="store_true", help="Emit raw final state JSON to stdout")
    p.add_argument("--no-webui", action="store_true", help="Do not auto-start background local WebUI server")
    p.add_argument("--webui-port", type=int, default=DEFAULT_WEBUI_PORT, help="Local WebUI HTTP port (default: 18880)")
    p.add_argument("--runs-root", "--logs-root", dest="runs_root", default=DEFAULT_RUNS_ROOT, help="Workspace directory storing per-run folders (default: runs/)")

    p.add_argument("--codex-mode", default=os.environ.get("CODEX_MODE", "auto"), choices=["auto", "cli", "http", "offline"])
    p.add_argument("--codex-model", default=os.environ.get("CODEX_MODEL", "gpt-5.4"))
    p.add_argument("--codex-base-url", default=os.environ.get("CODEX_BASE_URL") or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    p.add_argument("--codex-proxy", default=os.environ.get("CODEX_PROXY", ""))
    p.add_argument("--relax-url", default=os.environ.get("RELAX_AUTOTUNE_SERVER", DEFAULT_RELAX_URL))


def _normalize_slash_goal_tokens(argv: list[str]) -> list[str]:
    """Rewrite `/goal <spec>` or `/goal:<spec>` tokens cleanly into `--goal <spec>`."""
    out: list[str] = []
    for tok in argv:
        low = tok.strip().lower()
        if low == "/goal":
            out.append("--goal")
        elif low.startswith("/goal:") or low.startswith("/goal "):
            out.extend(["--goal", strip_goal_prefix(tok)])
        else:
            out.append(tok)
    return out


def main(argv: list[str] | None = None) -> int:
    _ensure_local_no_proxy()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv:
        return print_overview_banner()

    # Keep `/goal ...` inside `inject "/goal ..."` intact while rewriting CLI `/goal` tokens
    if raw_argv[0] not in ("inject",):
        raw_argv = _normalize_slash_goal_tokens(raw_argv)

    # Allow direct flag invocation (`./redrsi --recipe dapo_math500` or `./redrsi /goal "..."`)
    if raw_argv[0].startswith("-") and raw_argv[0] not in ("-h", "--help"):
        raw_argv = ["run"] + raw_argv

    parser = argparse.ArgumentParser(
        prog="redrsi-rl",
        description="relax-rsi Unified CLI & Standalone Local WebUI Orchestrator",
    )
    sub = parser.add_subparsers(dest="subcommand")

    p_run = sub.add_parser("run", help="Launch a new RSI campaign (creates runs/<run_id>/ + auto-starts local WebUI)")
    _add_run_arguments(p_run)

    p_tui = sub.add_parser("tui", help="Launch interactive terminal TUI configurator")
    _add_run_arguments(p_tui)

    for alias in ("check", "replay-check", "doctor"):
        sub.add_parser(alias, help="Run 3-second zero-GPU environment & 1-step smoke replay self-check")

    for alias in ("presets", "recipes"):
        sub.add_parser(alias, help="List all built-in post-training & RL scenario presets and recipes/*.sh")

    for alias in ("ui", "webui"):
        p_ui = sub.add_parser(alias, help="Start or inspect standalone local WebUI dashboard")
        p_ui.add_argument("--host", default="127.0.0.1")
        p_ui.add_argument("--port", type=int, default=DEFAULT_WEBUI_PORT)
        p_ui.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)
        p_ui.add_argument("--foreground", action="store_true", help="Serve WebUI in foreground instead of background")

    for alias in ("list", "ls"):
        p_ls = sub.add_parser(alias, help="List all experiment folders under runs/ and logs/")
        p_ls.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)
        p_ls.add_argument("--webui-port", type=int, default=DEFAULT_WEBUI_PORT)

    p_st = sub.add_parser("status", help="Print terminal KPI & Unicode staircase snapshot for a run")
    p_st.add_argument("run_id", nargs="?", default="", help="Run ID (defaults to active or latest run)")
    p_st.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)
    p_st.add_argument("--webui-port", type=int, default=DEFAULT_WEBUI_PORT)

    p_pa = sub.add_parser("pause", help="Context-preserving pause of a running campaign")
    p_pa.add_argument("run_id", nargs="?", default="", help="Run ID (defaults to active or latest run)")
    p_pa.add_argument("--run-id", dest="run_id_flag", default="")
    p_pa.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)

    p_in = sub.add_parser("inject", help="Inject live human steering instruction (or `/goal ...`) into an active or paused run")
    p_in.add_argument("instruction", help="Human optimization guidance (or `/goal <spec>`) to inject")
    p_in.add_argument("--run-id", default="", help="Target Run ID (defaults to active or latest run)")
    p_in.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)

    p_ig = sub.add_parser("inject-gate", help="Inject & execute an unconditional human .sh/.py gate or Agent /goal gate")
    p_ig.add_argument("gate_target", nargs="?", default="", help="Path to human .sh or .py gate script")
    p_ig.add_argument("--goal", default="", help="Synthesize & inject a Class-1 /goal gate via PlanAgent")
    p_ig.add_argument("--mode", choices=["append", "replace"], default="append", help="Append to gate chain or replace primary gate")
    p_ig.add_argument("--no-exec", action="store_true", help="Stage & enqueue without immediate dry-run execution")
    p_ig.add_argument("--run-id", default="", help="Target Run ID (defaults to active or latest run)")
    p_ig.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)

    p_gt = sub.add_parser("gate", help="Manage gates (`init <file.sh|py>`, `list`, or `inject <file.sh|py|--goal>`)")
    p_gt.add_argument("gate_action", nargs="?", default="list", help="Sub-action: init | list | inject (or direct script path)")
    p_gt.add_argument("gate_target", nargs="?", default="", help="Gate script path (.sh or .py) or run_id")
    p_gt.add_argument("--goal", default="", help="Synthesize & inject a Class-1 /goal gate via PlanAgent")
    p_gt.add_argument("--mode", choices=["append", "replace"], default="append", help="Append to gate chain or replace primary gate")
    p_gt.add_argument("--no-exec", action="store_true", help="Skip immediate live gate verification")
    p_gt.add_argument("--force", action="store_true", help="Overwrite existing template file on `gate init`")
    p_gt.add_argument("--run-id", default="", help="Target Run ID (defaults to active or latest run)")
    p_gt.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)

    p_re = sub.add_parser("resume", help="Context-preserving resume from checkpoint")
    p_re.add_argument("run_id", nargs="?", default="", help="Run ID to resume (defaults to latest run)")
    p_re.add_argument("--run-id", dest="run_id_flag", default="")
    p_re.add_argument("--extra-steps", type=int, default=0, help="Extend max_steps by N rounds")
    p_re.add_argument("--inject", default="", help="Optional steering instruction to inject upon resume")
    p_re.add_argument("--daemon", "-d", action="store_true", help="Resume in detached background daemon mode")
    p_re.add_argument("--no-webui", action="store_true")
    p_re.add_argument("--webui-port", type=int, default=DEFAULT_WEBUI_PORT)
    p_re.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)

    p_sp = sub.add_parser("stop", help="Gracefully stop a background run and package deliverables")
    p_sp.add_argument("run_id", nargs="?", default="", help="Run ID to stop (defaults to active or latest run)")
    p_sp.add_argument("--run-id", dest="run_id_flag", default="")
    p_sp.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)

    args = parser.parse_args(raw_argv)
    cmd = args.subcommand

    if cmd == "tui":
        args.tui = True
        return cmd_run(args)
    if cmd == "run":
        return cmd_run(args)
    if cmd in ("check", "replay-check", "doctor"):
        return cmd_check(args)
    if cmd in ("presets", "recipes"):
        return cmd_presets(args)
    if cmd in ("ui", "webui"):
        return cmd_ui(args)
    if cmd in ("list", "ls"):
        return cmd_list(args)
    if cmd == "status":
        return cmd_status(args)
    if cmd == "pause":
        args.run_id = args.run_id_flag or args.run_id
        return cmd_pause(args)
    if cmd == "inject":
        return cmd_inject(args)
    if cmd == "inject-gate":
        args.gate_action = "inject"
        return cmd_gate(args)
    if cmd == "gate":
        return cmd_gate(args)
    if cmd == "resume":
        args.run_id = args.run_id_flag or args.run_id
        return cmd_resume(args)
    if cmd == "stop":
        args.run_id = args.run_id_flag or args.run_id
        return cmd_stop(args)

    return print_overview_banner()


if __name__ == "__main__":
    raise SystemExit(main())
