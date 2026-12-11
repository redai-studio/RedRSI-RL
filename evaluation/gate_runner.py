#!/usr/bin/env python3
"""Universal Two-Class Gate Engine for RedRSI (`evaluation/gate_runner.py`).

Supports RedRSI's two first-class gating paradigms:
  1. **Class 1 — `/goal` Agent-Synthesized Gates (`agent_goal`)**:
     Natural-language `/goal` specification automatically compiled by `PlanAgent` into
     `01_smoke_check.py`, `02_precision_align.py`, `03_perf_benchmark.py`, and `eval_suite.py`
     inside `<run_dir>/gates/generated_<slug>/`.
  2. **Class 2 — Human-Authored `.sh` & `.py` Gate Scripts (`manual_sh` / `manual_py`)**:
     User-written Bash (`.sh`) or Python (`.py`) gate scripts provided at launch (`--gate`)
     or dynamically injected mid-campaign (`./redrsi inject-gate`, `ctl.sh --inject-gate`,
     or WebUI Live Gate Studio), staged into `<run_dir>/gates/` and executed inside each
     isolated candidate Git worktree.

Human-Authored `.sh` / `.py` Gate Protocol (Zero Boilerplate Required):
  - **Working Directory**: Executed with `cwd = <candidate_worktree_path>`.
  - **Positional Arguments**: `$1` = `<candidate_worktree_path>`, `$2` = `<rung: smoke|probe|full>`.
  - **Environment Variables**:
      * `REDRSI_REPO_PATH`    : candidate Git worktree path being verified
      * `REDRSI_TARGET_REPO`  : base target Git repository path
      * `REDRSI_RUNG`         : `smoke` | `probe` | `full`
      * `REDRSI_RUN_DIR`      : dedicated run folder (`runs/<run_id>/`)
      * `REDRSI_RELAX_GAIN`   : runtime autotune gain factor (`0.0` if offline)
      * Plus isolated GPU slice vars (`CUDA_VISIBLE_DEVICES`, `MASTER_PORT`, `TRITON_CACHE_DIR`)
  - **Pass / Fail & Metric Output (supports any of 4 styles)**:
      1. Exit code `!= 0` -> gate FAILS (`accepted=False`).
      2. Full JSON stdout or trailing `{...}` JSON line (full or partial keys).
      3. `GATE_METRIC key=val ...` or `METRIC key=val` lines in stdout
         (e.g. `GATE_METRIC step_time_s=1.82 tokens_per_s=72010 max_abs_err=4e-5`).
      4. Pure exit-code `0` script -> passes smoke & parity checks automatically!
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.base_evaluator import validate_eval_contract

SUPPORTED_GATE_EXTENSIONS = (".sh", ".py")

_KV_TOKEN_RE = re.compile(
    r"\b(smoke_ok|parity_ok|accepted|max_abs_err|parity_tol|step_time_s|tokens_per_s|"
    r"mfu_e2e_pct|tensorcore_mfu_pct|speedup|primary_score)\s*[=:]\s*([^\s,;]+)",
    re.IGNORECASE,
)


def strip_goal_prefix(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.lower().startswith("/goal"):
        cleaned = cleaned[5:].lstrip(" :-\t\n")
    return cleaned


def is_goal_instruction(text: str) -> bool:
    s = (text or "").strip().lower()
    return s.startswith("/goal ") or s.startswith("/goal:") or s.startswith("/goal\n") or s == "/goal"


def validate_gate_script_syntax(script_path: Path) -> tuple[bool, str]:
    """Syntax-check a human-authored `.sh` or `.py` gate script before staging/execution."""
    if not script_path.is_file():
        return False, f"Gate script does not exist: {script_path}"
    ext = script_path.suffix.lower()
    if ext not in SUPPORTED_GATE_EXTENSIONS:
        return False, f"Unsupported gate format {ext!r} ({script_path.name}); expected .sh or .py"

    if ext == ".py":
        try:
            src = script_path.read_text(encoding="utf-8")
            ast.parse(src, filename=str(script_path))
            return True, "Python AST syntax OK"
        except SyntaxError as exc:
            return False, f"Python SyntaxError in {script_path.name}:{exc.lineno}: {exc.msg}"

    # .sh syntax check via `bash -n`
    proc = subprocess.run(
        ["bash", "-n", str(script_path)],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0:
        return False, f"Bash syntax error in {script_path.name}: {proc.stderr.strip()}"
    return True, "Bash syntax OK"


def stage_manual_gate_into_run(
    run_dir: Path,
    *,
    source_path: str | Path | None = None,
    inline_code: str = "",
    filename: str = "",
    source: str = "user",
) -> dict[str, Any]:
    """Validate and snapshot a human-authored `.sh` or `.py` gate into `<run_dir>/gates/`.

    Human-authored gates are unconditional user contracts (`mandatory=True`) — humans do not
    need to prescribe stages, and every human gate must pass regardless of how the Agent
    autonomously partitions internal optimization stages.
    """
    gates_dir = (run_dir / "gates").resolve()
    gates_dir.mkdir(parents=True, exist_ok=True)

    existing_count = len([p for p in gates_dir.iterdir() if p.is_file() and p.suffix in SUPPORTED_GATE_EXTENSIONS])
    idx_prefix = f"{existing_count + 1:02d}"

    if source_path:
        src_p = Path(source_path).expanduser()
        if not src_p.is_absolute():
            # Try CWD first, then REPO_ROOT
            cand_cwd = (Path.cwd() / src_p).resolve()
            src_p = cand_cwd if cand_cwd.is_file() else (REPO_ROOT / src_p).resolve()
        if not src_p.is_file():
            raise FileNotFoundError(f"Manual gate script not found: {source_path}")
        ext = src_p.suffix.lower()
        if ext not in SUPPORTED_GATE_EXTENSIONS:
            raise ValueError(f"Manual gate {src_p.name!r} must be a .sh or .py file")
        ok, msg = validate_gate_script_syntax(src_p)
        if not ok:
            raise ValueError(msg)
        base_name = filename.strip() or src_p.name
        if not base_name.endswith(ext):
            base_name = f"{base_name}{ext}"
        staged_p = gates_dir / f"{idx_prefix}_{base_name}"
        shutil.copy2(src_p, staged_p)
        orig_str = str(src_p)
    else:
        if not inline_code.strip():
            raise ValueError("Either source_path or non-empty inline_code is required to stage a gate")
        fname = filename.strip() or "custom_gate.sh"
        ext = Path(fname).suffix.lower()
        if ext not in SUPPORTED_GATE_EXTENSIONS:
            raise ValueError(f"Gate filename {fname!r} must end with .sh or .py")
        staged_p = gates_dir / f"{idx_prefix}_{Path(fname).name}"
        code_body = inline_code
        if ext == ".sh" and not code_body.lstrip().startswith("#!"):
            code_body = "#!/usr/bin/env bash\nset -euo pipefail\n" + code_body
        elif ext == ".py" and not code_body.lstrip().startswith("#!"):
            code_body = "#!/usr/bin/env python3\n" + code_body
        if not code_body.endswith("\n"):
            code_body += "\n"
        staged_p.write_text(code_body, encoding="utf-8")
        ok, msg = validate_gate_script_syntax(staged_p)
        if not ok:
            staged_p.unlink(missing_ok=True)
            raise ValueError(msg)
        orig_str = f"inline:{Path(fname).name}"

    staged_p.chmod(staged_p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    kind = "manual_sh" if staged_p.suffix.lower() == ".sh" else "manual_py"
    return {
        "gate_id": staged_p.stem,
        "kind": kind,
        "format": staged_p.suffix.lower().lstrip("."),
        "name": staged_p.name,
        "path": str(staged_p),
        "original_path": orig_str,
        "mandatory": True,
        "source": source,
        "injected_at": time.time(),
    }


def generate_gate_template(ext: str) -> str:
    """Return a clean, self-documented starter template for `.sh` or `.py` human gates."""
    if ext.lower().lstrip(".") == "sh":
        return """#!/usr/bin/env bash
# relax-rsi Custom Shell Gate (`*.sh`)
# Executed inside each candidate Git worktree (`$1` / `$RELAX_RSI_REPO_PATH`).
# Human-specified gates act as unconditional red-line contracts: Exit 0 = PASS, non-zero = REJECT.
set -euo pipefail

REPO_PATH="${1:-${RELAX_RSI_REPO_PATH:-$(pwd)}}"
RUNG="${2:-${RELAX_RSI_RUNG:-full}}"
cd "${REPO_PATH}"

# 1. Smoke & Functional Gate
if [[ -f "train.py" ]]; then
  python3 train.py --smoke
fi

# 2. Report optional metrics (`step_time_s`, `tokens_per_s`, `max_abs_err`, or `speedup`)
echo "GATE_METRIC parity_ok=true max_abs_err=0.0001 step_time_s=2.00 tokens_per_s=65536"
"""
    return """#!/usr/bin/env python3
\"\"\"relax-rsi Custom Python Gate (`*.py`).

Executed inside each candidate Git worktree (`sys.argv[1]` / `RELAX_RSI_REPO_PATH`).
Human-specified gates act as unconditional red-line contracts: Exit 0 = PASS, non-zero = REJECT.
\"\"\"
import json
import os
import subprocess
import sys
import time
from pathlib import Path

repo_path = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("RELAX_RSI_REPO_PATH", ".")).resolve()
rung = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("RELAX_RSI_RUNG", "full")

t0 = time.time()
smoke_ok = True
if (repo_path / "train.py").is_file():
    proc = subprocess.run([sys.executable, str(repo_path / "train.py"), "--smoke"], cwd=str(repo_path))
    smoke_ok = proc.returncode == 0

elapsed = max(1e-4, round(time.time() - t0, 4))
print(json.dumps({
    "smoke_ok": smoke_ok,
    "parity_ok": smoke_ok,
    "max_abs_err": 1.0e-4 if smoke_ok else 1.0,
    "step_time_s": elapsed,
    "tokens_per_s": round(65536.0 / elapsed, 2) if smoke_ok else 0.0,
}))
raise SystemExit(0 if smoke_ok else 1)
"""


def _parse_bool(val: Any, default: bool = True) -> bool:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "pass", "ok"):
        return True
    if s in ("0", "false", "no", "fail", "failed", "reject", "rejected"):
        return False
    return default


def _extract_training_curve_from_stdout(stdout_text: str) -> dict[str, list[list[float]]]:
    """Extract per-step training curves (loss, mtp_loss, reward, grad_norm, etc.) from gate stdout.

    Supports:
      1. Explicit `GATE_CURVE {json}` lines (single-step dict or bulk `{"steps": [...], "train/loss": [...]}`)
      2. Relax / Megatron log lines `=> step <k>: {'train/loss': ..., 'train/reward': ..., ...}`
    Returns `{metric_name: [[step, value], ...]}` sorted by step.
    """
    import ast
    import math

    series_map: dict[str, dict[int, float]] = {}

    def _add_point(metric: str, step_idx: int, raw_val: Any) -> None:
        try:
            v = float(raw_val)
        except (TypeError, ValueError):
            return
        if not math.isfinite(v):
            return
        series_map.setdefault(metric, {})[int(step_idx)] = round(v, 6)

    for line in stdout_text.splitlines():
        stripped = line.strip()
        if "GATE_CURVE" in stripped:
            idx = stripped.find("GATE_CURVE")
            payload_str = stripped[idx + len("GATE_CURVE") :].strip()
            if payload_str.startswith("{"):
                try:
                    obj = json.loads(payload_str)
                except Exception:
                    obj = None
                if isinstance(obj, dict):
                    if isinstance(obj.get("steps"), list):
                        steps_list = obj["steps"]
                        for k, vals in obj.items():
                            if k == "steps" or not isinstance(vals, list):
                                continue
                            for s_idx, v in zip(steps_list, vals):
                                _add_point(str(k), int(s_idx), v)
                    elif "step" in obj:
                        s_idx = int(obj["step"])
                        for k, v in obj.items():
                            if k != "step":
                                _add_point(str(k), s_idx, v)
        elif "=> step " in stripped and "{" in stripped:
            m = re.search(r"=> step (\d+): (\{[^\n]+\})", stripped)
            if m:
                s_idx = int(m.group(1))
                try:
                    rec = ast.literal_eval(m.group(2))
                except Exception:
                    rec = None
                if isinstance(rec, dict):
                    for k, v in rec.items():
                        if any(
                            tok in str(k).lower()
                            for tok in ("loss", "reward", "grad_norm", "acceptance", "kl", "entropy", "score")
                        ):
                            _add_point(str(k), s_idx, v)

    return {
        metric: [[float(s), val] for s, val in sorted(pts.items())]
        for metric, pts in series_map.items()
        if pts
    }


def _persist_training_curve(
    run_dir: Path | None,
    *,
    gate_name: str,
    rung: str,
    worktree: Path,
    accepted: bool,
    speedup: float,
    max_abs_err: float,
    step_time_s: float,
    tokens_per_s: float,
    series: dict[str, list[list[float]]],
) -> None:
    if run_dir is None or not series:
        return
    try:
        curves_file = run_dir / "training_curves.jsonl"
        curves_file.parent.mkdir(parents=True, exist_ok=True)
        # Derive a readable label from worktree name (e.g. s016_merged_candidate -> Step 16 (full))
        wt_name = worktree.name
        m = re.match(r"s(\d+)_(.+)", wt_name)
        if m:
            step_num = int(m.group(1))
            branch = m.group(2)
            label = f"Step {step_num} ({'full' if rung == 'full' else branch})"
        else:
            step_num = 0
            label = f"Baseline ({rung})"
        rec = {
            "timestamp": time.time(),
            "step": step_num,
            "label": label,
            "rung": rung,
            "gate_name": gate_name,
            "worktree": wt_name,
            "accepted": bool(accepted),
            "speedup": round(float(speedup), 4),
            "max_abs_err": round(float(max_abs_err), 6),
            "step_time_s": round(float(step_time_s), 4),
            "tokens_per_s": round(float(tokens_per_s), 2),
            "series": series,
        }
        with curves_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _extract_raw_metrics_from_stdout(stdout_text: str) -> tuple[dict[str, Any], bool]:
    """Parse full JSON, trailing JSON line, or `GATE_METRIC key=val` tokens from stdout."""
    stripped = stdout_text.strip()
    if not stripped:
        return {}, False

    # 1. Try whole stdout as JSON
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                return obj, True
        except json.JSONDecodeError:
            pass

    # 2. Try last JSON object line in stdout (including `GATE_METRIC {...}` prefix)
    for line in reversed(stripped.splitlines()):
        ln = line.strip()
        if ln.startswith("GATE_METRIC"):
            after = ln[len("GATE_METRIC"):].strip()
            if after.startswith("{"):
                ln = after
        if ln.startswith("{") and ln.endswith("}"):
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    return obj, True
            except json.JSONDecodeError:
                continue

    # 3. Scan `GATE_METRIC` / `METRIC` / `key=val` lines
    extracted: dict[str, Any] = {}
    for line in stripped.splitlines():
        for m in _KV_TOKEN_RE.finditer(line):
            k = m.group(1).lower()
            raw_v = m.group(2).strip()
            if k in ("smoke_ok", "parity_ok", "accepted"):
                extracted[k] = _parse_bool(raw_v)
            else:
                try:
                    extracted[k] = float(raw_v.rstrip("xX%"))
                except ValueError:
                    pass
    return extracted, len(extracted) > 0


def _python_script_uses_redrsi_cli(script_path: Path) -> bool:
    try:
        head = script_path.read_text(encoding="utf-8", errors="ignore")[:8192]
    except Exception:
        return False
    return ("--repo-path" in head) or ("BaseScenarioEvaluator" in head) or (".run_cli(" in head)


def _python_script_accepts_phase(script_path: Path) -> bool:
    try:
        head = script_path.read_text(encoding="utf-8", errors="ignore")[:8192]
    except Exception:
        return False
    return '"--phase"' in head or "'--phase'" in head


def execute_single_gate(
    gate_spec: dict[str, Any],
    repo_or_worktree: Path,
    *,
    target_repo: Path | None = None,
    run_dir: Path | None = None,
    rung: str = "full",
    phase: str = "perf",
    relax_gain: float = 0.0,
    baseline_metrics: dict[str, Any] | None = None,
    env_overrides: dict[str, str] | None = None,
    timeout_s: int | None = None,
) -> dict[str, Any]:
    """Execute one gate (`.sh`, `.py`, or `agent_goal` suite) and normalize to RedRSI JSON contract."""
    if timeout_s is None:
        timeout_s = int(os.environ.get("RELAX_RSI_GATE_TIMEOUT_S", "1200"))
    raw_path = Path(str(gate_spec.get("path", "")))
    script_path = raw_path if raw_path.is_absolute() else (REPO_ROOT / raw_path).resolve()
    wt_path = repo_or_worktree.resolve()

    if not script_path.is_file():
        return {
            "gate_name": gate_spec.get("name", script_path.name),
            "gate_kind": gate_spec.get("kind", "unknown"),
            "returncode": 127,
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
            "has_perf_metrics": False,
            "stderr": f"Gate script missing: {script_path}",
        }

    env = dict(os.environ)
    env.setdefault("RELAX_SKIP_CLUSTER_CLEANUP", "1")
    if env_overrides:
        env.update(env_overrides)
    env["PYTHONPATH"] = str(REPO_ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["RELAX_RSI_REPO_PATH"] = str(wt_path)
    env["RELAX_RSI_TARGET_REPO"] = str((target_repo or wt_path).resolve())
    env["RELAX_RSI_RUNG"] = rung
    env["RELAX_RSI_PHASE"] = phase
    env["RELAX_RSI_RELAX_GAIN"] = str(relax_gain)
    env["REDRSI_REPO_PATH"] = str(wt_path)
    env["REDRSI_TARGET_REPO"] = str((target_repo or wt_path).resolve())
    env["REDRSI_RUNG"] = rung
    env["REDRSI_PHASE"] = phase
    env["REDRSI_RELAX_GAIN"] = str(relax_gain)
    env["RELAX_RUNTIME_GAIN"] = str(relax_gain)
    if run_dir is not None:
        env["RELAX_RSI_RUN_DIR"] = str(run_dir.resolve())
        env["REDRSI_RUN_DIR"] = str(run_dir.resolve())
        env["RSI_RUN_DIR"] = str(run_dir.resolve())

    ext = script_path.suffix.lower()
    is_redrsi_cli_py = ext == ".py" and _python_script_uses_redrsi_cli(script_path)

    if ext == ".sh":
        cmd = ["bash", str(script_path), str(wt_path), rung, phase]
        exec_cwd = str(wt_path)
    elif is_redrsi_cli_py:
        cmd = [
            sys.executable,
            str(script_path),
            "--repo-path",
            str(wt_path),
            "--rung",
            rung,
            "--relax-gain",
            str(relax_gain),
            "--json",
        ]
        if _python_script_accepts_phase(script_path):
            cmd.extend(["--phase", phase])
        exec_cwd = str(REPO_ROOT)
    else:
        cmd = [sys.executable, str(script_path), str(wt_path), rung, phase]
        exec_cwd = str(wt_path)

    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        cwd=exec_cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout_s, stderr_s = proc.communicate(timeout=timeout_s)
        rc = proc.returncode if proc.returncode is not None else 1
        stdout_s = stdout_s or ""
        stderr_s = stderr_s or ""
    except subprocess.TimeoutExpired:
        # Kill the entire isolated process group so child GPU workers (SGLang/Megatron/Ray)
        # cannot leak VRAM after a gate timeout.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            out_t, err_t = proc.communicate(timeout=5)
        except Exception:
            out_t, err_t = "", ""
        rc = 124
        stdout_s = out_t or ""
        stderr_s = (err_t + "\n" if err_t else "") + f"Gate timed out after {timeout_s}s"
    finally:
        # Best-effort reap of any remaining detached descendants in the gate session
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass
    wall_s = max(1e-4, round(time.time() - t0, 4))

    parsed, _ = _extract_raw_metrics_from_stdout(stdout_s)
    curve_series = _extract_training_curve_from_stdout(stdout_s)
    has_perf = any(k in parsed for k in ("speedup", "step_time_s", "tokens_per_s", "primary_score"))

    # If already a full RedRSI contract JSON, respect it while enforcing non-zero exit rejection
    ok_full, _ = validate_eval_contract(parsed)
    if ok_full:
        out = dict(parsed)
        if rc != 0 and out.get("accepted", True) and not is_redrsi_cli_py:
            out["smoke_ok"] = False
            out["accepted"] = False
            out["primary_score"] = 0.0
        else:
            out.setdefault("accepted", bool(out["smoke_ok"] and out["parity_ok"]))
        out["gate_name"] = gate_spec.get("name", script_path.name)
        out["gate_kind"] = gate_spec.get("kind", "preset_py")
        out["returncode"] = rc
        out["has_perf_metrics"] = True
        out["stdout_tail"] = stdout_s.strip()[-500:]
        if stderr_s.strip():
            out["stderr"] = stderr_s.strip()[-400:]
        if curve_series:
            _persist_training_curve(
                run_dir,
                gate_name=str(out["gate_name"]),
                rung=rung,
                worktree=repo_or_worktree,
                accepted=bool(out.get("accepted")),
                speedup=float(out.get("speedup", 0.0) or 0.0),
                max_abs_err=float(out.get("max_abs_err", 0.0) or 0.0),
                step_time_s=float(out.get("step_time_s", 0.0) or 0.0),
                tokens_per_s=float(out.get("tokens_per_s", 0.0) or 0.0),
                series=curve_series,
            )
        return out

    # Normalize human-authored `.sh` or `.py` output into full 9-key RedRSI contract
    rc_ok = rc == 0
    smoke_ok = bool(rc_ok and _parse_bool(parsed.get("smoke_ok", True), default=rc_ok))
    parity_tol = float(parsed.get("parity_tol", 1.0e-3))
    max_abs_err = float(parsed.get("max_abs_err", 0.0 if smoke_ok else 1.0))
    if "parity_ok" in parsed:
        parity_ok = bool(_parse_bool(parsed["parity_ok"], default=rc_ok))
    else:
        parity_ok = bool(smoke_ok and max_abs_err <= parity_tol)

    base = baseline_metrics or {}
    base_step_s = float(base.get("step_time_s", 0.0) or 0.0)
    base_tps = float(base.get("tokens_per_s", 0.0) or 0.0)

    step_time_s = float(parsed.get("step_time_s", wall_s))
    tokens_per_s = float(parsed.get("tokens_per_s", 0.0))
    mfu_e2e_pct = float(parsed.get("mfu_e2e_pct", 0.0))
    tensorcore_mfu_pct = float(parsed.get("tensorcore_mfu_pct", 0.0))

    if "speedup" in parsed:
        speedup = float(parsed["speedup"])
    elif "step_time_s" in parsed and base_step_s > 0 and step_time_s > 0:
        speedup = round(base_step_s / step_time_s, 4)
    elif "tokens_per_s" in parsed and base_tps > 0 and tokens_per_s > 0:
        speedup = round(tokens_per_s / base_tps, 4)
    else:
        speedup = 1.0 if (smoke_ok and parity_ok) else 0.0

    if relax_gain > 0 and "speedup" not in parsed and (smoke_ok and parity_ok) and has_perf:
        speedup = round(speedup * (1.0 + min(0.25, relax_gain)), 4)

    accepted = bool(smoke_ok and parity_ok and _parse_bool(parsed.get("accepted", True), default=True))
    primary_score = float(parsed.get("primary_score", round(speedup if accepted else 0.0, 4)))
    if not accepted:
        primary_score = 0.0

    normalized = {
        "scenario": gate_spec.get("name", script_path.stem),
        "rung": rung,
        "gate_name": gate_spec.get("name", script_path.name),
        "gate_kind": gate_spec.get("kind", "manual_sh" if ext == ".sh" else "manual_py"),
        "returncode": rc,
        "smoke_ok": smoke_ok,
        "parity_ok": parity_ok,
        "max_abs_err": round(max_abs_err, 7),
        "parity_tol": parity_tol,
        "step_time_s": round(step_time_s, 4),
        "tokens_per_s": round(tokens_per_s, 2),
        "mfu_e2e_pct": round(mfu_e2e_pct, 2),
        "tensorcore_mfu_pct": round(tensorcore_mfu_pct, 2),
        "speedup": round(speedup, 4),
        "primary_score": round(primary_score, 4),
        "accepted": accepted,
        "eval_wall_s": wall_s,
        "has_perf_metrics": has_perf,
        "stdout_tail": stdout_s.strip()[-500:],
        "stderr": stderr_s.strip()[-400:] if stderr_s.strip() else "",
        "details": parsed.get("details", {"gate_script": str(script_path), "returncode": rc}),
    }
    validate_eval_contract(normalized)
    if curve_series:
        _persist_training_curve(
            run_dir,
            gate_name=str(normalized["gate_name"]),
            rung=rung,
            worktree=repo_or_worktree,
            accepted=accepted,
            speedup=speedup,
            max_abs_err=max_abs_err,
            step_time_s=step_time_s,
            tokens_per_s=tokens_per_s,
            series=curve_series,
        )
    return normalized


def execute_gate_chain(
    gates: list[dict[str, Any]],
    repo_or_worktree: Path,
    *,
    target_repo: Path | None = None,
    run_dir: Path | None = None,
    rung: str = "full",
    phase: str = "auto",
    relax_gain: float = 0.0,
    baseline_metrics: dict[str, Any] | None = None,
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute an ordered chain of active gates under Agent-determined stages:

    - **Agent-Generated `/goal` Gates (`agent_goal`)**: Pass the Agent's current dynamic
      stage (`phase`) so only the sub-gates required for the Agent's active stage block,
      selectively deferring downstream sub-gates until later Agent-planned stages.
    - **Human-Specified `.sh`/`.py` Gates (`manual_sh` / `manual_py`)**: Always executed as
      unconditional user invariants — every human-specified gate MUST PASS regardless of
      how the Agent partitioned internal optimization stages.
    """
    if not gates:
        raise ValueError("No active gates configured for evaluation")

    per_gate: list[dict[str, Any]] = []
    for g in gates:
        res = execute_single_gate(
            g,
            repo_or_worktree,
            target_repo=target_repo,
            run_dir=run_dir,
            rung=rung,
            phase=phase,
            relax_gain=relax_gain,
            baseline_metrics=baseline_metrics,
            env_overrides=env_overrides,
        )
        res["executed"] = True
        per_gate.append(res)

    if len(per_gate) == 1:
        single = dict(per_gate[0])
        single["phase"] = phase
        single["gate_results"] = [
            {
                "gate_name": single.get("gate_name"),
                "gate_kind": single.get("gate_kind"),
                "executed": True,
                "accepted": single.get("accepted"),
                "returncode": single.get("returncode"),
                "speedup": single.get("speedup"),
            }
        ]
        return single

    all_smoke = all(bool(r.get("smoke_ok", False)) for r in per_gate)
    # Note: in `smoke` or `parity` phase, an `agent_goal` gate may accept progressive improvements
    # (`accepted=True`) before `parity_ok` reaches True; every executed human gate must still pass!
    all_accepted = all(bool(r.get("accepted", False)) for r in per_gate)
    all_parity = all(bool(r.get("parity_ok", False)) for r in per_gate)
    worst_err = max(float(r.get("max_abs_err", 0.0)) for r in per_gate)

    perf_source = per_gate[0]
    for r in per_gate:
        if r.get("has_perf_metrics"):
            perf_source = r

    merged = dict(perf_source)
    merged["phase"] = phase
    merged["smoke_ok"] = all_smoke
    merged["parity_ok"] = all_parity
    merged["max_abs_err"] = worst_err
    merged["accepted"] = bool(all_smoke and all_accepted)
    if not merged["accepted"]:
        merged["primary_score"] = 0.0
    else:
        merged["primary_score"] = float(
            perf_source.get("primary_score") or round(float(perf_source.get("speedup", 1.0)), 4)
        )
    merged["gate_results"] = [
        {
            "gate_name": r.get("gate_name"),
            "gate_kind": r.get("gate_kind"),
            "executed": True,
            "accepted": r.get("accepted"),
            "returncode": r.get("returncode"),
            "speedup": r.get("speedup"),
            "stdout_tail": r.get("stdout_tail", ""),
            "stderr": r.get("stderr", ""),
        }
        for r in per_gate
    ]
    det = dict(merged.get("details") or {})
    det["active_gate_count"] = len(per_gate)
    det["phase"] = phase
    merged["details"] = det
    validate_eval_contract(merged)
    return merged
