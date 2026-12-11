#!/usr/bin/env python3
"""Real-Time Standalone RedRSI / Infra-RSI WebUI HTTP Server (`webui/server.py`).

Zero external platform or Cowork dependency: reads per-run experiment folders
(`runs/<run_id>/` and `logs/<run_id>/`) directly from disk.

Endpoints:
  - `GET  /`                  -> Single-page dashboard (`webui/static/index.html`)
  - `GET  /api/healthz`       -> Server liveness & scanned workspace roots
  - `GET  /api/runs`          -> Summary list of all discovered run folders
  - `GET  /api/run/<run_id>`  -> Full run telemetry: `state.json`, `steps.jsonl`,
                                 `events.jsonl`, `dag_gantt.json`, `autotune_steps.jsonl`,
                                 `workflow.yaml`, `workflow_history/`, & `deliverables/`
  - `GET  /api/relax/probe`   -> Live `Relax` Runtime Autotune Server status probe
  - `POST /api/control`       -> Live **Pause / Resume / Stop / Inject Human Instruction**
                                 (`{run_id, action: "pause"|"resume"|"stop"|"inject", instruction}`)
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import socketserver
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.controller import inject_gate_into_run, send_control_command
from core.memory_bank import load_memory_snapshot
from core.metrics_schema import load_metrics_schema, resolve_dashboard_metrics
from core.relax_autotune import DEFAULT_RELAX_URL, RelaxAutotuneClient
from core.yaml_lite import load_yaml
from evaluation.gate_runner import is_goal_instruction

STATIC_DIR = Path(__file__).resolve().parent / "static"


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _read_jsonl(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if not s:
            continue
        try:
            out.append(json.loads(s))
        except json.JSONDecodeError:
            continue
    if limit > 0:
        return out[-limit:]
    return out


def _normalize_roots(logs_root: Path, extra_roots: list[Path] | None = None) -> list[Path]:
    roots: list[Path] = []
    seen: set[Path] = set()
    for candidate in [logs_root] + list(extra_roots or []):
        rc = candidate.resolve()
        if rc not in seen:
            seen.add(rc)
            roots.append(rc)
    return roots


def _load_or_synthesize_state(run_dir: Path) -> dict[str, Any] | None:
    state_p = run_dir / "state.json"
    if state_p.is_file():
        try:
            return json.loads(state_p.read_text(encoding="utf-8"))
        except Exception:
            pass
    cfg_p = run_dir / "config.json"
    if not cfg_p.is_file():
        cfg_p = run_dir / "launch_config.json"
    if not cfg_p.is_file():
        return None
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    except Exception:
        return None
    pid = 0
    pid_file = run_dir / "runner.pid"
    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
        except ValueError:
            pid = 0
    pid_alive = _is_pid_alive(pid)
    daemon_log = run_dir / "daemon.log"
    daemon_tail = ""
    if daemon_log.is_file():
        try:
            daemon_tail = "\n".join(daemon_log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
        except Exception:
            daemon_tail = ""
    if pid_alive:
        inferred_status = "running"
    elif "Traceback" in daemon_tail or "Error:" in daemon_tail or "TimeoutExpired" in daemon_tail:
        inferred_status = "failed"
    else:
        inferred_status = "initializing"
    turns = _read_jsonl(run_dir / "session_history.jsonl")
    return {
        "run_id": cfg.get("run_id") or run_dir.name,
        "task_name": cfg.get("task_name") or cfg.get("recipe") or run_dir.name,
        "author": cfg.get("author", ""),
        "recipe": cfg.get("recipe", ""),
        "run_dir": str(run_dir),
        "status": inferred_status,
        "pid": pid,
        "daemon_log_tail": daemon_tail,
        "updated_at": cfg_p.stat().st_mtime,
        "target_repo": cfg.get("target_repo", ""),
        "current_step": 0,
        "max_steps": int(cfg.get("max_steps", 0)),
        "current_phase": "initializing_gates",
        "workflow_version": 1,
        "best_metrics": {"speedup": 1.0, "tokens_per_s": 0.0, "step_time_s": 0.0},
        "relax_status": {"online": False, "mode_label": "Initializing..."},
        "active_gates": [],
        "codex_usage": {
            "call_count": len(turns),
            "total_tokens": sum(int(t.get("usage", {}).get("total_tokens", 0)) for t in turns),
            "prompt_tokens": sum(int(t.get("usage", {}).get("prompt_tokens", 0)) for t in turns),
            "completion_tokens": sum(int(t.get("usage", {}).get("completion_tokens", 0)) for t in turns),
            "history_turns": len(turns),
        },
    }


def _locate_run_dir(roots: list[Path], run_id: str) -> Path | None:
    for root in roots:
        cand = (root / run_id).resolve()
        if cand.is_dir() and (
            (cand / "state.json").is_file()
            or (cand / "config.json").is_file()
            or (cand / "launch_config.json").is_file()
        ):
            return cand
    return None


def list_runs_payload(logs_root: Path, extra_roots: list[Path] | None = None) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    seen_dirs: set[Path] = set()
    for root in _normalize_roots(logs_root, extra_roots):
        if not root.exists() or not root.is_dir():
            continue
        for d in root.iterdir():
            rd = d.resolve()
            if rd in seen_dirs or not rd.is_dir():
                continue
            st = _load_or_synthesize_state(rd)
            if st is None:
                continue
            seen_dirs.add(rd)
            state_p = rd / "state.json"
            best = st.get("best_metrics", {})
            relax = st.get("relax_status", {})
            pid = int(st.get("pid") or 0)
            pid_file = rd / "runner.pid"
            if pid_file.is_file():
                try:
                    pid = int(pid_file.read_text(encoding="utf-8").strip())
                except ValueError:
                    pass
            rel_folder = str(rd)
            try:
                rel_folder = str(rd.relative_to(REPO_ROOT))
            except ValueError:
                pass
            runs.append(
                {
                    "run_id": st.get("run_id", rd.name),
                    "task_name": st.get("task_name") or st.get("recipe") or st.get("run_id", rd.name),
                    "recipe": st.get("recipe", ""),
                    "author": st.get("author", ""),
                    "run_dir": str(rd),
                    "rel_dir": rel_folder,
                    "status": st.get("status", "unknown"),
                    "pid_alive": _is_pid_alive(pid),
                    "current_step": st.get("current_step", 0),
                    "max_steps": st.get("max_steps", 0),
                    "best_speedup": best.get("speedup", 1.0),
                    "tokens_per_s": best.get("tokens_per_s", 0.0),
                    "step_time_s": best.get("step_time_s", 0.0),
                    "workflow_version": st.get("workflow_version", 1),
                    "relax_online": bool(relax.get("online", False)),
                    "relax_mode_label": relax.get("mode_label", "OFFLINE: Process Eval Mode"),
                    "has_deliverables": (rd / "deliverables" / "DELIVERABLE_SUMMARY.md").is_file(),
                    "updated_at": st.get("updated_at", state_p.stat().st_mtime if state_p.exists() else rd.stat().st_mtime),
                }
            )
    runs.sort(key=lambda r: float(r.get("updated_at", 0.0)), reverse=True)
    return runs


def _load_training_curves(run_dir: Path) -> dict[str, Any]:
    """Load per-experiment training curves (Loss, MTP Loss, Reward, Grad Norm, etc.).

    Sources merged automatically:
      1. `<run_dir>/training_curves.jsonl` (captured from `GATE_CURVE` or Relax `=> step k: {...}` logs)
      2. `<run_dir>/curves/*.json` (standalone curve files)
      3. Optional TensorBoard `events.out.tfevents.*` inside `<run_dir>` (when tensorboard is installed)
      4. Optional SwanLab `swanlog/*/logs/metrics.jsonl` inside `<run_dir>`
    """
    experiments: list[dict[str, Any]] = []
    metric_names: list[str] = []

    def _register_metrics(series: dict[str, Any]) -> None:
        for k in series:
            if k not in metric_names:
                metric_names.append(k)

    # 1. Primary source: training_curves.jsonl
    jsonl_p = run_dir / "training_curves.jsonl"
    if jsonl_p.is_file():
        for idx, rec in enumerate(_read_jsonl(jsonl_p)):
            series = rec.get("series")
            if isinstance(series, dict) and series:
                _register_metrics(series)
                experiments.append(
                    {
                        "id": f"exp_{idx}",
                        "step": int(rec.get("step", 0) or 0),
                        "label": str(rec.get("label", f"Exp #{idx + 1}")),
                        "rung": str(rec.get("rung", "full")),
                        "gate_name": str(rec.get("gate_name", "")),
                        "accepted": bool(rec.get("accepted", False)),
                        "speedup": float(rec.get("speedup", 0.0) or 0.0),
                        "max_abs_err": float(rec.get("max_abs_err", 0.0) or 0.0),
                        "step_time_s": float(rec.get("step_time_s", 0.0) or 0.0),
                        "tokens_per_s": float(rec.get("tokens_per_s", 0.0) or 0.0),
                        "source": "gate_curve",
                        "series": series,
                    }
                )

    # 2. Standalone JSON curve files in `<run_dir>/curves/*.json`
    curves_dir = run_dir / "curves"
    if curves_dir.is_dir():
        for cf in sorted(curves_dir.glob("*.json")):
            try:
                obj = json.loads(cf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("series"), dict):
                _register_metrics(obj["series"])
                experiments.append(
                    {
                        "id": cf.stem,
                        "step": int(obj.get("step", 0) or 0),
                        "label": str(obj.get("label", cf.stem)),
                        "rung": str(obj.get("rung", "full")),
                        "gate_name": str(obj.get("gate_name", "")),
                        "accepted": bool(obj.get("accepted", True)),
                        "speedup": float(obj.get("speedup", 1.0) or 0.0),
                        "max_abs_err": float(obj.get("max_abs_err", 0.0) or 0.0),
                        "step_time_s": float(obj.get("step_time_s", 0.0) or 0.0),
                        "tokens_per_s": float(obj.get("tokens_per_s", 0.0) or 0.0),
                        "source": "curve_file",
                        "series": obj["series"],
                    }
                )

    # 3. Optional TensorBoard tfevents ingestion
    tb_files = list(run_dir.glob("**/events.out.tfevents.*"))[:12]
    if tb_files:
        try:
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # type: ignore

            for tbf in sorted(tb_files):
                ea = EventAccumulator(str(tbf))
                ea.Reload()
                tags = ea.Tags().get("scalars", [])
                series: dict[str, list[list[float]]] = {}
                for tag in tags:
                    if any(tok in tag.lower() for tok in ("loss", "reward", "grad", "acc", "kl", "score")):
                        pts = [[float(ev.step), round(float(ev.value), 6)] for ev in ea.Scalars(tag)]
                        if pts:
                            series[tag] = pts
                if series:
                    _register_metrics(series)
                    experiments.append(
                        {
                            "id": f"tb_{tbf.parent.name}",
                            "step": 0,
                            "label": f"TB: {tbf.parent.name}",
                            "rung": "full",
                            "gate_name": "tensorboard",
                            "accepted": True,
                            "speedup": 1.0,
                            "max_abs_err": 0.0,
                            "step_time_s": 0.0,
                            "tokens_per_s": 0.0,
                            "source": "tensorboard",
                            "series": series,
                        }
                    )
        except Exception:
            pass

    # 4. Optional SwanLab local metrics.jsonl ingestion
    for sl_file in sorted(run_dir.glob("swanlog/*/logs/metrics.jsonl"))[:8]:
        series_sl: dict[str, list[list[float]]] = {}
        for row in _read_jsonl(sl_file):
            st = float(row.get("step", row.get("_step", 0)) or 0)
            for k, v in row.items():
                if k in ("step", "_step", "timestamp") or not isinstance(v, (int, float)):
                    continue
                if any(tok in k.lower() for tok in ("loss", "reward", "grad", "acc", "kl", "score")):
                    series_sl.setdefault(k, []).append([st, round(float(v), 6)])
        if series_sl:
            _register_metrics(series_sl)
            experiments.append(
                {
                    "id": f"swan_{sl_file.parent.parent.name}",
                    "step": 0,
                    "label": f"SwanLab: {sl_file.parent.parent.name}",
                    "rung": "full",
                    "gate_name": "swanlab",
                    "accepted": True,
                    "speedup": 1.0,
                    "max_abs_err": 0.0,
                    "step_time_s": 0.0,
                    "tokens_per_s": 0.0,
                    "source": "swanlab",
                    "series": series_sl,
                }
            )

    # Order preferred metrics first (train/loss, train/mtp_loss, train/reward, train/grad_norm, ...)
    priority = ("train/loss", "loss", "train/mtp_loss", "mtp_loss", "train/reward", "rollout/reward_mean", "reward", "train/grad_norm", "train/mtp_acceptance")
    metric_names.sort(key=lambda m: (priority.index(m) if m in priority else 999, m))

    # Pick first accepted full-rung experiment (or first experiment) as alignment baseline
    baseline_exp = next((e for e in experiments if e.get("accepted") and e.get("rung") == "full"), None)
    if baseline_exp is None:
        baseline_exp = next((e for e in experiments if e.get("accepted")), experiments[0] if experiments else None)

    if baseline_exp is not None:
        baseline_exp["is_baseline"] = True
        base_series = baseline_exp.get("series", {})
        for exp in experiments:
            exp.setdefault("is_baseline", False)
            deltas: dict[str, float] = {}
            for m_name, pts in exp.get("series", {}).items():
                base_pts = base_series.get(m_name)
                if not base_pts:
                    continue
                base_by_step = {int(p[0]): float(p[1]) for p in base_pts}
                diffs = [abs(float(p[1]) - base_by_step[int(p[0])]) for p in pts if int(p[0]) in base_by_step]
                if diffs:
                    deltas[m_name] = round(max(diffs), 6)
            exp["max_delta_by_metric"] = deltas

    return {
        "metrics": metric_names,
        "baseline_id": baseline_exp["id"] if baseline_exp else None,
        "experiments": experiments,
    }



def get_run_detail_payload(
    logs_root: Path,
    run_id: str,
    extra_roots: list[Path] | None = None,
) -> dict[str, Any] | None:
    roots = _normalize_roots(logs_root, extra_roots)
    run_dir = _locate_run_dir(roots, run_id)
    if run_dir is None:
        return None

    state = _load_or_synthesize_state(run_dir)
    if state is None:
        return None
    steps = _read_jsonl(run_dir / "steps.jsonl")
    events = _read_jsonl(run_dir / "events.jsonl", limit=150)
    autotune_steps = _read_jsonl(run_dir / "autotune_steps.jsonl", limit=100)

    gantt_p = run_dir / "dag_gantt.json"
    dag_gantt = (
        json.loads(gantt_p.read_text(encoding="utf-8"))
        if gantt_p.exists()
        else {"run_id": run_id, "steps": []}
    )

    active_wf_path = run_dir / "workflow.yaml"
    if not active_wf_path.exists():
        active_wf_path = run_dir / "active_workflow_checkpoint.yaml"
    if not active_wf_path.exists():
        active_wf_path = REPO_ROOT / "workflow" / "workflow.yaml"
    wf_yaml_text = active_wf_path.read_text(encoding="utf-8") if active_wf_path.exists() else ""
    try:
        wf_parsed = load_yaml(wf_yaml_text) if wf_yaml_text else {}
    except Exception:
        wf_parsed = {}

    seed_wf_file = run_dir / "seed_workflow.yaml"
    seed_wf_text = seed_wf_file.read_text(encoding="utf-8") if seed_wf_file.is_file() else ""

    wf_history: list[dict[str, Any]] = []
    hist_dir = run_dir / "workflow_history"
    if hist_dir.exists():
        for diff_file in sorted(hist_dir.glob("workflow_diff_*.json")):
            try:
                diff_obj = json.loads(diff_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            step_num = int(diff_obj.get("step", 0))
            yaml_file = hist_dir / f"workflow_step_{step_num:03d}.yaml"
            yaml_str = yaml_file.read_text(encoding="utf-8") if yaml_file.exists() else ""
            wf_history.append(
                {
                    "step": step_num,
                    "diff": diff_obj,
                    "yaml": yaml_str,
                }
            )

    deliv_dir = run_dir / "deliverables"
    summary_p = deliv_dir / "DELIVERABLE_SUMMARY.md"
    patch_p = deliv_dir / "best_optimization.patch"
    repro_p = deliv_dir / "reproduce_eval.sh"
    deliverables_content = {
        "summary_md": summary_p.read_text(encoding="utf-8", errors="replace") if summary_p.is_file() else "",
        "patch_text": patch_p.read_text(encoding="utf-8", errors="replace") if patch_p.is_file() else "",
        "summary_path": str(summary_p) if summary_p.is_file() else "",
        "patch_path": str(patch_p) if patch_p.is_file() else "",
        "reproduce_path": str(repro_p) if repro_p.is_file() else "",
    }

    gates_detail: list[dict[str, Any]] = []
    for g in state.get("active_gates") or []:
        if not isinstance(g, dict):
            continue
        item = dict(g)
        gp = Path(str(g.get("path", "")))
        if gp.is_file():
            try:
                lines = gp.read_text(encoding="utf-8", errors="replace").splitlines()
                item["code_preview"] = "\n".join(lines[:120])
            except Exception:
                item["code_preview"] = ""
        gates_detail.append(item)

    training_curves = _load_training_curves(run_dir)
    metrics_schema = load_metrics_schema(run_dir, state)
    dashboard_metrics = resolve_dashboard_metrics(metrics_schema, state, steps, training_curves)
    memory_snapshot = load_memory_snapshot(run_dir)

    node_details: dict[str, Any] = {}
    nd_dir = run_dir / "node_details"
    if nd_dir.is_dir():
        for jf in sorted(nd_dir.glob("*.json")):
            try:
                node_details[jf.stem] = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                pass

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "state": state,
        "steps": steps,
        "events": events,
        "dag_gantt": dag_gantt,
        "autotune_steps": autotune_steps,
        "training_curves": training_curves,
        "metrics_schema": metrics_schema,
        "dashboard_metrics": dashboard_metrics,
        "memory": memory_snapshot,
        "node_details": node_details,
        "seed_workflow": {
            "path": state.get("seed_workflow_path", ""),
            "yaml": seed_wf_text,
        },
        "active_workflow": {
            "path": str(active_wf_path),
            "yaml": wf_yaml_text,
            "parsed": wf_parsed,
        },
        "workflow_history": wf_history,
        "active_gates": gates_detail,
        "deliverables_content": deliverables_content,
    }


def _make_webui_handler(logs_root: Path, extra_roots: list[Path] | None = None):
    roots = _normalize_roots(logs_root, extra_roots)

    class WebUIHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html_bytes: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                index_file = STATIC_DIR / "index.html"
                if not index_file.exists():
                    self._send_json(404, {"error": "index.html missing"})
                    return
                self._send_html(index_file.read_bytes())
                return

            if path == "/api/healthz":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "service": "relax-rsi-standalone-webui",
                        "logs_root": str(logs_root),
                        "scanned_roots": [str(r) for r in roots],
                        "timestamp": time.time(),
                    },
                )
                return

            if path == "/api/runs":
                self._send_json(
                    200,
                    {
                        "runs": list_runs_payload(logs_root, extra_roots),
                        "scanned_roots": [str(r) for r in roots],
                    },
                )
                return

            if path.startswith("/api/run/"):
                tail = urllib.parse.unquote(path[len("/api/run/") :]).strip("/")
                if tail.endswith("/curves"):
                    run_id = tail[: -len("/curves")].strip("/")
                    run_dir = _locate_run_dir(roots, run_id)
                    if run_dir is None or not run_dir.exists():
                        self._send_json(404, {"error": f"Run {run_id!r} not found"})
                        return
                    self._send_json(200, _load_training_curves(run_dir))
                    return
                run_id = tail
                detail = get_run_detail_payload(logs_root, run_id, extra_roots)
                if detail is None:
                    self._send_json(404, {"error": f"Run {run_id!r} not found"})
                    return
                self._send_json(200, detail)
                return

            if path == "/api/relax/probe":
                target_url = query.get("url", [DEFAULT_RELAX_URL])[0]
                status = RelaxAutotuneClient(server_url=target_url, timeout_s=1.5).probe()
                self._send_json(200, status.to_dict())
                return

            self._send_json(404, {"error": f"Unknown route: {path}"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/control":
                self._send_json(404, {"error": f"Unknown POST route: {parsed.path}"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            try:
                body = json.loads(raw_body)
            except json.JSONDecodeError:
                self._send_json(400, {"ok": False, "error": "Invalid JSON body"})
                return

            run_id = str(body.get("run_id", "")).strip()
            action = str(body.get("action", "")).strip().lower()
            instruction = str(body.get("instruction", "")).strip()
            spawn_worker = bool(body.get("spawn_worker", True))

            if not run_id or action not in ("pause", "resume", "inject", "inject_gate", "stop"):
                self._send_json(
                    400,
                    {"ok": False, "error": "Expected run_id and action in {pause, resume, stop, inject, inject_gate}"},
                )
                return

            run_dir = _locate_run_dir(roots, run_id)
            if run_dir is None or not run_dir.exists():
                self._send_json(404, {"ok": False, "error": f"Run {run_id!r} not found"})
                return

            if action == "inject_gate" or (action == "inject" and is_goal_instruction(instruction)):
                try:
                    goal_str = instruction if action == "inject" else str(body.get("goal", "")).strip()
                    gate_res = inject_gate_into_run(
                        run_dir,
                        gate_path=str(body.get("gate_path", "")).strip(),
                        gate_code=str(body.get("gate_code", "")),
                        gate_filename=str(body.get("gate_filename", "")).strip(),
                        goal=goal_str,
                        mode="replace" if action == "inject" else str(body.get("gate_mode", "append")),
                        execute_now=bool(body.get("execute_now", True)),
                        source="webui",
                    )
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, "run_id": run_id, **gate_res})
                return

            if action == "inject" and not instruction:
                self._send_json(400, {"ok": False, "error": "Instruction cannot be empty for inject"})
                return

            msg = send_control_command(
                run_dir,
                action,
                instruction=instruction,
                sticky=bool(body.get("sticky", True)),
                source="webui",
            )

            spawned_pid: int | None = None
            if action == "resume" and spawn_worker:
                state_file = run_dir / "state.json"
                cur_status = ""
                if state_file.exists():
                    try:
                        cur_status = json.loads(state_file.read_text(encoding="utf-8")).get("status", "")
                    except Exception:
                        pass
                if cur_status in ("paused", "stopped"):
                    bg_log = run_dir / "resume_worker.log"
                    with bg_log.open("a", encoding="utf-8") as fh:
                        proc = subprocess.Popen(
                            [
                                sys.executable,
                                str(REPO_ROOT / "run_rsi.py"),
                                "--resume",
                                str(run_dir),
                                "--logs-root",
                                str(run_dir.parent),
                            ],
                            cwd=str(REPO_ROOT),
                            stdout=fh,
                            stderr=fh,
                            start_new_session=True,
                        )
                        spawned_pid = proc.pid
                    (run_dir / "runner.pid").write_text(f"{spawned_pid}\n", encoding="utf-8")

            self._send_json(
                200,
                {
                    "ok": True,
                    "run_id": run_id,
                    "control": msg,
                    "spawned_resume_pid": spawned_pid,
                },
            )

    return WebUIHandler


class WebUIServer:
    """Embeddable or standalone local WebUI server."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 18880,
        logs_root: str | Path = "logs",
        extra_roots: list[str | Path] | None = None,
    ) -> None:
        self.host = host
        l_root = Path(logs_root)
        if not l_root.is_absolute():
            l_root = (REPO_ROOT / l_root).resolve()
        l_root.mkdir(parents=True, exist_ok=True)
        self.logs_root = l_root

        resolved_extras: list[Path] = []
        for er in extra_roots or []:
            ep = Path(er)
            if not ep.is_absolute():
                ep = (REPO_ROOT / ep).resolve()
            resolved_extras.append(ep)
        self.extra_roots = resolved_extras

        self._httpd = _ThreadedHTTPServer(
            (self.host, port),
            _make_webui_handler(self.logs_root, self.extra_roots),
        )
        self.port = int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def shutdown(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RedRSI Standalone Local WebUI Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18880)
    ap.add_argument("--logs-root", "--runs-root", dest="logs_root", default="runs")
    ap.add_argument(
        "--extra-root",
        action="append",
        default=[],
        help="Additional run workspace directories to scan (e.g. logs/)",
    )
    args = ap.parse_args(argv)

    extras = list(args.extra_root)
    if not extras and args.logs_root == "runs":
        extras = ["logs"]

    srv = WebUIServer(
        host=args.host,
        port=args.port,
        logs_root=args.logs_root,
        extra_roots=extras,
    )
    print(f"[RedRSI WebUI] Listening on {srv.url} (workspaces={srv.logs_root}, extras={srv.extra_roots})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
