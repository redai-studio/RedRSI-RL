"""Launch-Time Dashboard Metrics Schema & Short-Circuit Gate Contract (`core/metrics_schema.py`).

Design Principles:
  1. **Launch-Time Contract**: The Relax metrics to track (`watch`) are decided at
     launch time (`--watch` / `redrsi.yaml`) and persisted to `<run_dir>/metrics_schema.json`.
  2. **Honest "无此数据" Reporting**: Before a stage produces a metric or curve,
     the backend reports `None` (never fake `0.0` or `1.000x`), and the WebUI
     explicitly renders `"无此数据"`.
  3. **Seamless Main Progress**: During implementation (before training runs pass),
     main progress displays milestone completion / `score`; once training runs pass
     and produce throughput, main progress switches to actual `speedup`.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

SCHEMA_FILENAME = "metrics_schema.json"
NO_DATA_LABEL = "无此数据"

KNOWN_METRICS: dict[str, dict[str, Any]] = {
    "train/loss": {"label": "Train Loss", "kind": "curve", "direction": "lower", "fmt": "float4", "unit": "", "parity_tol": 0.005},
    "train/mtp_loss": {"label": "MTP Loss", "kind": "curve", "direction": "lower", "fmt": "float4", "unit": "", "parity_tol": 0.006},
    "train/grad_norm": {"label": "Grad Norm", "kind": "curve", "direction": "neutral", "fmt": "float4", "unit": "", "parity_tol": None},
    "train/kl": {"label": "KL Divergence", "kind": "curve", "direction": "lower", "fmt": "float4", "unit": "", "parity_tol": 0.02},
    "reward/mean": {"label": "Reward Mean", "kind": "curve", "direction": "higher", "fmt": "float4", "unit": "", "parity_tol": 0.02},
    "perf/tokens_per_s": {"label": "吞吐 (tok/s)", "kind": "kpi", "direction": "higher", "fmt": "tok_s", "unit": "tok/s", "positive_only": True, "state_key": "tokens_per_s"},
    "perf/step_time_s": {"label": "单步耗时", "kind": "kpi", "direction": "lower", "fmt": "seconds", "unit": "s", "positive_only": True, "state_key": "step_time_s"},
    "perf/mfu": {"label": "端到端 MFU", "kind": "kpi", "direction": "higher", "fmt": "pct", "unit": "%", "positive_only": True, "state_key": "mfu_e2e_pct"},
    "perf/speedup": {"label": "实际加速比", "kind": "kpi", "direction": "higher", "fmt": "speedup", "unit": "x", "positive_only": True, "state_key": "speedup"},
    "eval/max_abs_err": {"label": "最大误差 |Δ|", "kind": "kpi", "direction": "lower", "fmt": "err", "unit": "", "positive_only": False, "state_key": "max_abs_err"},
}

DEFAULT_WATCH_BY_TASK: dict[str, list[str]] = {
    "rl": ["reward/mean", "train/loss", "train/kl", "perf/tokens_per_s", "perf/step_time_s"],
    "sft": ["train/loss", "train/mtp_loss", "perf/tokens_per_s", "perf/step_time_s", "eval/max_abs_err"],
    "kernel": ["perf/speedup", "perf/mfu", "perf/step_time_s", "eval/max_abs_err"],
    "auto": ["train/loss", "reward/mean", "perf/tokens_per_s", "perf/step_time_s"],
}


def _spec_for_metric(name: str) -> dict[str, Any]:
    key = str(name).strip()
    if key in KNOWN_METRICS:
        out = copy.deepcopy(KNOWN_METRICS[key])
        out["key"] = key
        return out
    is_curve = any(tok in key.lower() for tok in ("loss", "reward", "kl", "grad", "acc", "score", "entropy"))
    return {
        "key": key,
        "label": key,
        "kind": "curve" if is_curve else "kpi",
        "direction": "lower" if ("loss" in key.lower() or "time" in key.lower() or "err" in key.lower()) else "higher",
        "fmt": "float4",
        "unit": "",
        "positive_only": "time" in key.lower() or "tok" in key.lower() or "speedup" in key.lower(),
        "parity_tol": None,
    }


def build_metrics_schema(
    watch: list[str] | None = None,
    task_type: str = "auto",
    mode: str = "optimization",
    gate_text: str = "",
) -> dict[str, Any]:
    """Create the immutable launch-time dashboard metrics schema."""
    tt = (task_type or "auto").strip().lower()
    if tt not in DEFAULT_WATCH_BY_TASK:
        tt = "auto"
    raw_list = [x.strip() for x in (watch or DEFAULT_WATCH_BY_TASK[tt]) if str(x).strip()]
    specs = [_spec_for_metric(m) for m in dict.fromkeys(raw_list)]
    return {
        "version": 2,
        "task_type": tt,
        "mode": mode if mode in ("implementation", "optimization") else "optimization",
        "gate_text": gate_text,
        "no_data_label": NO_DATA_LABEL,
        "watch": raw_list,
        "metrics": specs,
        "curves": [s for s in specs if s.get("kind") == "curve"],
        "kpis": specs,
    }


def save_metrics_schema(run_dir: Path, schema: dict[str, Any]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / SCHEMA_FILENAME
    path.write_text(json.dumps(schema, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def load_metrics_schema(run_dir: Path, state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load `<run_dir>/metrics_schema.json`, or infer cleanly for legacy runs."""
    p = run_dir / SCHEMA_FILENAME
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("metrics"), list):
                raw.setdefault("no_data_label", NO_DATA_LABEL)
                raw.setdefault("curves", [s for s in raw["metrics"] if s.get("kind") == "curve"])
                raw.setdefault("kpis", raw["metrics"])
                return raw
        except Exception:
            pass
    hint = f"{(state or {}).get('task_name', '')} {(state or {}).get('recipe', '')}".lower()
    if any(k in hint for k in ("sft", "qwen4", "mtp")):
        return build_metrics_schema(task_type="sft", mode="optimization")
    if any(k in hint for k in ("phi4", "clip_cov", "mimo")):
        return build_metrics_schema(task_type="rl", mode="implementation")
    if any(k in hint for k in ("dapo", "retool", "grpo", "rl")):
        return build_metrics_schema(task_type="rl", mode="optimization")
    if any(k in hint for k in ("kernel", "triton", "gemm")):
        return build_metrics_schema(task_type="kernel", mode="optimization")
    return build_metrics_schema(task_type="auto", mode="optimization")


def _format_val(val: float, fmt: str, unit: str) -> str:
    if fmt == "speedup":
        return f"×{val:.3f}"
    if fmt == "tok_s":
        return f"{val:,.1f}"
    if fmt == "seconds":
        return f"{val:.2f}s"
    if fmt == "pct":
        return f"{val:.1f}%"
    if fmt == "err":
        return f"{val:.5f}"
    return f"{val:.4f}{unit}"


def resolve_dashboard_metrics(
    schema: dict[str, Any],
    state: dict[str, Any],
    steps: list[dict[str, Any]] | None = None,
    curves_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve current KPI values, main progress (score -> speedup), and curve status.

    Unreported metrics explicitly resolve to `has_data=False, value=None, display="无此数据"`.
    """
    bm = state.get("best_metrics") or {}
    smoke_ok = bm.get("smoke_ok")
    steps_list = steps or []
    has_eval = bool(bm.get("executed")) or len(steps_list) > 0 or (smoke_ok is True)
    no_data = str(schema.get("no_data_label") or NO_DATA_LABEL)

    # Latest curve points from training_curves
    latest_curve: dict[str, float] = {}
    available_curves: set[str] = set()
    if curves_payload and isinstance(curves_payload.get("experiments"), list):
        available_curves = set(curves_payload.get("metrics") or [])
        for exp in reversed(curves_payload["experiments"]):
            for mkey, pts in (exp.get("series") or {}).items():
                if mkey not in latest_curve and isinstance(pts, list) and pts:
                    last = pts[-1]
                    if isinstance(last, (list, tuple)) and len(last) >= 2:
                        try:
                            latest_curve[mkey] = float(last[1])
                        except (TypeError, ValueError):
                            pass

    # Main progress: implementation score (0~100%) until training runs pass -> speedup
    speedup_raw = bm.get("speedup") if (has_eval and smoke_ok is not False) else None
    try:
        speedup_val = float(speedup_raw) if speedup_raw is not None else None
        if speedup_val is not None and speedup_val <= 0.0:
            speedup_val = None
    except (TypeError, ValueError):
        speedup_val = None

    impl_score = bm.get("impl_score")
    if impl_score is None:
        # Derive milestone score from agent stages if in implementation phase
        stages = state.get("agent_stages") or []
        stage_idx = int(state.get("stage_index", 0) or 0)
        if stages and smoke_ok is not True:
            impl_score = round(min(1.0, stage_idx / max(1, len(stages))), 3)

    if speedup_val is not None and smoke_ok is True:
        main_progress = {
            "phase": "optimization",
            "label": "实际加速比",
            "has_data": True,
            "value": speedup_val,
            "display": f"×{speedup_val:.3f}",
            "sub": f"{float(bm['tokens_per_s']):,.1f} tok/s" if bm.get("tokens_per_s") else "已跑通并进入优化",
        }
    elif impl_score is not None:
        pct = float(impl_score) * 100.0 if float(impl_score) <= 1.0 else float(impl_score)
        main_progress = {
            "phase": "implementation",
            "label": "实现进度 / Score",
            "has_data": True,
            "value": pct,
            "display": f"{pct:.0f}%",
            "sub": str(state.get("active_stage") or "实现阶段里程碑"),
        }
    else:
        main_progress = {
            "phase": schema.get("mode", "optimization"),
            "label": "实现进度 / 加速比",
            "has_data": False,
            "value": None,
            "display": no_data,
            "sub": "当前阶段尚未上报",
        }

    # Resolve each watched Relax metric
    kpi_rows: list[dict[str, Any]] = []
    for spec in schema.get("kpis") or []:
        key = spec["key"]
        state_key = spec.get("state_key")
        pos_only = bool(spec.get("positive_only", False))
        raw_val: Any = None

        if key in latest_curve:
            raw_val = latest_curve[key]
        elif state_key and has_eval and smoke_ok is not False:
            raw_val = bm.get(state_key)
        elif has_eval and smoke_ok is not False and key in bm:
            raw_val = bm.get(key)

        num_val: float | None = None
        if raw_val is not None:
            try:
                v = float(raw_val)
                if not (pos_only and v <= 0.0):
                    num_val = v
            except (TypeError, ValueError):
                num_val = None

        has_data = num_val is not None
        kpi_rows.append({
            "key": key,
            "label": spec.get("label", key),
            "kind": spec.get("kind", "kpi"),
            "has_data": has_data,
            "value": num_val,
            "display": _format_val(num_val, spec.get("fmt", "float4"), spec.get("unit", "")) if has_data else no_data,
        })

    curve_rows = [
        {
            "key": c["key"],
            "label": c.get("label", c["key"]),
            "direction": c.get("direction", "neutral"),
            "parity_tol": c.get("parity_tol"),
            "has_data": c["key"] in available_curves,
        }
        for c in (schema.get("curves") or [])
    ]

    # Round-by-round trajectory points (for Implementation Score -> Speedup chart & Relax metrics table)
    round_rows: list[dict[str, Any]] = []
    for s in steps_list:
        em = s.get("eval_metrics") or {}
        s_smoke = em.get("smoke_ok")
        s_sp = None
        if s_smoke is not False and em.get("speedup") is not None:
            try:
                v = float(em["speedup"])
                if v > 0:
                    s_sp = v
            except (TypeError, ValueError):
                pass
        s_impl = em.get("impl_score")
        if s_impl is None:
            s_impl = 1.0 if s_smoke is True else (0.5 if s.get("improved") else 0.0)
        watched_vals: dict[str, Any] = {}
        for spec in schema.get("kpis") or []:
            k = spec["key"]
            sk = spec.get("state_key")
            val = None
            if s_smoke is not False:
                if sk and em.get(sk) is not None:
                    val = em.get(sk)
                elif em.get(k) is not None:
                    val = em.get(k)
            if val is not None:
                try:
                    fv = float(val)
                    if spec.get("positive_only") and fv <= 0:
                        fv = None
                except (TypeError, ValueError):
                    fv = None
            else:
                fv = None
            watched_vals[k] = {
                "has_data": fv is not None,
                "value": fv,
                "display": _format_val(fv, spec.get("fmt", "float4"), spec.get("unit", "")) if fv is not None else no_data,
            }
        round_rows.append({
            "step": int(s.get("step", 0)),
            "phase": "optimization" if (s_smoke is True and s_sp is not None) else "implementation",
            "impl_score": round(float(s_impl) * 100.0 if float(s_impl) <= 1.0 else float(s_impl), 1),
            "speedup": s_sp,
            "accepted": bool(s.get("accepted", False)),
            "improved": bool(s.get("improved", False)),
            "smoke_ok": bool(s_smoke) if s_smoke is not None else None,
            "workflow_version": int(s.get("workflow_version", 1)),
            "committed_sha": str(s.get("committed_sha") or "")[:10],
            "summary": str(s.get("summary") or s.get("strategy_summary") or "")[:140],
            "metrics": watched_vals,
        })

    return {
        "task_type": schema.get("task_type", "auto"),
        "mode": schema.get("mode", "optimization"),
        "no_data_label": no_data,
        "main_progress": main_progress,
        "kpis": kpi_rows,
        "curves": curve_rows,
        "rounds": round_rows,
    }
