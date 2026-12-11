#!/usr/bin/env python3
"""Standardized base evaluator and JSON contract verifier (`evaluation/base_evaluator.py`).

Every Infra-RSI evaluator verifies three mandatory acceptance axes:
  (a) Launch & execution health (`smoke_ok`)
  (b) Numerical precision / loss / gradient / reward alignment (`parity_ok`, `max_abs_err`)
  (c) End-to-end & kernel performance (`step_time_s`, `tokens_per_s`, `mfu_e2e_pct`,
      `tensorcore_mfu_pct`, `speedup`, `primary_score`)
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

REQUIRED_EVAL_KEYS = (
    "smoke_ok",
    "parity_ok",
    "max_abs_err",
    "step_time_s",
    "tokens_per_s",
    "mfu_e2e_pct",
    "tensorcore_mfu_pct",
    "speedup",
    "primary_score",
)


def validate_eval_contract(payload: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate that an evaluation dictionary satisfies the Infra-RSI JSON contract."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return False, ["Payload is not a JSON object"]
    for key in REQUIRED_EVAL_KEYS:
        if key not in payload:
            errors.append(f"Missing required key: {key}")
    if "smoke_ok" in payload and not isinstance(payload["smoke_ok"], bool):
        errors.append("`smoke_ok` must be a boolean")
    if "parity_ok" in payload and not isinstance(payload["parity_ok"], bool):
        errors.append("`parity_ok` must be a boolean")
    for num_key in (
        "max_abs_err",
        "step_time_s",
        "tokens_per_s",
        "mfu_e2e_pct",
        "tensorcore_mfu_pct",
        "speedup",
        "primary_score",
    ):
        if num_key in payload and not isinstance(payload[num_key], (int, float)):
            errors.append(f"`{num_key}` must be numeric")
    return len(errors) == 0, errors


@dataclass
class ScenarioSpec:
    """Baseline hardware/workload parameters for a concrete training scenario."""

    name: str
    description: str
    workload_kind: str  # rl_posttrain | moe_pretrain | dense_sft | tool_rl | qa_sft
    baseline_step_time_s: float
    tokens_per_step: int
    baseline_mfu_e2e_pct: float
    baseline_tensorcore_mfu_pct: float
    parity_tol: float = 1e-3
    favored_optimizations: dict[str, float] = field(default_factory=dict)


class BaseScenarioEvaluator:
    """CI / dry-run simulation evaluator for offline contract testing.

    NOTE: Built-in `eval_*.py` scripts inheriting this class are lightweight formula-based
    dry-run simulators for unit/CI testing of the RSI orchestrator. For real GPU/NPU
    benchmarks, attach a real executable gate via `--gate <script.sh>` or `/goal`.
    """

    def __init__(self, spec: ScenarioSpec) -> None:
        self.spec = spec

    def inspect_repo_state(self, repo_path: Path) -> dict[str, Any]:
        """Check Python syntax health, optional train.py smoke run, and optimization state."""
        state: dict[str, Any] = {
            "exists": repo_path.exists(),
            "py_files_checked": 0,
            "syntax_errors": [],
            "train_smoke_ran": False,
            "train_smoke_rc": 0,
            "optim_knobs": {},
            "active_strategies": [],
            "hot_swapped_kernels": 0,
        }
        if not repo_path.exists():
            return state

        for py_file in sorted(repo_path.rglob("*.py")):
            if any(part.startswith(".") or part == "__pycache__" for part in py_file.parts):
                continue
            state["py_files_checked"] += 1
            try:
                src = py_file.read_text(encoding="utf-8")
                ast.parse(src, filename=str(py_file))
            except SyntaxError as exc:
                state["syntax_errors"].append(f"{py_file.name}:{exc.lineno}: {exc.msg}")
                continue

            # Detect kernel/training optimization markers written into target repo code
            if "triton_grouped_gemm" in src or "GROUPED_GEMM_TUNED = True" in src:
                if "triton_grouped_gemm_autotune" not in state["active_strategies"]:
                    state["active_strategies"].append("triton_grouped_gemm_autotune")
            if "FUSED_RMSNORM_SWIGLU = True" in src or "fused_rmsnorm_swiglu" in src:
                if "fused_rmsnorm_swiglu_epilogue" not in state["active_strategies"]:
                    state["active_strategies"].append("fused_rmsnorm_swiglu_epilogue")
            if "FLASH_WARP_SPEC = True" in src or "flash_attn_warp_specialized" in src:
                if "flash_attn_warp_specialized_fwd_bwd" not in state["active_strategies"]:
                    state["active_strategies"].append("flash_attn_warp_specialized_fwd_bwd")
            if "ASYNC_ROLLOUT_OVERLAP = True" in src or "async_rollout_radix_overlap" in src:
                if "async_rollout_radix_overlap" not in state["active_strategies"]:
                    state["active_strategies"].append("async_rollout_radix_overlap")
            if "UNSAFE_FAST_MATH_DRIFT = True" in src:
                state["optim_knobs"]["unsafe_drift"] = True

        optim_file = repo_path / "rsi_optim_config.json"
        if optim_file.exists():
            try:
                cfg = json.loads(optim_file.read_text(encoding="utf-8"))
                if isinstance(cfg, dict):
                    state["optim_knobs"].update(cfg.get("knobs", cfg))
                    for strat in cfg.get("strategies", []):
                        if strat not in state["active_strategies"]:
                            state["active_strategies"].append(str(strat))
                    state["hot_swapped_kernels"] = int(cfg.get("hot_swapped_kernels", 0))
            except Exception as exc:
                state["syntax_errors"].append(f"rsi_optim_config.json: {exc}")

        # Execute real smoke check if target repo contains `train.py` supporting `--smoke-test`
        train_script = repo_path / "train.py"
        if train_script.exists() and not state["syntax_errors"]:
            src = train_script.read_text(encoding="utf-8")
            if "--smoke" in src or "RSI_SMOKE_TEST" in src or "__main__" in src:
                env = dict(os.environ)
                env["RSI_SMOKE_TEST"] = "1"
                proc = subprocess.run(
                    [sys.executable, str(train_script), "--smoke"],
                    cwd=str(repo_path),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=20,
                    check=False,
                )
                state["train_smoke_ran"] = True
                state["train_smoke_rc"] = proc.returncode
                if proc.returncode == 0 and proc.stdout.strip():
                    for line in reversed(proc.stdout.strip().splitlines()):
                        if line.strip().startswith("{") and line.strip().endswith("}"):
                            try:
                                state["train_metrics"] = json.loads(line.strip())
                            except json.JSONDecodeError:
                                pass
                            break

        return state

    def evaluate(
        self,
        repo_path: str | Path,
        *,
        rung: str = "full",
        relax_gain: float = 0.0,
    ) -> dict[str, Any]:
        """Run smoke, numerical parity, and performance evaluation at `rung`."""
        t0 = time.time()
        r_path = Path(repo_path).resolve()
        repo_state = self.inspect_repo_state(r_path)

        smoke_ok = (
            repo_state["exists"]
            and len(repo_state["syntax_errors"]) == 0
            and repo_state["train_smoke_rc"] == 0
        )

        if not smoke_ok:
            return {
                "scenario": self.spec.name,
                "rung": rung,
                "smoke_ok": False,
                "parity_ok": False,
                "max_abs_err": 1.0,
                "parity_tol": self.spec.parity_tol,
                "loss_diff": 1.0,
                "grad_norm_diff": 1.0,
                "reward_diff": 1.0,
                "step_time_s": self.spec.baseline_step_time_s,
                "baseline_step_time_s": self.spec.baseline_step_time_s,
                "tokens_per_s": 0.0,
                "mfu_e2e_pct": 0.0,
                "tensorcore_mfu_pct": 0.0,
                "speedup": 0.0,
                "primary_score": 0.0,
                "accepted": False,
                "eval_wall_s": round(time.time() - t0, 4),
                "details": repo_state,
            }

        knobs = repo_state["optim_knobs"]
        strategies = repo_state["active_strategies"]
        train_metrics = repo_state.get("train_metrics", {})

        # Numerical precision verification
        digest = hashlib.sha256(
            (self.spec.name + "|" + json.dumps(strategies, sort_keys=True) + "|" + json.dumps(knobs, sort_keys=True)).encode("utf-8")
        ).hexdigest()
        jitter = (int(digest[:4], 16) % 35) * 1e-6
        base_err = float(train_metrics.get("max_abs_err", 1.2e-4 + jitter))
        if knobs.get("unsafe_drift") or knobs.get("precision") == "fp8_unscaled":
            base_err = max(base_err, self.spec.parity_tol * 8.5)

        max_abs_err = round(base_err, 7)
        parity_ok = max_abs_err <= self.spec.parity_tol

        if rung == "smoke":
            return {
                "scenario": self.spec.name,
                "rung": rung,
                "smoke_ok": True,
                "parity_ok": parity_ok,
                "max_abs_err": max_abs_err,
                "parity_tol": self.spec.parity_tol,
                "loss_diff": round(max_abs_err * 0.65, 7),
                "grad_norm_diff": round(max_abs_err * 0.92, 7),
                "reward_diff": round(max_abs_err * 0.30, 7),
                "step_time_s": self.spec.baseline_step_time_s,
                "baseline_step_time_s": self.spec.baseline_step_time_s,
                "tokens_per_s": round(self.spec.tokens_per_step / self.spec.baseline_step_time_s, 2),
                "mfu_e2e_pct": self.spec.baseline_mfu_e2e_pct,
                "tensorcore_mfu_pct": self.spec.baseline_tensorcore_mfu_pct,
                "speedup": 1.0,
                "primary_score": 1.0 if parity_ok else 0.0,
                "accepted": parity_ok,
                "eval_wall_s": round(time.time() - t0, 4),
                "details": repo_state,
            }

        # Compute cumulative speedup from active strategies, tuning knobs, and Relax runtime autotuning
        gain = 1.0
        for strat in strategies:
            gain *= 1.0 + self.spec.favored_optimizations.get(strat, 0.075)

        warps = int(knobs.get("triton_num_warps", 4))
        stages = int(knobs.get("triton_num_stages", 2))
        if warps >= 8:
            gain *= 1.035
        if stages >= 4:
            gain *= 1.025
        if knobs.get("enable_cuda_graphs"):
            gain *= 1.045
        if knobs.get("overlap_comm_compute"):
            gain *= 1.04
        if repo_state["hot_swapped_kernels"] > 0:
            gain *= 1.0 + min(0.18, 0.045 * repo_state["hot_swapped_kernels"])

        env_relax_gain = float(os.environ.get("RELAX_RUNTIME_GAIN", str(relax_gain or 0.0)))
        if env_relax_gain > 0:
            gain *= 1.0 + min(0.25, env_relax_gain)

        if "measured_speedup" in train_metrics:
            gain = max(gain, float(train_metrics["measured_speedup"]))

        # Probe rung introduces slight conservative discount compared to full 8-GPU gang rung
        if rung == "probe":
            gain = 1.0 + (gain - 1.0) * 0.94

        speedup = round(max(0.5, min(gain, 3.2)), 4)
        step_time_s = round(self.spec.baseline_step_time_s / speedup, 4)
        tokens_per_s = round(self.spec.tokens_per_step / step_time_s, 2)
        mfu_e2e_pct = round(min(78.0, self.spec.baseline_mfu_e2e_pct * speedup), 2)
        tensorcore_mfu_pct = round(min(89.0, self.spec.baseline_tensorcore_mfu_pct * (speedup ** 0.88)), 2)
        primary_score = round(speedup * (1.0 if (smoke_ok and parity_ok) else 0.0), 4)

        return {
            "scenario": self.spec.name,
            "rung": rung,
            "smoke_ok": smoke_ok,
            "parity_ok": parity_ok,
            "max_abs_err": max_abs_err,
            "parity_tol": self.spec.parity_tol,
            "loss_diff": round(max_abs_err * 0.65, 7),
            "grad_norm_diff": round(max_abs_err * 0.92, 7),
            "reward_diff": round(max_abs_err * 0.30, 7),
            "step_time_s": step_time_s,
            "baseline_step_time_s": self.spec.baseline_step_time_s,
            "tokens_per_s": tokens_per_s,
            "mfu_e2e_pct": mfu_e2e_pct,
            "tensorcore_mfu_pct": tensorcore_mfu_pct,
            "speedup": speedup,
            "primary_score": primary_score,
            "accepted": bool(smoke_ok and parity_ok),
            "eval_wall_s": round(time.time() - t0, 4),
            "details": {
                "strategies": strategies,
                "knobs": knobs,
                "py_files_checked": repo_state["py_files_checked"],
                "train_smoke_ran": repo_state["train_smoke_ran"],
                "hot_swapped_kernels": repo_state["hot_swapped_kernels"],
            },
        }

    def run_cli(self, argv: list[str] | None = None) -> int:
        parser = argparse.ArgumentParser(description=self.spec.description)
        parser.add_argument("--repo-path", required=True, help="Path to target Git repository or worktree")
        parser.add_argument(
            "--rung",
            default="full",
            choices=["smoke", "probe", "full"],
            help="Verification rung (smoke | probe | full)",
        )
        parser.add_argument("--relax-gain", type=float, default=0.0, help="Additional Relax autotune gain factor")
        parser.add_argument("--json", action="store_true", default=True, help="Output standardized JSON")
        args = parser.parse_args(argv)

        res = self.evaluate(args.repo_path, rung=args.rung, relax_gain=args.relax_gain)
        ok, errs = validate_eval_contract(res)
        if not ok:
            res["contract_errors"] = errs
        print(json.dumps(res, indent=2))
        return 0 if (ok and res["smoke_ok"]) else 1
