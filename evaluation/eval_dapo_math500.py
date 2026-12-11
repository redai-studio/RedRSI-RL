#!/usr/bin/env python3
"""Evaluator for DAPO Math-500 RL post-training (`evaluation/eval_dapo_math500.py`)."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.base_evaluator import BaseScenarioEvaluator, ScenarioSpec

SPEC = ScenarioSpec(
    name="dapo_math500",
    description="DAPO Math-500 RL post-training (dynamic sampling SGLang rollout + PPO/DAPO actor step)",
    workload_kind="rl_posttrain",
    baseline_step_time_s=14.80,
    tokens_per_step=131072,
    baseline_mfu_e2e_pct=26.4,
    baseline_tensorcore_mfu_pct=44.2,
    parity_tol=1.5e-3,
    favored_optimizations={
        "async_rollout_radix_overlap": 0.165,
        "flash_attn_warp_specialized_fwd_bwd": 0.115,
        "fused_rmsnorm_swiglu_epilogue": 0.085,
        "triton_grouped_gemm_autotune": 0.070,
        "selective_activation_checkpoint_overlap": 0.080,
    },
)


def main(argv: list[str] | None = None) -> int:
    return BaseScenarioEvaluator(SPEC).run_cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())
