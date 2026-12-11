#!/usr/bin/env python3
"""Evaluator for Clip-Cov entropy-regularized RL (`evaluation/eval_clip_cov.py`)."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.base_evaluator import BaseScenarioEvaluator, ScenarioSpec

SPEC = ScenarioSpec(
    name="clip_cov",
    description="Clip-Cov covariance-clipped policy optimization (fused logprob/entropy + actor step)",
    workload_kind="rl_posttrain",
    baseline_step_time_s=11.90,
    tokens_per_step=131072,
    baseline_mfu_e2e_pct=29.1,
    baseline_tensorcore_mfu_pct=46.8,
    parity_tol=1.2e-3,
    favored_optimizations={
        "fused_rmsnorm_swiglu_epilogue": 0.135,
        "async_rollout_radix_overlap": 0.145,
        "flash_attn_warp_specialized_fwd_bwd": 0.105,
        "triton_grouped_gemm_autotune": 0.065,
        "selective_activation_checkpoint_overlap": 0.085,
    },
)


def main(argv: list[str] | None = None) -> int:
    return BaseScenarioEvaluator(SPEC).run_cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())
