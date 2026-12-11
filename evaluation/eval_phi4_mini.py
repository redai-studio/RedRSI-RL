#!/usr/bin/env python3
"""Evaluator for Phi-4-Mini long-context dense SFT (`evaluation/eval_phi4_mini.py`)."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.base_evaluator import BaseScenarioEvaluator, ScenarioSpec

SPEC = ScenarioSpec(
    name="phi4_mini",
    description="Phi-4-Mini 3.8B long-context SFT (sequence packing + FlashAttention + chunked CE loss)",
    workload_kind="dense_sft",
    baseline_step_time_s=3.85,
    tokens_per_step=196608,
    baseline_mfu_e2e_pct=41.2,
    baseline_tensorcore_mfu_pct=58.0,
    parity_tol=1.0e-3,
    favored_optimizations={
        "flash_attn_warp_specialized_fwd_bwd": 0.165,
        "fused_rmsnorm_swiglu_epilogue": 0.125,
        "selective_activation_checkpoint_overlap": 0.095,
        "triton_grouped_gemm_autotune": 0.055,
        "async_rollout_radix_overlap": 0.035,
    },
)


def main(argv: list[str] | None = None) -> int:
    return BaseScenarioEvaluator(SPEC).run_cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())
