#!/usr/bin/env python3
"""Evaluator for ReTool multi-turn tool-integrated RL (`evaluation/eval_retool.py`)."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.base_evaluator import BaseScenarioEvaluator, ScenarioSpec

SPEC = ScenarioSpec(
    name="retool",
    description="ReTool multi-turn code-interpreter RL (SGLang prefix-tree KV reuse + async tool sandbox)",
    workload_kind="tool_rl",
    baseline_step_time_s=16.20,
    tokens_per_step=131072,
    baseline_mfu_e2e_pct=23.5,
    baseline_tensorcore_mfu_pct=41.0,
    parity_tol=1.5e-3,
    favored_optimizations={
        "async_rollout_radix_overlap": 0.195,
        "flash_attn_warp_specialized_fwd_bwd": 0.110,
        "fused_rmsnorm_swiglu_epilogue": 0.080,
        "selective_activation_checkpoint_overlap": 0.075,
        "triton_grouped_gemm_autotune": 0.060,
    },
)


def main(argv: list[str] | None = None) -> int:
    return BaseScenarioEvaluator(SPEC).run_cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())
