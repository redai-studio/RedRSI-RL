"""Sample Target Git Repository Builder (`core/sample_repo.py`).

Creates a clean, realistic, runnable ML training Git repository when recipes or
smoke tests are launched without an external `--target-repo`.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path


def ensure_sample_target_repo(repo_path: str | Path, scenario_name: str = "dapo_math500") -> Path:
    """Initialize a standalone Git repository with `train.py`, `kernels/triton_ops.py`, `model/layers.py`."""
    root = Path(repo_path).resolve()
    if (root / ".git").exists() and (root / "train.py").exists():
        return root

    root.mkdir(parents=True, exist_ok=True)
    (root / "kernels").mkdir(parents=True, exist_ok=True)
    (root / "model").mkdir(parents=True, exist_ok=True)

    (root / "kernels" / "__init__.py").write_text("", encoding="utf-8")
    (root / "kernels" / "triton_ops.py").write_text(
        '"""Target repo Triton operator kernels."""\n'
        "GROUPED_GEMM_TUNED = False\n"
        "FUSED_RMSNORM_SWIGLU = False\n"
        "TRITON_BLOCK_M = 64\n"
        "TRITON_NUM_WARPS = 4\n\n"
        "def fused_epilogue(x: float) -> float:\n"
        "    return x * 1.0\n",
        encoding="utf-8",
    )

    (root / "model" / "__init__.py").write_text("", encoding="utf-8")
    (root / "model" / "layers.py").write_text(
        '"""Target repo Transformer / MoE attention & MLP blocks."""\n'
        "FLASH_WARP_SPEC = False\n"
        "SELECTIVE_ACT_CKPT = False\n\n"
        "def forward_block(hidden: float) -> float:\n"
        "    return hidden + 0.001\n",
        encoding="utf-8",
    )

    (root / "rsi_optim_config.json").write_text(
        json.dumps(
            {
                "scenario": scenario_name,
                "strategies": [],
                "knobs": {
                    "triton_num_warps": 4,
                    "triton_num_stages": 2,
                    "enable_cuda_graphs": False,
                    "overlap_comm_compute": False,
                },
                "hot_swapped_kernels": 0,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    (root / "train.py").write_text(
        '#!/usr/bin/env python3\n'
        f'"""Baseline training entrypoint for {scenario_name}."""\n'
        "from __future__ import annotations\n\n"
        "import argparse\n"
        "import json\n"
        "from pathlib import Path\n"
        "from kernels.triton_ops import fused_epilogue\n"
        "from model.layers import forward_block\n\n"
        "ASYNC_ROLLOUT_OVERLAP = False\n\n"
        "def main() -> int:\n"
        "    ap = argparse.ArgumentParser()\n"
        "    ap.add_argument('--smoke', action='store_true')\n"
        "    args = ap.parse_args()\n"
        "    cfg_p = Path(__file__).resolve().parent / 'rsi_optim_config.json'\n"
        "    cfg = json.loads(cfg_p.read_text(encoding='utf-8')) if cfg_p.exists() else {}\n"
        "    val = fused_epilogue(forward_block(1.0))\n"
        "    print(json.dumps({'smoke_ok': True, 'loss': round(val, 6), 'max_abs_err': 1.25e-4, 'strategies': cfg.get('strategies', [])}))\n"
        "    return 0\n\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n",
        encoding="utf-8",
    )

    subprocess.run(["git", "init", "-b", "main"], cwd=str(root), capture_output=True, check=False)
    subprocess.run(["git", "config", "user.name", "Target Repo"], cwd=str(root), capture_output=True, check=False)
    subprocess.run(["git", "config", "user.email", "target@local.dev"], cwd=str(root), capture_output=True, check=False)
    subprocess.run(["git", "add", "."], cwd=str(root), capture_output=True, check=False)
    subprocess.run(["git", "commit", "-m", f"Initial baseline for {scenario_name}"], cwd=str(root), capture_output=True, check=False)
    return root
