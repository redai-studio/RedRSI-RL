"""Unit tests for PlanAgent GATE_CONTRACT_SPEC and automated validate_gate_contract checks."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from evaluation.plan_agent import GATE_CONTRACT_SPEC, PlanAgent, render_framework_eval_suite


class TestPlanAgentGateContract(unittest.TestCase):
    def _write_minimal_suite(self, gate_dir: Path, eval_code: str, helper_code: str = "") -> None:
        for fname in ("01_smoke_check.py", "02_precision_align.py", "03_perf_benchmark.py"):
            (gate_dir / fname).write_text("import json\nprint(json.dumps({'ok': True}))\n", encoding="utf-8")
        (gate_dir / "eval_suite.py").write_text(eval_code, encoding="utf-8")
        if helper_code:
            (gate_dir / "gate_subgate.py").write_text(helper_code, encoding="utf-8")

    def test_catches_opt_in_produce_flag_hiding_execution(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gd = Path(td)
            eval_code = (
                "import argparse\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--repo-path', required=True)\n"
                "p.add_argument('--rung', default='probe')\n"
                "p.add_argument('--json', action='store_true')\n"
                "p.add_argument('--produce', action='store_true')\n"
                "args = p.parse_args()\n"
                "if args.produce:\n"
                "    pass\n"
            )
            self._write_minimal_suite(gd, eval_code)
            violations = PlanAgent.validate_gate_contract(gd)
            self.assertTrue(any("--produce" in v for v in violations), f"Expected --produce violation, got: {violations}")

    def test_catches_missing_standard_cli_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gd = Path(td)
            eval_code = (
                "import argparse\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--only-custom')\n"
                "p.parse_args()\n"
            )
            self._write_minimal_suite(gd, eval_code)
            violations = PlanAgent.validate_gate_contract(gd)
            self.assertTrue(any("--repo-path" in v for v in violations), f"Got: {violations}")
            self.assertTrue(any("--rung" in v for v in violations), f"Got: {violations}")
            self.assertTrue(any("--json" in v for v in violations), f"Got: {violations}")

    def test_passes_compliant_self_contained_gate_suite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gd = Path(td)
            eval_code = (
                "import argparse, json\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--repo-path', required=True)\n"
                "p.add_argument('--rung', default='probe')\n"
                "p.add_argument('--phase', default='auto')\n"
                "p.add_argument('--required-subgates', default='smoke,parity,perf')\n"
                "p.add_argument('--relax-gain', type=float, default=0.0)\n"
                "p.add_argument('--json', action='store_true')\n"
                "args = p.parse_args()\n"
                "print(json.dumps({'accepted': True}))\n"
            )
            self._write_minimal_suite(gd, eval_code)
            violations = PlanAgent.validate_gate_contract(gd)
            self.assertEqual(violations, [])
            self.assertIn("SELF-CONTAINED DEFAULT CLI EXECUTION", GATE_CONTRACT_SPEC)

    def test_catches_invocation_invalid_and_dirty_worktree_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gd = Path(td)
            eval_code = (
                "import argparse\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--repo-path', required=True)\n"
                "p.add_argument('--rung', default='probe')\n"
                "p.add_argument('--json', action='store_true')\n"
                "ERR = 'invocation_invalid: Stage 2 requires --phase stage_2 --rung smoke; uncommitted changes rejected'\n"
            )
            self._write_minimal_suite(gd, eval_code)
            violations = PlanAgent.validate_gate_contract(gd)
            self.assertTrue(any("invocation_invalid" in v for v in violations), f"Got: {violations}")
            self.assertTrue(any("uncommitted" in v for v in violations), f"Got: {violations}")

    def test_catches_full_rung_as_final_and_raw_inspect_getfile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gd = Path(td)
            eval_code = (
                "import argparse, inspect\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--repo-path', required=True)\n"
                "p.add_argument('--rung', default='probe')\n"
                "p.add_argument('--json', action='store_true')\n"
                "args = p.parse_args()\n"
                "final = args.rung == 'full' or False\n"
                "src = inspect.getfile(main)\n"
            )
            self._write_minimal_suite(gd, eval_code)
            violations = PlanAgent.validate_gate_contract(gd)
            self.assertTrue(any("conflates `--rung full`" in v for v in violations), f"Got: {violations}")
            self.assertTrue(any("inspect.unwrap" in v for v in violations), f"Got: {violations}")

    def test_catches_fabricated_external_signoff_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gd = Path(td)
            eval_code = (
                "import argparse\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--repo-path', required=True)\n"
                "p.add_argument('--rung', default='probe')\n"
                "p.add_argument('--json', action='store_true')\n"
                "ERR = 'policy_missing: prerequisites/policy.json and review.json required'\n"
            )
            self._write_minimal_suite(gd, eval_code)
            violations = PlanAgent.validate_gate_contract(gd)
            self.assertTrue(any("policy.json" in v for v in violations), f"Got: {violations}")

    def test_framework_eval_suite_harness_executes_cleanly(self) -> None:
        import json
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as td:
            gd = Path(td) / "gate"
            repo = Path(td) / "repo"
            gd.mkdir()
            repo.mkdir()
            (gd / "eval_suite.py").write_text(render_framework_eval_suite("test_scn"), encoding="utf-8")
            (gd / "stage_plan.json").write_text(
                json.dumps({
                    "stages": [
                        {"id": "stage_1", "required_subgates": ["smoke"]},
                        {"id": "stage_2", "required_subgates": ["smoke", "parity"]},
                        {"id": "stage_3", "required_subgates": ["smoke", "parity", "perf"]},
                    ]
                }),
                encoding="utf-8",
            )
            # Smoke script emits trailing framework log AFTER JSON (must be tolerated!)
            (gd / "01_smoke_check.py").write_text(
                "import argparse, json\n"
                "p = argparse.ArgumentParser(); p.add_argument('--repo-path'); p.add_argument('--rung'); p.add_argument('--phase')\n"
                "p.parse_args()\n"
                "print(json.dumps({'smoke_ok': True, 'errors': []}))\n"
                "print('[CANN/Ray shutdown trailing log]')\n",
                encoding="utf-8",
            )
            (gd / "02_precision_align.py").write_text(
                "import argparse, json\n"
                "p = argparse.ArgumentParser(); p.add_argument('--repo-path')\n"
                "p.parse_args()\n"
                "print(json.dumps({'parity_ok': True, 'max_abs_err': 0.0001}))\n",
                encoding="utf-8",
            )
            (gd / "03_perf_benchmark.py").write_text(
                "import argparse, json\n"
                "p = argparse.ArgumentParser(); p.add_argument('--repo-path')\n"
                "p.parse_args()\n"
                "print(json.dumps({'perf_ok': False, 'speedup': 0.0}))\n"
                "raise SystemExit(1)\n",
                encoding="utf-8",
            )
            self.assertEqual(PlanAgent.validate_gate_contract(gd), [])
            # Verify --rung full on stage_2 does NOT falsely run perf or treat it as final delivery!
            proc = subprocess.run(
                [sys.executable, str(gd / "eval_suite.py"), "--repo-path", str(repo), "--rung", "full", "--phase", "stage_2", "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            out = json.loads(proc.stdout.strip())
            self.assertTrue(out["smoke_ok"])
            self.assertTrue(out["parity_ok"])
            self.assertTrue(out["accepted"])
            self.assertFalse(out["details"]["is_final_stage"])
            self.assertTrue(out["details"]["subgates"]["perf"].get("skipped"))


if __name__ == "__main__":
    unittest.main()
