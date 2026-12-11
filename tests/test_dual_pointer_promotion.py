"""Unit tests for subgate monotonicity and dual-pointer (working_commit vs verified_best_commit) promotion."""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from core.controller import RSIController, RSIRunConfig


class TestDualPointerPromotion(unittest.TestCase):
    def test_subgate_monotonicity_clamps_inconsistent_parity_and_accepted(self) -> None:
        raw = {
            "smoke_ok": False,
            "parity_ok": True,
            "perf_ok": True,
            "accepted": True,
            "speedup": 1.2,
        }
        norm = RSIController._normalize_eval_subgates(raw, required_subgates=["smoke", "parity"])
        self.assertFalse(norm["smoke_ok"])
        self.assertFalse(norm["parity_ok"])
        self.assertFalse(norm["perf_ok"])
        self.assertFalse(norm["accepted"])
        self.assertFalse(norm["final_accepted"])
        self.assertFalse(norm["stage_accepted"])
        self.assertEqual(norm["passed_subgates"], [])
        self.assertTrue(norm.get("subgate_invariant_clamped"))

    def test_stage_accepted_separated_from_final_accepted(self) -> None:
        raw = {
            "smoke_ok": True,
            "parity_ok": True,
            "perf_ok": False,
            "accepted": False,
            "speedup": 0.0,
        }
        s1 = RSIController._normalize_eval_subgates(raw, required_subgates=["smoke"])
        self.assertTrue(s1["stage_accepted"])
        self.assertFalse(s1["final_accepted"])
        self.assertEqual(s1["passed_subgates"], ["smoke", "parity"])

        s2 = RSIController._normalize_eval_subgates(raw, required_subgates=["smoke", "parity"])
        self.assertTrue(s2["stage_accepted"])
        self.assertFalse(s2["final_accepted"])

        s3 = RSIController._normalize_eval_subgates(raw, required_subgates=["smoke", "parity", "perf"])
        self.assertFalse(s3["stage_accepted"])
        self.assertFalse(s3["final_accepted"])

    def test_dual_pointer_working_vs_verified_commits_and_no_regression(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@redrsi.local"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "RedRSI Test"], cwd=repo, check=True)
            (repo / "model.py").write_text("STAGE = 0\n", encoding="utf-8")
            subprocess.run(["git", "add", "model.py"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

            # Evaluator driven by STAGE integer in model.py:
            # STAGE=0 -> smoke=False, parity=True (broken baseline check!)
            # STAGE=1 -> smoke=True, parity=False, perf=False, accepted=False
            # STAGE=2 -> smoke=True, parity=True, perf=False, accepted=False
            # STAGE=3 -> smoke=True, parity=True, perf=True, accepted=True, speedup=1.25
            eval_script = root / "eval_staged.py"
            eval_script.write_text(
                "import json, pathlib, sys\n"
                "repo = pathlib.Path(sys.argv[1])\n"
                "txt = (repo / 'model.py').read_text()\n"
                "st = int(txt.strip().split('=')[1])\n"
                "if st == 0:\n"
                "    res = {'smoke_ok': False, 'parity_ok': True, 'perf_ok': False, 'accepted': False, 'speedup': 0.0, 'primary_score': 0.0}\n"
                "elif st == 1:\n"
                "    res = {'smoke_ok': True, 'parity_ok': False, 'perf_ok': False, 'accepted': False, 'speedup': 0.0, 'primary_score': 0.0}\n"
                "elif st == 2:\n"
                "    res = {'smoke_ok': True, 'parity_ok': True, 'perf_ok': False, 'accepted': False, 'speedup': 0.0, 'primary_score': 0.0}\n"
                "else:\n"
                "    res = {'smoke_ok': True, 'parity_ok': True, 'perf_ok': True, 'accepted': True, 'speedup': 1.25, 'primary_score': 1.25}\n"
                "print(json.dumps(res))\n",
                encoding="utf-8",
            )

            cfg = RSIRunConfig(
                run_id="test_dual_ptr",
                target_repo=str(repo),
                eval_script=str(eval_script),
                max_steps=1,
                logs_root=str(root / "logs"),
            )
            ctrl = RSIController(cfg)
            ctrl.stage_plan = {
                "determined_by": "test",
                "stages": [
                    {"id": "stage_1", "title": "Smoke", "required_subgates": ["smoke"]},
                    {"id": "stage_2", "title": "Parity", "required_subgates": ["smoke", "parity"]},
                    {"id": "stage_3", "title": "Perf", "required_subgates": ["smoke", "parity", "perf"]},
                ],
            }
            ctrl.stage_index = 0
            ctrl.current_phase = "stage_1"

            # Baseline: smoke=False, parity=True must be clamped to parity=False
            base_res = ctrl._run_evaluator(repo, rung="full")
            self.assertFalse(base_res["smoke_ok"])
            self.assertFalse(base_res["parity_ok"])
            self.assertEqual(base_res["passed_subgates"], [])
            ctrl.baseline_metrics = dict(base_res)
            ctrl.best_metrics = dict(base_res)
            ctrl.working_metrics = dict(base_res)

            # Create a worktree with STAGE = 1 + a brand new untracked package directory
            wt1 = ctrl.scheduler.mvcc.ensure_branch_worktree(1, "b0")
            (wt1 / "model.py").write_text("STAGE = 1\n", encoding="utf-8")
            (wt1 / "models" / "qwen4_moe").mkdir(parents=True, exist_ok=True)
            (wt1 / "models" / "qwen4_moe" / "__init__.py").write_text("MODEL = 'qwen4_moe'\n", encoding="utf-8")
            m1 = ctrl._run_evaluator(wt1, rung="full")
            self.assertTrue(m1["smoke_ok"])
            self.assertTrue(m1["stage_accepted"])
            self.assertFalse(m1["final_accepted"])

            sha1 = ctrl.scheduler.mvcc.promote_worktree_to_target(wt1, commit_message="wip stage 1")
            self.assertIsNotNone(sha1)
            self.assertTrue((repo / "models" / "qwen4_moe" / "__init__.py").is_file())
            ctrl.working_commit = sha1
            ctrl.working_metrics = dict(m1)
            self.assertEqual(ctrl.verified_best_commit, "")
            self.assertNotEqual(ctrl.working_commit, ctrl.base_commit)

            # Next worktree forks from updated working_commit (STAGE = 1 + qwen4_moe package already present!)
            wt2 = ctrl.scheduler.mvcc.ensure_branch_worktree(2, "b0")
            self.assertEqual((wt2 / "model.py").read_text().strip(), "STAGE = 1")
            self.assertTrue((wt2 / "models" / "qwen4_moe" / "__init__.py").is_file())

            # Advance to STAGE = 3 (passes final_accepted)
            (wt2 / "model.py").write_text("STAGE = 3\n", encoding="utf-8")
            ctrl.stage_index = 2
            ctrl.current_phase = "stage_3"
            m3 = ctrl._run_evaluator(wt2, rung="full")
            self.assertTrue(m3["final_accepted"])
            self.assertTrue(m3["stage_accepted"])
            self.assertEqual(m3["passed_subgates"], ["smoke", "parity", "perf"])

    def test_stage_evolver_evolve_gate_and_stall_coevolution(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@redrsi.local"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "RedRSI Test"], cwd=repo, check=True)
            (repo / "train.py").write_text("x = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "train.py"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

            gate_script = root / "eval_suite.py"
            for fname in ("01_smoke_check.py", "02_precision_align.py", "03_perf_benchmark.py"):
                (root / fname).write_text("print('{}')\n", encoding="utf-8")
            gate_script.write_text(
                "import argparse, json\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--repo-path'); p.add_argument('--rung'); p.add_argument('--json', action='store_true')\n"
                "p.parse_args(); print(json.dumps({}))\n",
                encoding="utf-8",
            )

            cfg = RSIRunConfig(
                run_id="test_coevolution",
                target_repo=str(repo),
                eval_script=str(gate_script),
                max_steps=1,
                logs_root=str(root / "logs"),
            )
            ctrl = RSIController(cfg)
            ctrl.active_gates = [{"kind": "agent_goal", "name": "goal", "path": str(gate_script)}]
            ctrl.stage_plan = {
                "determined_by": "test",
                "stages": [
                    {"id": "stage_1", "title": "Smoke", "required_subgates": ["smoke"]},
                    {"id": "stage_2", "title": "Train", "required_subgates": ["smoke", "parity"]},
                ],
            }
            ctrl.stage_index = 1
            ctrl.current_phase = "stage_2"

            # Commit a working change so working_commit != base_commit
            (repo / "train.py").write_text("x = 2\n", encoding="utf-8")
            subprocess.run(["git", "add", "train.py"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-m", "wip"], cwd=repo, check=True, capture_output=True)
            ctrl.working_commit = ctrl.scheduler.mvcc.get_head_commit()

            # 1) StageEvolver explicitly chooses `evolve_gate`
            calls: list[dict] = []

            def fake_repair(**kwargs):
                calls.append(kwargs)
                return {"repaired": True, "repaired_files": ["eval_suite.py"], "syntax_errors": [], "summary": "upgraded"}

            fake_resp = SimpleNamespace(
                content=json.dumps({
                    "decision": "evolve_gate",
                    "gate_feedback": "Wire train.py into eval_suite.py",
                    "reason": "placeholder gate blocks stage_2",
                })
            )
            telem = SimpleNamespace(to_dict=lambda: {"cpu_to_gpu_bubble_s": 0.0})
            with patch.object(ctrl.codex, "complete", return_value=fake_resp), patch.object(
                ctrl, "_repair_active_goal_gate", side_effect=fake_repair
            ):
                res = ctrl._agent_evolve_stage_plan(
                    step=5,
                    eval_metrics={"smoke_ok": True, "parity_ok": True, "stage_accepted": True, "final_accepted": False, "passed_subgates": ["smoke", "parity"]},
                    telemetry=telem,
                    improved=False,
                )
            self.assertEqual(res["decision"], "evolve_gate")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["source"], "stage_evolver_coevolution")
            self.assertEqual(calls[0]["kind"], "stage_upgrade")

            # 2) Stall-triggered co-evolution when StageEvolver stays with gate-stall reason
            calls.clear()
            ctrl._rounds_in_stage = 3
            with patch.object(ctrl, "_repair_active_goal_gate", side_effect=fake_repair):
                ctrl._maybe_auto_repair_goal_gate(
                    step=6,
                    eval_metrics={"smoke_ok": True, "parity_ok": True, "stage_accepted": True, "final_accepted": False},
                    completed_nodes={},
                    improved=False,
                    stage_evolver_result={"decision": "stay", "reason": "eval_suite.py 无条件拒绝 full rung"},
                )
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["source"], "auto_stage_coevolution")
            self.assertEqual(calls[0]["kind"], "stage_upgrade")


if __name__ == "__main__":
    unittest.main()
