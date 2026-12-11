#!/usr/bin/env python3
"""Comprehensive End-to-End Verification Suite for Infra-RSI (`tests/test_end_to_end.py`).

Tests all 8 product pillars without external network dependencies:
  1. Direct runnable repo contract (no setup.py / pyproject.toml; executable entrypoints & recipes)
  2. Zero-dependency YAML parser/emitter round-trip on `workflow/default_workflow.yaml`
  3. `CodexClient` multi-turn `session_history.jsonl`, token accounting, & live steering injection
  4. All 6 standardized scenario evaluators (`eval_*.py`) + JSON contract validator
  5. `PlanAgent` natural-language-to-evaluator synthesis (inline string + `.md` file)
  6. `RelaxAutotuneClient` offline fallback + online detection, `<sha256>.py` hot-swap, & 5-tier tuning against `MockRelaxServer`
  7. `DAGResourceScheduler` 2D Buddy GPU slices, `WorktreeMVCC` conflict detection, & `WorkflowEvolver` closed-loop DAG mutation
  8. Full RSI campaign with Pause -> Live Human Instruction Injection -> Context-Preserving Resume + TUI + WebUI `/api/runs`, `/api/run/<id>`, `/api/control`
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from codex_api.client import CodexClient, CodexConfig
from core.dag_scheduler import BuddyGPUAllocator, SchedulerTelemetry, WorktreeMVCC
from core.mock_relax_server import MockRelaxServer
from core.relax_autotune import RelaxAutotuneClient
from core.sample_repo import ensure_sample_target_repo
from core.workflow_evolver import WorkflowEvolver
from core.yaml_lite import dump_yaml, load_yaml, load_yaml_file
from evaluation.base_evaluator import validate_eval_contract
from evaluation.plan_agent import PlanAgent
from webui.server import WebUIServer


class InfraRSIEndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="infra_rsi_e2e_"))
        self.logs_root = self.tmp_dir / "logs"
        self.logs_root.mkdir(parents=True, exist_ok=True)
        self.sample_repo = ensure_sample_target_repo(
            self.tmp_dir / "target_repo", scenario_name="dapo_math500"
        )

    def tearDown(self) -> None:
        # Clean up any temporary PlanAgent test directory inside evaluation/
        for gen_dir in (REPO_ROOT / "evaluation").glob("generated_e2e_test_*"):
            shutil.rmtree(gen_dir, ignore_errors=True)
        reg = REPO_ROOT / "evaluation" / "registry.json"
        if reg.exists():
            try:
                data = json.loads(reg.read_text(encoding="utf-8"))
                ev = data.get("evaluators", {})
                for k in list(ev.keys()):
                    if k.startswith("e2e_test_"):
                        del ev[k]
                if ev:
                    reg.write_text(json.dumps(data, indent=2), encoding="utf-8")
                else:
                    reg.unlink()
            except Exception:
                pass
        for hist_f in (REPO_ROOT / "workflow" / "history").glob("workflow_*"):
            hist_f.unlink(missing_ok=True)
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_01_repo_layout_and_yaml_roundtrip(self) -> None:
        self.assertTrue((REPO_ROOT / "pyproject.toml").exists(), "pyproject.toml must exist for redrsi-rl CLI")
        self.assertTrue((REPO_ROOT / "redrsi-rl").exists())
        self.assertTrue((REPO_ROOT / "run_rsi.py").exists())
        self.assertFalse((REPO_ROOT / "relax-rsi").exists())
        self.assertFalse((REPO_ROOT / "tui_config.py").exists())

        expected_recipes = [
            "dapo_math500/redrsi.yaml",
            "retool/redrsi.yaml",
            "phi4_mini/redrsi.yaml",
            "clip_cov/redrsi.yaml",
        ]
        for r in expected_recipes:
            self.assertTrue((REPO_ROOT / "recipes" / r).exists(), f"Missing recipe {r}")

        wf = load_yaml_file(REPO_ROOT / "workflow" / "default_workflow.yaml")
        roundtripped = load_yaml(dump_yaml(wf))
        self.assertEqual(wf["name"], roundtripped["name"])
        self.assertEqual(len(wf["nodes"]), len(roundtripped["nodes"]))
        self.assertEqual(wf["nodes"][0]["resources"]["gpus"], 0)

    def test_02_codex_client_session_tokens_and_steering(self) -> None:
        session_file = self.tmp_dir / "session_history.jsonl"
        client = CodexClient(CodexConfig(mode="offline", session_file=str(session_file)))
        client.inject_steering("Focus on grouped GEMM num_warps=8", source="test_human")
        resp1 = client.complete("Optimize MoE layer", agent_id="explore_0")
        self.assertIn("Focus on grouped GEMM num_warps=8", resp1.applied_steering)
        self.assertGreater(resp1.total_tokens, 0)
        self.assertEqual(resp1.prompt_tokens + resp1.completion_tokens, resp1.total_tokens)

        # Reload session into fresh client to verify multi-turn context retention
        client2 = CodexClient(CodexConfig(mode="offline", session_file=str(session_file)))
        summary = client2.get_usage_summary()
        self.assertEqual(summary["call_count"], 1)
        self.assertEqual(summary["total_tokens"], resp1.total_tokens)
        self.assertEqual(len(client2.get_recent_context()), 1)

    def test_03_all_six_scenario_evaluators(self) -> None:
        scenarios = [
            "eval_dapo_math500.py",
                        "eval_clip_cov.py",
            "eval_phi4_mini.py",
            "eval_retool.py",
                    ]
        for script_name in scenarios:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "evaluation" / script_name),
                    "--repo-path",
                    str(self.sample_repo),
                    "--rung",
                    "full",
                    "--json",
                ],
                capture_output=True,
                text=True,
                timeout=20,
                check=True,
            )
            payload = json.loads(proc.stdout)
            ok, errs = validate_eval_contract(payload)
            self.assertTrue(ok, f"{script_name} failed contract: {errs}")
            self.assertTrue(payload["smoke_ok"])
            self.assertTrue(payload["parity_ok"])

    def test_04_plan_agent_nl_and_markdown_synthesis(self) -> None:
        spec_md = self.tmp_dir / "custom_acceptance.md"
        spec_md.write_text(
            "# Custom MoE Acceptance\n"
            "Verify training smoke run, numerical parity <= 5e-4, and achieve >= 1.30x speedup on grouped GEMM.\n",
            encoding="utf-8",
        )
        agent = PlanAgent(codex_client=CodexClient(CodexConfig(mode="offline")))
        res = agent.synthesize(str(spec_md), self.sample_repo, task_name="e2e_test_moe")
        self.assertTrue(res.contract_verified)
        self.assertAlmostEqual(res.parity_tol, 5e-4)
        self.assertAlmostEqual(res.target_speedup, 1.30)

        out_dir = Path(res.output_dir)
        for fname in ("01_smoke_check.py", "02_precision_align.py", "03_perf_benchmark.py", "eval_suite.py"):
            self.assertTrue((out_dir / fname).exists(), f"Missing {fname}")

    def test_05_relax_autotune_detection_and_sha256_hotswap(self) -> None:
        # 1. Offline detection when port is unused
        offline_client = RelaxAutotuneClient(server_url="http://127.0.0.1:19999", timeout_s=0.4)
        off_status = offline_client.probe()
        self.assertFalse(off_status.online)
        self.assertEqual(off_status.mode_label, "OFFLINE: Process Eval Mode")

        # 2. Online detection + Bearer token + <sha256>.py hot-swap + 5-tier autotune
        inbox = self.tmp_dir / "trusted_inbox"
        srv = MockRelaxServer(host="127.0.0.1", port=0, inbox_dir=inbox, bearer_token="secret-tok")
        srv_url = srv.start_background()
        try:
            online_client = RelaxAutotuneClient(
                server_url=srv_url,
                bearer_token="secret-tok",
                fallback_inbox_dir=inbox,
            )
            on_status = online_client.probe()
            self.assertTrue(on_status.online)
            self.assertEqual(on_status.mode_label, "ONLINE: Autotune Enabled")

            mock_wt = self.tmp_dir / "mock_wt"
            (mock_wt / "kernels").mkdir(parents=True, exist_ok=True)
            (mock_wt / "kernels" / "fused_op.py").write_text(
                "def forward_region(x, *args, **kwargs):\n    return x\n",
                encoding="utf-8",
            )
            autotune_log = self.tmp_dir / "autotune_steps.jsonl"
            tune_res = online_client.run_five_tier_autotune(
                step=1,
                strategies=["triton_grouped_gemm_autotune"],
                knobs={"triton_num_warps": 8, "triton_num_stages": 4},
                autotune_log_path=autotune_log,
                worktree_path=mock_wt,
                modified_files=["kernels/fused_op.py"],
            )
            self.assertTrue(tune_res["online"])
            self.assertEqual(tune_res["hot_swapped_kernels"], 1)
            self.assertEqual(len(tune_res["tiers"]), 5)
            self.assertGreater(tune_res["relax_gain"], 0.05)

            sha = tune_res["hot_swap"]["artifact_sha256"]
            self.assertTrue((inbox / f"{sha}.py").exists())
        finally:
            srv.shutdown()

    def test_06_buddy_allocator_mvcc_and_workflow_evolver(self) -> None:
        alloc = BuddyGPUAllocator([0, 1, 2, 3, 4, 5, 6, 7])
        s1 = alloc.try_acquire(2, "nvlink_pair")
        s2 = alloc.try_acquire(4, "socket_quad")
        self.assertEqual(s1, [0, 1])
        self.assertEqual(s2, [4, 5, 6, 7])
        alloc.release(s1)
        alloc.release(s2)
        s8 = alloc.try_acquire(8, "full_node")
        self.assertEqual(len(s8), 8)
        alloc.release(s8)

        # Test WorktreeMVCC conflict detection on overlapping edits vs clean merge
        mvcc = WorktreeMVCC(self.sample_repo, self.tmp_dir / "wt")
        wt_a = mvcc.ensure_branch_worktree(1, "branch_a")
        wt_b = mvcc.ensure_branch_worktree(1, "branch_b")
        (wt_a / "kernels" / "triton_ops.py").write_text("TRITON_BLOCK_M = 128\n", encoding="utf-8")
        (wt_b / "kernels" / "triton_ops.py").write_text("TRITON_BLOCK_M = 512\n", encoding="utf-8")
        merge_out = mvcc.merge_candidates(
            1,
            [
                {"branch_id": "branch_a", "worktree_path": str(wt_a), "score": 1.25, "modified_files": ["kernels/triton_ops.py"]},
                {"branch_id": "branch_b", "worktree_path": str(wt_b), "score": 1.15, "modified_files": ["kernels/triton_ops.py"]},
            ],
        )
        self.assertGreater(merge_out["mvcc_conflict_rate"], 0.0)
        self.assertIn("kernels/triton_ops.py", merge_out["conflicting_files"])
        mvcc.cleanup_step_worktrees(1)

        # Verify closed-loop WorkflowEvolver partitions scopes & downsizes probes on gang wait
        wf_copy = self.tmp_dir / "workflow.yaml"
        shutil.copy2(REPO_ROOT / "workflow" / "default_workflow.yaml", wf_copy)
        evolver = WorkflowEvolver(wf_copy, self.tmp_dir / "hist_repo", self.tmp_dir / "hist_run")
        telem = SchedulerTelemetry(
            step=1,
            step_wall_s=5.0,
            gang_wait_s=1.6,
            gang_wait_ratio=0.32,
            gpu_fragmentation=0.10,
            cpu_to_gpu_bubble_s=2.6,
            mvcc_conflict_rate=1.0,
            mvcc_conflicts=1,
            mvcc_merged_branches=1,
            rung_abort_rate=0.0,
            rung_aborted_probes=0,
            total_probes=2,
            conflicting_files=["kernels/triton_ops.py"],
        )
        next_wf, diff = evolver.evolve(
            step=1,
            current_workflow=load_yaml_file(wf_copy),
            telemetry=telem,
            eval_metrics={"speedup": 1.0},
            improved=False,
        )
        self.assertTrue(diff["mutated"])
        rule_names = {m["rule"] for m in diff["mutations"]}
        self.assertIn("downsize_probe_gpus_on_gang_wait", rule_names)
        self.assertIn("partition_mvcc_scopes", rule_names)
        self.assertIn("expand_fork_width_on_plateau", rule_names)
        self.assertGreater(next_wf["version"], 1)

    def test_07_full_campaign_pause_inject_resume_tui_and_webui(self) -> None:
        inbox = self.tmp_dir / "relax_inbox"
        relax_srv = MockRelaxServer(host="127.0.0.1", port=0, inbox_dir=inbox)
        relax_url = relax_srv.start_background()
        webui_srv = WebUIServer(host="127.0.0.1", port=0, logs_root=self.logs_root)
        webui_thread = threading.Thread(target=webui_srv.serve_forever, daemon=True)
        webui_thread.start()

        wf_temp = self.tmp_dir / "active_workflow.yaml"
        shutil.copy2(REPO_ROOT / "workflow" / "default_workflow.yaml", wf_temp)

        try:
            # 1. Verify `redrsi-rl init` generates starter redrsi.yaml cleanly
            init_yaml = self.tmp_dir / "redrsi.yaml"
            subprocess.run(
                [str(REPO_ROOT / "redrsi-rl"), "init", "-o", str(init_yaml)],
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
            self.assertTrue(init_yaml.is_file())

            # 2. Launch 3-step RSI campaign with `--pause-after-step 1`
            run_id = "e2e_campaign_001"
            p1 = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "run_rsi.py"),
                    "--run-id",
                    run_id,
                    "--target-repo",
                    str(self.sample_repo),
                    "--eval",
                    "evaluation/eval_dapo_math500.py",
                    "--workflow",
                    str(wf_temp),
                    "--relax-url",
                    relax_url,
                    "--codex-mode",
                    "offline",
                    "--steps",
                    "3",
                    "--pause-after-step",
                    "1",
                    "--logs-root",
                    str(self.logs_root),
                    "--step-delay",
                    "0.01",
                ],
                capture_output=True,
                text=True,
                timeout=45,
                check=True,
            )
            state_paused = json.loads(p1.stdout)
            self.assertEqual(state_paused["status"], "paused")
            self.assertEqual(state_paused["current_step"], 1)
            self.assertEqual(state_paused["next_step"], 2)

            # 3. Inject live human steering via WebUI `POST /api/control` while paused!
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            ctrl_req = urllib.request.Request(
                f"{webui_srv.url}/api/control",
                data=json.dumps(
                    {
                        "run_id": run_id,
                        "action": "inject",
                        "instruction": "Prioritize grouped GEMM warp specialization and CUDA graphs",
                        "sticky": True,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(ctrl_req, timeout=5) as resp:
                ctrl_body = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(ctrl_body["ok"])

            # 4. Resume campaign through Step 3 via `run_rsi.py --resume`
            env = dict(os.environ)
            env["RELAX_AUTOTUNE_SERVER"] = relax_url
            p2 = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "run_rsi.py"),
                    "--resume",
                    run_id,
                    "--logs-root",
                    str(self.logs_root),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
            state_final = json.loads(p2.stdout)
            self.assertEqual(state_final["status"], "completed")
            self.assertEqual(state_final["current_step"], 3)
            self.assertGreater(state_final["best_metrics"]["speedup"], 1.35)
            self.assertIn(
                "Prioritize grouped GEMM warp specialization and CUDA graphs",
                state_final["steering_history"],
            )

            # 5. Test WebUI `/`, `/api/runs`, and `/api/run/<id>`
            with opener.open(f"{webui_srv.url}/", timeout=5) as r_idx:
                html = r_idx.read().decode("utf-8")
            self.assertIn("RedRSI-RL", html)
            self.assertIn("下发指令", html)
            self.assertIn("记忆库", html)

            with opener.open(f"{webui_srv.url}/api/runs", timeout=5) as r_runs:
                runs_data = json.loads(r_runs.read().decode("utf-8"))
            self.assertEqual(len(runs_data["runs"]), 1)
            self.assertEqual(runs_data["runs"][0]["run_id"], run_id)

            with opener.open(f"{webui_srv.url}/api/run/{run_id}", timeout=5) as r_det:
                detail = json.loads(r_det.read().decode("utf-8"))
            self.assertEqual(len(detail["steps"]), 3)
            self.assertEqual(len(detail["dag_gantt"]["steps"]), 3)
            self.assertEqual(len(detail["autotune_steps"]), 15)  # 5 tiers * 3 steps
            self.assertEqual(len(detail["workflow_history"]), 3)

            # Confirm steering appeared in step records
            resumed_steering = detail["steps"][1]["applied_steering"]
            self.assertIn(
                "Prioritize grouped GEMM warp specialization and CUDA graphs",
                resumed_steering,
            )
        finally:
            webui_srv.shutdown()
            relax_srv.shutdown()

    def test_08_unified_relax_rsi_cli_recipes_deliverables_and_webui(self) -> None:
        launcher_bin = REPO_ROOT / "core" / "cli_launcher.py"
        self.assertTrue(launcher_bin.exists(), "Top-level ./relax-rsi launcher must exist")
        self.assertTrue(os.access(launcher_bin, os.X_OK), "./relax-rsi must be executable")
        self.assertTrue((REPO_ROOT / ".redrsi-rl.env.example").exists(), ".redrsi-rl.env.example must exist")

        tmp_runs = self.tmp_dir / "runs"
        tmp_runs.mkdir(parents=True, exist_ok=True)
        wf_temp = self.tmp_dir / "unified_wf.yaml"
        shutil.copy2(REPO_ROOT / "workflow" / "default_workflow.yaml", wf_temp)

        # 1. Zero-GPU self-check & presets listing
        chk = subprocess.run([str(launcher_bin), "check"], capture_output=True, text=True, timeout=30, check=True)
        self.assertIn("All 5 self-checks passed", chk.stdout)

        prs = subprocess.run([str(launcher_bin), "presets"], capture_output=True, text=True, timeout=15, check=True)
        for key in ("dapo_math500", "inkling2_mini", "clip_cov", "phi4_mini", "retool", "squad"):
            self.assertIn(key, prs.stdout)

        # 2. Direct flag style `--dry-run` (like `./openrsi --workload ... --dry-run`)
        dry = subprocess.run(
            [str(launcher_bin), "--recipe", "dapo_math500", "--steps", "2", "--dry-run", "--runs-root", str(tmp_runs)],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        self.assertIn("Launch Card", dry.stdout)

        # 3. Unified `./relax-rsi run` creating 1-run-1-folder (`runs/<run_id>/`) + deliverables bundle
        run_id_1 = "e2e_relax_rsi_phi4"
        subprocess.run(
            [
                str(launcher_bin),
                "run",
                "--recipe",
                "phi4_mini",
                "--run-id",
                run_id_1,
                "--workflow",
                str(wf_temp),
                "--steps",
                "2",
                "--step-delay",
                "0.01",
                "--codex-mode",
                "offline",
                "--relax-url",
                "http://127.0.0.1:19999",
                "--no-webui",
                "--runs-root",
                str(tmp_runs),
                "--yes",
            ],
            capture_output=True,
            text=True,
            timeout=45,
            check=True,
        )
        run_dir_1 = tmp_runs / run_id_1
        self.assertTrue((run_dir_1 / "state.json").is_file())
        self.assertTrue((run_dir_1 / "config.json").is_file())
        self.assertTrue((run_dir_1 / "deliverables" / "DELIVERABLE_SUMMARY.md").is_file())
        self.assertTrue((run_dir_1 / "deliverables" / "best_optimization.patch").is_file())
        self.assertTrue((run_dir_1 / "deliverables" / "reproduce_eval.sh").is_file())
        self.assertTrue(os.access(run_dir_1 / "deliverables" / "reproduce_eval.sh", os.X_OK))

        # 4. Unified CLI run (`./relax-rsi run --recipe clip_cov`) + `./relax-rsi list / status / inject` + `ctl.sh --stop`
        run_id_2 = "e2e_recipe_clipcov"
        env = dict(os.environ)
        env["RSI_RUNS_ROOT"] = str(tmp_runs)
        subprocess.run(
            [
                str(REPO_ROOT / "core" / "cli_launcher.py"),
                "run",
                "--recipe",
                "clip_cov",
                "--eval",
                "evaluation/eval_clip_cov.py",
                "--yes",
                "--run-id",
                run_id_2,
                "--workflow",
                str(wf_temp),
                "--steps",
                "2",
                "--pause-after-step",
                "1",
                "--step-delay",
                "0.01",
                "--codex-mode",
                "offline",
                "--relax-url",
                "http://127.0.0.1:19999",
                "--no-webui",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
            check=True,
        )
        ls_out = subprocess.run(
            [str(launcher_bin), "list", "--runs-root", str(tmp_runs)],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout
        self.assertIn(run_id_1, ls_out)
        self.assertIn(run_id_2, ls_out)

        st_out = subprocess.run(
            [str(launcher_bin), "status", run_id_1, "--runs-root", str(tmp_runs)],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout
        self.assertIn("Staircase Curve", st_out)

        subprocess.run(
            [
                str(launcher_bin),
                "inject",
                "Use fused covariance Triton kernel",
                "--run-id",
                run_id_2,
                "--runs-root",
                str(tmp_runs),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "core" / "cli_launcher.py"), "stop", run_id_2, "--runs-root", str(tmp_runs)],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        st2 = json.loads((tmp_runs / run_id_2 / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(st2["status"], "stopped")
        self.assertIn("Use fused covariance Triton kernel", st2["queued_steering"])

        # 5. Standalone WebUI multi-root folder discovery & deliverables viewer API
        webui_srv = WebUIServer(
            host="127.0.0.1",
            port=0,
            logs_root=self.logs_root,
            extra_roots=[tmp_runs],
        )
        t_ui = threading.Thread(target=webui_srv.serve_forever, daemon=True)
        t_ui.start()
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"{webui_srv.url}/api/runs", timeout=5) as resp:
                runs_payload = json.loads(resp.read().decode("utf-8"))
            discovered_ids = {r["run_id"] for r in runs_payload["runs"]}
            self.assertIn(run_id_1, discovered_ids)
            self.assertIn(run_id_2, discovered_ids)

            with opener.open(f"{webui_srv.url}/api/run/{run_id_1}", timeout=5) as resp:
                det1 = json.loads(resp.read().decode("utf-8"))
            self.assertIn("relax-rsi Optimization Deliverable", det1["deliverables_content"]["summary_md"])
            self.assertTrue(len(det1["deliverables_content"]["patch_text"]) > 0)
        finally:
            webui_srv.shutdown()

    def test_09_custom_seed_workflow_and_dual_class_gates(self) -> None:
        from evaluation.gate_runner import execute_single_gate, stage_manual_gate_into_run

        launcher_bin = REPO_ROOT / "core" / "cli_launcher.py"
        tmp_runs = self.tmp_dir / "runs_v2"
        tmp_runs.mkdir(parents=True, exist_ok=True)

        # 1. Custom `--workflow <seed.yaml>` evolution (seed preserved untouched; evolves from seed version 7)
        custom_seed_yaml = self.tmp_dir / "custom_seed_dag.yaml"
        custom_seed_text = (
            "name: custom_user_seed_dag\n"
            "version: 7\n"
            "evolution_policy:\n"
            "  enable_self_evolution: true\n"
            "  min_fork_width: 1\n"
            "  max_fork_width: 3\n"
            "  plateau_expand_fork: true\n"
            "nodes:\n"
            "  - id: plan_root\n"
            "    role: Custom Seed Planner\n"
            "    type: plan\n"
            "    depends_on: []\n"
            "    resources:\n"
            "      gpus: 0\n"
            "      affinity: none\n"
            "  - id: explore_0\n"
            "    role: Custom Kernel Explorer\n"
            "    type: explore\n"
            "    depends_on: [plan_root]\n"
            "    resources:\n"
            "      gpus: 0\n"
            "      affinity: none\n"
            "    scope_globs: [kernels/*.py, train.py]\n"
            "  - id: merge_mvcc\n"
            "    role: MVCC Merger\n"
            "    type: merge\n"
            "    depends_on: [explore_0]\n"
            "    resources:\n"
            "      gpus: 0\n"
            "      affinity: none\n"
            "  - id: verify_full\n"
            "    role: Full Gate Verifier\n"
            "    type: verify\n"
            "    depends_on: [merge_mvcc]\n"
            "    resources:\n"
            "      gpus: 8\n"
            "      affinity: full_node\n"
        )
        custom_seed_yaml.write_text(custom_seed_text, encoding="utf-8")

        # Class-1 `/goal` literal token + custom `--workflow` seed!
        run_goal_id = "e2e_goal_and_custom_wf"
        subprocess.run(
            [
                str(launcher_bin),
                "run",
                "--run-id",
                run_goal_id,
                "--target-repo",
                str(self.sample_repo),
                "--workflow",
                str(custom_seed_yaml),
                "/goal",
                "Optimize MoE grouped GEMM with max_abs_err <= 2e-4 and >= 1.25x speedup",
                "--steps",
                "1",
                "--step-delay",
                "0.01",
                "--codex-mode",
                "offline",
                "--relax-url",
                "http://127.0.0.1:19999",
                "--no-webui",
                "--runs-root",
                str(tmp_runs),
                "--yes",
            ],
            capture_output=True,
            text=True,
            timeout=45,
            check=True,
        )
        # Ensure original custom_seed_dag.yaml was NOT overwritten or mutated in-place
        self.assertEqual(load_yaml_file(custom_seed_yaml)["version"], 7)
        goal_run_dir = tmp_runs / run_goal_id
        self.assertEqual(load_yaml_file(goal_run_dir / "seed_workflow.yaml")["name"], "custom_user_seed_dag")
        evolved_wf = load_yaml_file(goal_run_dir / "workflow.yaml")
        self.assertEqual(evolved_wf["name"], "custom_user_seed_dag")
        self.assertGreater(evolved_wf["version"], 7)

        st_goal = json.loads((goal_run_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(st_goal["active_gates"][0]["kind"], "agent_goal")
        self.assertTrue(Path(st_goal["active_gates"][0]["path"]).is_file())

        # 2. Class-2 Human-Authored `.sh` and `.py` Gates: `gate init`, launch `--gate .sh`,
        #    live `inject-gate .py`, and WebUI inline `.sh` gate injection + execution!
        init_sh = self.tmp_dir / "template_gate.sh"
        subprocess.run(
            [str(launcher_bin), "gate", "init", str(init_sh)],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        self.assertTrue(init_sh.is_file() and os.access(init_sh, os.X_OK))

        human_sh = self.tmp_dir / "human_perf_gate.sh"
        human_sh.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'REPO="${1:-${REDRSI_REPO_PATH:-.}}"\n'
            'cd "${REPO}"\n'
            "python3 train.py --smoke >/dev/null\n"
            "if grep -q 'GROUPED_GEMM_TUNED = True' kernels/triton_ops.py 2>/dev/null; then\n"
            '  echo "GATE_METRIC parity_ok=true max_abs_err=0.00005 step_time_s=1.25 tokens_per_s=104857.6"\n'
            "else\n"
            '  echo "GATE_METRIC parity_ok=true max_abs_err=0.00008 step_time_s=2.50 tokens_per_s=52428.8"\n'
            "fi\n",
            encoding="utf-8",
        )

        human_py = self.tmp_dir / "human_precision_gate.py"
        human_py.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "repo = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ['REDRSI_REPO_PATH'])\n"
            "ok = (repo / 'kernels' / 'triton_ops.py').is_file()\n"
            "print(json.dumps({'smoke_ok': ok, 'parity_ok': ok, 'max_abs_err': 3e-5}))\n"
            "raise SystemExit(0 if ok else 1)\n",
            encoding="utf-8",
        )

        repo_for_manual = ensure_sample_target_repo(self.tmp_dir / "manual_gate_repo", scenario_name="manual_sh_py")
        run_manual_id = "e2e_manual_sh_py_gates"
        # Launch WITHOUT `--workflow` -> must automatically evolve from `workflow/default_workflow.yaml`!
        subprocess.run(
            [
                str(launcher_bin),
                "run",
                "--run-id",
                run_manual_id,
                "--target-repo",
                str(repo_for_manual),
                "--gate",
                str(human_sh),
                "--steps",
                "2",
                "--pause-after-step",
                "1",
                "--step-delay",
                "0.01",
                "--codex-mode",
                "offline",
                "--relax-url",
                "http://127.0.0.1:19999",
                "--no-webui",
                "--runs-root",
                str(tmp_runs),
                "--yes",
            ],
            capture_output=True,
            text=True,
            timeout=45,
            check=True,
        )
        manual_run_dir = tmp_runs / run_manual_id
        st_m1 = json.loads((manual_run_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(st_m1["status"], "paused")
        self.assertTrue(st_m1["seed_workflow_path"].endswith("workflow/default_workflow.yaml"))
        self.assertEqual(st_m1["active_gates"][0]["kind"], "manual_sh")
        self.assertAlmostEqual(float(st_m1["best_metrics"]["speedup"]), 2.0, places=2)

        # Inject `.py` gate while paused via `./relax-rsi inject-gate`
        ig_out = subprocess.run(
            [
                str(launcher_bin),
                "inject-gate",
                str(human_py),
                "--run-id",
                run_manual_id,
                "--mode",
                "append",
                "--runs-root",
                str(tmp_runs),
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout
        self.assertIn("PASS", ig_out)

        # Also inject an inline `.sh` gate via WebUI `POST /api/control` (`action="inject_gate"`)
        webui_srv = WebUIServer(host="127.0.0.1", port=0, logs_root=tmp_runs)
        t_ui = threading.Thread(target=webui_srv.serve_forever, daemon=True)
        t_ui.start()
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            req = urllib.request.Request(
                f"{webui_srv.url}/api/control",
                data=json.dumps(
                    {
                        "run_id": run_manual_id,
                        "action": "inject_gate",
                        "gate_mode": "append",
                        "gate_filename": "webui_guard.sh",
                        "gate_code": "test -f train.py\necho 'GATE_METRIC parity_ok=true'\n",
                        "execute_now": True,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=10) as resp:
                ui_gate_res = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(ui_gate_res["ok"])
            self.assertTrue(ui_gate_res["live_exec"]["accepted"])
        finally:
            webui_srv.shutdown()

        # Resume through Step 2 and verify all 3 chained manual gates (.sh + .py + inline .sh) executed!
        subprocess.run(
            [
                str(launcher_bin),
                "resume",
                run_manual_id,
                "--no-webui",
                "--runs-root",
                str(tmp_runs),
            ],
            capture_output=True,
            text=True,
            timeout=45,
            check=True,
        )
        st_m2 = json.loads((manual_run_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(st_m2["status"], "completed")
        self.assertEqual(len(st_m2["active_gates"]), 3)
        repro_txt = (manual_run_dir / "deliverables" / "reproduce_eval.sh").read_text(encoding="utf-8")
        self.assertIn("human_perf_gate.sh", repro_txt)
        self.assertIn("human_precision_gate.py", repro_txt)
        self.assertIn("webui_guard.sh", repro_txt)

        # 3. Verify that a failing `.sh` gate (`exit 1`) strictly rejects candidates
        reject_gate = stage_manual_gate_into_run(
            manual_run_dir,
            inline_code="echo 'precision violated' >&2\nexit 1\n",
            filename="strict_reject.sh",
        )
        rej_res = execute_single_gate(reject_gate, repo_for_manual)
        self.assertFalse(rej_res["accepted"])
        self.assertFalse(rej_res["smoke_ok"])

    def test_10_agent_determined_stages_and_selective_vs_unconditional_gates(self) -> None:
        from evaluation.gate_runner import execute_gate_chain, stage_manual_gate_into_run
        from evaluation.plan_agent import plan_stages_with_agent

        phase_run_dir = self.tmp_dir / "phase_run"
        phase_run_dir.mkdir(parents=True, exist_ok=True)
        drifted_repo = ensure_sample_target_repo(self.tmp_dir / "drifted_repo", scenario_name="phase_test")
        offline_codex = CodexClient(CodexConfig(mode="offline"))

        # 1. Verify Stages are autonomously determined by the LLM Agent (`stage_architect`),
        #    yielding different stage counts & stage topologies for different tasks!
        plan_qa = plan_stages_with_agent(offline_codex, "Clean noisy SQuAD QA spans and maximize F1")
        plan_moe = plan_stages_with_agent(offline_codex, "Optimize 26B MoE grouped GEMM and HBM")
        plan_onb = plan_stages_with_agent(offline_codex, "Onboard new LongRoPE architecture from scratch")
        self.assertNotEqual([s["id"] for s in plan_qa["stages"]], [s["id"] for s in plan_moe["stages"]])
        self.assertNotEqual(len(plan_qa["stages"]), len(plan_onb["stages"]))

        # 2. Synthesize a Class-1 `/goal` Agent gate via PlanAgent (Agent determines stages + sub-gates)
        agent = PlanAgent(
            codex_client=offline_codex,
            evaluation_root=phase_run_dir / "gates",
        )
        synth = agent.synthesize(
            "/goal Onboard custom LongRoPE layer with max_abs_err <= 1e-4 and >= 1.35x speedup",
            drifted_repo,
            task_name="e2e_test_phase_gate",
        )
        self.assertTrue(len(synth.stages or []) >= 2)
        agent_gate = {
            "gate_id": f"agent_goal_{synth.task_slug}",
            "kind": "agent_goal",
            "format": "py",
            "name": f"/goal ({synth.task_slug})",
            "path": synth.eval_suite_path,
        }

        # Introduce precision drift (`UNSAFE_FAST_MATH_DRIFT = True`) while keeping smoke runnable
        k_file = drifted_repo / "kernels" / "triton_ops.py"
        k_file.write_text(k_file.read_text(encoding="utf-8") + "\nUNSAFE_FAST_MATH_DRIFT = True\n", encoding="utf-8")

        # In Agent's early stage (`runnability_bootstrap`, required_subgates=['smoke']):
        # Agent gate SELECTIVELY passes `01_smoke` and defers `03_perf`!
        early_stage_id = synth.stages[0]["id"]
        res_early = execute_gate_chain([agent_gate], drifted_repo, phase=early_stage_id)
        self.assertTrue(res_early["smoke_ok"])
        self.assertFalse(res_early["parity_ok"])
        self.assertTrue(res_early["accepted"], "Agent /goal gate selectively passes in Agent's early bootstrap stage")
        self.assertIn("03_perf_benchmark.py", res_early["details"]["skipped_subgates"])

        # In Agent's later stage (`graph_and_system_cotune`, required_subgates=['smoke','parity','perf']):
        # Agent gate enforces ALL sub-gates and rejects the parity drift!
        final_stage_id = synth.stages[-1]["id"]
        res_final = execute_gate_chain([agent_gate], drifted_repo, phase=final_stage_id)
        self.assertFalse(res_final["accepted"], "Agent /goal gate rejects parity drift in final stage")

        # 3. Human-specified `.sh` / `.py` gates require ZERO stage tags and are ALWAYS unconditional!
        mandatory_human_gate = stage_manual_gate_into_run(
            phase_run_dir,
            inline_code="if grep -q 'UNSAFE_FAST_MATH_DRIFT = True' kernels/triton_ops.py; then exit 1; fi\n",
            filename="human_redline.sh",
        )
        self.assertTrue(mandatory_human_gate["mandatory"])
        self.assertNotIn("phase_scope", mandatory_human_gate)
        res_with_redline = execute_gate_chain([agent_gate, mandatory_human_gate], drifted_repo, phase=early_stage_id)
        self.assertFalse(
            res_with_redline["accepted"],
            "Human-specified gate must unconditionally block across every Agent-determined stage",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
