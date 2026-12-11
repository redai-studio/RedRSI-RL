<div align="center">

# REDRSI-RL

**Recursive Self-Improvement of Post-Training Infrastructure<br>
via Memory-Driven Evolving Workflows and Runtime Co-Design**

[<img src="assets/badges/license.png" width="128" height="20" alt="License: Apache 2.0">](LICENSE)
[<img src="assets/badges/python.png" width="97" height="20" alt="Python 3.10 or later">](pyproject.toml)

**[Architecture](#architecture) · [Quick start](#quick-start) · [Experiments](#experiments)**

</div>

![Benchmark gains across workloads, time saved by running agents in parallel, and the cost of runtime tuning](assets/figures/overview_perf.png)

## Architecture

In the **inner loop**, agents edit different parts of the training stack in parallel. They test individual changes on a subset of the available accelerators, then combine promising changes and test them together.

The **outer loop** adjusts how agents search for improvements. If agents repeatedly edit the same files, the planner can assign them different parts of the codebase in the next round. If trials are queuing up for a full node, the planner can add a check that runs on fewer devices first.

![Two feedback loops connect memory from earlier runs, workflow planning, parallel agents, the Relax runtime, and verification](assets/figures/arch.png)

| Report section | How it works | Implementation |
| --- | --- | --- |
| §3.1 · Workflow evolution | Scheduler metrics and test results guide changes to workflow stages, agent assignments, and checks. The memory bank stores findings for future runs. | [Workflow evolver](core/workflow_evolver.py) · [Seed workflow](workflow/default_workflow.yaml) · [Memory bank](core/memory_bank.py) |
| §3.2 · Parallel execution | Each agent works in its own Git worktree. While some agents write code, the scheduler runs hardware checks on other candidates. It then merges promising changes for verification. | [DAG scheduler](core/dag_scheduler.py) · [Controller](core/controller.py) |
| §3.3 · Runtime tuning | The Relax autotuning client can test supported changes to operators or settings while keeping workers running and model state in memory. Numerical checks and performance measurements determine which changes to keep. | [Relax autotuning client](core/relax_autotune.py) · [Relax Hot-Tuning PR #1011](https://github.com/redai-studio/Relax/pull/1011) |

## Quick start

From the repository root, install the CLI with Python 3.10 or later and check the available commands.

```bash
python3 -m pip install -e .
redrsi-rl --help
redrsi-rl up --help
```

To run a recipe, you’ll need a separate [Relax](https://github.com/redai-studio/Relax) checkout, the model and dataset for your workload, and an environment configured for your accelerators. All four recipes use devices 0–7 and the Codex CLI backend by default. Sign in with `codex login` to use that backend.

For an OpenAI-compatible or Anthropic-compatible API, select the corresponding backend with `--backend openai` or `--backend anthropic`. The [backend configuration example](.redrsi-rl.env.example) shows how to set the model, endpoint, and credentials.

To run DAPO, use `--repo` to specify your Relax checkout and `--cmd` to specify the training command you normally run from its root. Replace the example paths with your own.

```bash
redrsi-rl up recipes/dapo_math500/redrsi.yaml \
  --repo /path/to/Relax \
  --cmd 'bash path/to/your_dapo_training_script.sh'
```

| Recipe | Start with | What the recipe does |
| --- | --- | --- |
| [DAPO-Math-500](recipes/dapo_math500/redrsi.yaml) | A working DAPO training command | Optimizes end-to-end throughput while checking that reward and loss track their baseline curves. |
| [ReTool](recipes/retool/redrsi.yaml) | A multi-turn RL training command that uses a tool sandbox | Tunes rollout and actor updates while checking reward and loss against the baseline. |
| [Phi-4-mini](recipes/phi4_mini/redrsi.yaml) | A goal to add model support | Checks weight mapping, verifies that forward-pass outputs match the reference, and confirms that training loss decreases before tuning GRPO throughput. |
| [Clip-Cov](recipes/clip_cov/redrsi.yaml) | A goal to implement a new training objective | Checks the covariance-clipped objective for numerical correctness, then optimizes it during RL training. |

To see how to start a run with your own command or goal, use `redrsi-rl run --help`. Once a run is underway, use `redrsi-rl status` to check its progress or `redrsi-rl ui --port 18880` to open the [dashboard](webui/server.py). The [metrics schema](core/metrics_schema.py) defines what the dashboard tracks.

You can steer the agents during a run with a command such as `redrsi-rl direct "Focus on actor update time"`. When the run finishes, use `redrsi-rl export RUN_ID --out ./artifacts` to export the recorded metrics and any available artifacts, including the best optimization patch.

## Experiments

The *REDRSI-RL* technical report (§4 and Appendix B) compares REDRSI-RL with single-agent Codex (`/goal`) and an adapted version of InfraRSI. The six benchmarks cover training speed, support for new models and algorithms, and synthetic data curation. For each benchmark, all three systems started from the same Git commit, used the same agent model and evaluation checks, and had the same limits on rounds and wall-clock time.

### What improved on each workload?

| Workload | Hardware | Metric | Baseline | Best verified result | Gain |
| --- | --- | --- | ---: | ---: | ---: |
| DAPO | 8× H800 | Seconds/step ↓ | 139.95 | 104.39 | 1.34× |
| ReTool | 8× H800 | Seconds/step ↓ | 153.07 | 106.80 | 1.43× |
| Inkling-2-Mini | 8× H20-96G | Tokens/s ↑ | 1.06k | 3.37k | 3.18× |
| Phi-4-mini | 8× H20-141G | Tokens/s ↑ | 5.18k | 11.39k | 2.20× |
| Clip-Cov | 8× H20-141G | Tokens/s ↑ | 8.83k | 13.55k | 1.53× |
| SQuAD QA | 8× H20-141G | Validation F1 ↑ | 5.66% | 36.92% | 6.52× |

**Gain** compares the best verified result with that workload’s baseline. For step time, divide the baseline time by the best time. For throughput and F1, divide the best value by the baseline.

All five RL benchmarks use matched global batch sizes and measure the full Relax training loop, including SGLang rollout and Megatron actor training. In the detailed results below, **Train MFU** measures model FLOPs utilization during the actor training phase. **TTT Gain** compares time to target. A value of 2× means the method reached the same performance target in half the time Codex needed.

[![Report Table 4. Benchmark results for all three systems, including verification checks, utilization, proposal counts, and time to target](assets/figures/table_detail.png)](assets/figures/table_detail.png)

Each workload defines what the agents can change and how those changes are evaluated. For example, Clip-Cov checks the new training objective for numerical correctness. SQuAD measures how well a student model answers questions after training on synthetic question-answer pairs.

[![Report Table 3. Workloads, hardware, components the agents can change, and verification criteria for each scenario](assets/figures/taxonomy.png)](assets/figures/taxonomy.png)

### How did REDRSI-RL get Qwen4-SFT running on Ascend?

In a separate supervised fine-tuning (SFT) run on **16 Ascend 910C NPUs**, the initial Qwen4-SFT configuration failed all four onboarding checks. After fixing the issues those checks caught, REDRSI-RL tuned padding, memory allocation, and the chunk size for logits. Two candidate changes failed parity checks. The report records a peak of **13,782 tokens/s** and a **2.04×** speedup over the first configuration to pass all four checks.

![Report Figure 9. Qwen4-SFT checks pass on Ascend, followed by throughput gains as optimizations are applied](assets/figures/qwen4-ascend.png)

### Does adapting the workflow improve throughput?

In the Clip-Cov ablation, all runs used parallel agents and runtime hot-tuning. With the initial workflow held fixed, throughput reached **8.61k tokens/s**. When REDRSI-RL could revise the workflow between rounds, throughput reached **11.56k tokens/s**, a **34.4%** increase. The figure also shows runs that replayed later workflow snapshots without further changes.

![Report Figure 11. Clip-Cov throughput with fixed and evolving workflows, plus the effect of workflow evolution on other benchmarks](assets/figures/self-evolve.png)

### How many tokens can Relax process in 65 minutes?

During a **65-minute**, three-stage SFT run, Relax applied **12 live changes** without restarting the job and processed **73.44 million training tokens**. Over the same 65 minutes, the run with a fixed configuration processed **65.81 million tokens**, and the run with eight cold restarts processed **47.51 million**. A separate DAPO-Prod measurement (left panel) shows a **4.04×** speedup per tuning trial when Relax keeps workers running between trials.

![Report Figure 13. Time per DAPO tuning trial, tokens processed in a 65-minute SFT run, and the effect of disabling hot-tuning](assets/figures/hot_tuning.png)

## Acknowledgements

We thank the [Relax](https://github.com/redai-studio/Relax) team and contributors for the open-source post-training engine that powers our RL experiments and supports live runtime tuning.

## Citation

If you find **RedRSI-RL** useful in your research or engineering work, please consider citing our [Technical Report](docs/RedRSI-RL_Technical_Report.pdf):

```bibtex
@article{redrsi2026,
  title   = {RedRSI-RL: Recursive Self-Improvement of Post-Training Infrastructure via Memory-Driven Evolving Workflows and Runtime Co-Design},
  author  = {RedRSI Team, RAI Studio},
  year    = {2026},
  note    = {Technical Report, available in docs/RedRSI-RL\_Technical\_Report.pdf}
}
```

## License

[Apache License 2.0](LICENSE)
