# Paper 70 Development Log

Date: 2026-06-21

## Development Runs

### Smoke run

Command:

```powershell
python src\run_experiment.py --seeds 1 --episodes 1 --ablation-episodes 1 --stress-episodes 1 --train-scenes 240 --workers 1 --splits nominal combined_stress --ablation-splits combined_stress --stress-splits combined_stress --stress-levels 0.0 1.0 --results-dir results\dev_smoke_20260621 --figures-dir figures\dev_smoke_20260621
```

Outcome: completed, but exposed an avoidable runtime issue. The first expanded runner called sklearn predictors at every MuJoCo step, making the protocol too slow.

Change: switched learned inference to event-driven updates. Classifier probabilities are recomputed when new correction evidence arrives; the MuJoCo rollout loop uses cached belief logits.

### Smoke rerun after inference patch

Command:

```powershell
python src\run_experiment.py --seeds 1 --episodes 1 --ablation-episodes 1 --stress-episodes 1 --train-scenes 240 --workers 1 --splits nominal combined_stress --ablation-splits combined_stress --stress-splits combined_stress --stress-levels 0.0 1.0 --results-dir results\dev_smoke_20260621_fast --figures-dir figures\dev_smoke_20260621_fast
```

Outcome: completed faster and preserved the negative decision.

### Moderate dev run

Command:

```powershell
python src\run_experiment.py --seeds 2 --episodes 2 --ablation-episodes 2 --stress-episodes 2 --train-scenes 600 --workers 4 --splits nominal hidden_goal_shift combined_stress adversarial_hint_shift combined_extreme_stress --ablation-splits combined_stress combined_extreme_stress --stress-splits combined_stress combined_extreme_stress --stress-levels 0.0 0.5 1.0 --results-dir results\dev_20260621_0018 --figures-dir figures\dev_20260621_0018
```

Outcome: completed. It showed two evaluation artifacts: false recovery was inflated by transient wrong-goal proximity, even for oracle rollouts, and diagnostic probing could fire on too many uncertain steps.

Change: false recovery now emphasizes terminal wrong commitment or wrong-goal contact on failed rollouts; diagnostic probes are capped.

### Moderate rerun after metric/probe patch

Command:

```powershell
python src\run_experiment.py --seeds 2 --episodes 2 --ablation-episodes 2 --stress-episodes 2 --train-scenes 600 --workers 4 --splits nominal hidden_goal_shift combined_stress adversarial_hint_shift combined_extreme_stress --ablation-splits combined_stress combined_extreme_stress --stress-splits combined_stress combined_extreme_stress --stress-levels 0.0 0.5 1.0 --results-dir results\dev_20260621_0023 --figures-dir figures\dev_20260621_0023
```

Outcome: completed. `branch_aware_recovery_v5` improved modestly but still failed hard-split, fixed-risk, stress, ablation, and correction-burden gates.

Change: made one final mechanism-justified improvement by letting the branch filter use learned correction evidence as a stronger calibrated likelihood while keeping ablations that can expose classifier-only redundancy.

### Final sanity run

Command:

```powershell
python src\run_experiment.py --seeds 2 --episodes 1 --ablation-episodes 1 --stress-episodes 1 --train-scenes 600 --workers 4 --splits combined_stress adversarial_hint_shift combined_extreme_stress --ablation-splits combined_stress combined_extreme_stress --stress-splits combined_stress combined_extreme_stress --stress-levels 0.0 1.0 --results-dir results\dev_20260621_0028 --figures-dir figures\dev_20260621_0028
```

Outcome: completed and remained negative. Further changes would risk result-chasing, so the protocol is frozen.

## Frozen-Protocol Boundary

No method, metric, split, ablation, or gate changes are allowed after the protocol freeze unless the run crashes or produces invalid files. Recoverable implementation failures may be fixed, but any fix must be logged and the frozen run restarted from scratch.

## Post-Freeze Recoverable Runner Failure

The first frozen launch used the frozen command with `--workers 4` and the process-pool backend. The parent process became idle, no worker processes remained alive, and no final summary or stderr was produced. This was treated as a recoverable Windows multiprocessing implementation failure, not a result failure.

Recovery action: stop only the hung parent process, replace `ProcessPoolExecutor` with `ThreadPoolExecutor`, keep the exact frozen seeds, splits, methods, row counts, gates, and command-line arguments, and restart the frozen run from scratch.
