# Paper 70 Protocol Freeze

Date: 2026-06-21

Frozen command:

```powershell
python src\run_experiment.py --seeds 8 --episodes 6 --ablation-episodes 4 --stress-episodes 3 --train-scenes 1800 --workers 4 --splits nominal ambiguous_nonverbal_correction hidden_goal_shift embodiment_shift combined_stress conflicting_corrections delayed_correction sparse_correction misleading_demonstration adversarial_hint_shift embodiment_control_loss obstacle_induced_correction near_symmetric_goals correction_dropout_burst combined_extreme_stress --ablation-splits combined_stress conflicting_corrections delayed_correction near_symmetric_goals --stress-splits combined_stress adversarial_hint_shift combined_extreme_stress --stress-levels 0.0 0.25 0.5 0.75 1.0 --results-dir results --figures-dir figures
```

Expected frozen row counts:

- Training examples: 1,800.
- Main method-evaluation rows: 11,520.
- Main seed-summary rows: 1,920.
- Main split-method metric rows: 240.
- Pairwise rows versus `branch_aware_recovery_v5`: 225.
- Ablation raw rows: 1,536.
- Ablation split-method metric rows: 48.
- Stress raw rows: 2,880.
- Stress summary rows: 120.

Frozen terminal gates:

- `KILL_ARCHIVE` if `branch_aware_recovery_v5` fails to beat the strongest non-oracle hard-split baseline by at least 0.030 success.
- `KILL_ARCHIVE` if `branch_aware_recovery_v5` fails to beat the strongest combined/extreme-stress baseline by at least 0.030 success.
- `KILL_ARCHIVE` if `branch_aware_recovery_v5` is not best or within 0.030 of best at the fixed 10 percent false-recovery budget.
- `KILL_ARCHIVE` if `branch_aware_recovery_v5` loses the maximum-stress gate to any non-oracle baseline.
- `KILL_ARCHIVE` if any removed-component ablation matches or beats full v5 within 0.020 success or fixed-risk success.
- `KILL_ARCHIVE` if v5 wins only by using substantially more corrections, diagnostics, or unsafe contacts than the best baseline.
- `STRONG_REVISE` only if all local gates pass; real-robot or public-benchmark validation is still required for ICLR-main readiness.

No post-freeze result filtering, method retuning, split removal, or gate rewriting is permitted.
