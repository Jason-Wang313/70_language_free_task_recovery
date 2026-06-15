# Paper 70 Terminal Audit - 2026-06-15

Paper: `language_free_task_recovery`
Decision: `KILL_ARCHIVE`
ICLR-main ready: no

## Verification Performed

1. Source compile gate passed with `python -m py_compile src/run_experiment.py`.
2. CSV integrity gate passed for all result CSVs: files are present, nonempty, finite, and schema-readable.
3. Evidence scale matched the reported claims:
   - Main rollouts: 3,360
   - Ablation rollouts: 420
   - Stress rollouts: 1,680
   - Seeds: 0, 1, 2, 3, 4, 5, 6
4. Baselines were present in the main evidence: `goal_classifier`, `memory_retrieval_recovery`, `conformal_risk_filter`, `inverse_reward_fit`, `ensemble_uncertainty_planner`, `observed_only_bc`, and `oracle_goal`.
5. PDF rebuild completed and `C:/Users/wangz/Downloads/70.pdf` was refreshed.
6. BibTeX sort warnings were repaired by adding stable `key` fields to the local reference entries.
7. No visible Desktop copy of `70.pdf` was present after the audit.

## Fatal Evidence

The proposal fails the ICLR-main decision rule. On combined stress, the proposed `branch_aware_recovery` method reaches 0.952 success, while the strongest non-oracle baseline, `goal_classifier`, reaches 0.976. The paired branch-minus-classifier success difference is -0.024 +/- 0.047.

At the maximum stress level, `branch_aware_recovery` reaches 0.839 success while `goal_classifier` reaches 0.964. This is not a borderline narrative problem; it is the central result.

The ablation evidence also fails to support the mechanism claim. On the ablation combined-stress grid, `branch_full` reaches 0.843 success, while `branch_no_branch_set` and `branch_no_failure_memory` each reach 0.929. Removing claimed components improves performance, so the branch-mechanism story is not submission-ready.

## Decision

Paper 70 remains `KILL_ARCHIVE`. It is a reproducible negative result with useful evidence, but it is not an honest ICLR-main submission candidate.

## Revival Requirements

To revive this paper, a future version would need a new branch mechanism that decisively beats `goal_classifier` under combined and maximum stress, demonstrates lower false recovery, and has ablations where the full mechanism is clearly better than removed-component variants. A public benchmark or real-robot validation would still be needed for a credible main-conference claim.

