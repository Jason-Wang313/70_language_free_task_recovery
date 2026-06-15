# Paper 70 ICLR-Main Submission-Readiness Execution Plan

Date: 2026-06-15
Paper: 70 - `language_free_task_recovery`
Target venue posture: ICLR main only if supported by evidence
Current terminal label entering audit: `KILL_ARCHIVE`

## Goal

Rebuild and audit Paper 70 as a real submission candidate rather than a cosmetic manuscript. The audit must decide whether the MuJoCo language-free task-recovery evidence can honestly support an ICLR-main submission, or whether the paper remains a terminal negative result.

## Decision Rule

Upgrade from `KILL_ARCHIVE` only if all of the following are true:

1. The proposed `branch_aware_recovery` method decisively beats the strongest non-oracle baseline, especially `goal_classifier`, on combined stress.
2. The advantage remains under the strongest stress settings, not only on easier splits.
3. Ablations show the claimed branch mechanism is necessary, not replaceable by simpler variants.
4. The evidence is reproducible from checked-in code, raw CSVs, and a clean PDF build.
5. The resulting paper states limitations, failure modes, and prior-work boundaries honestly.

If any of these gates fail, preserve `KILL_ARCHIVE` and document the failure mode precisely.

## Evidence Gates

Run these checks before changing the decision:

1. Code integrity: compile the experiment source with `python -m py_compile src/run_experiment.py`.
2. Result integrity: verify all required CSVs exist, are nonempty, finite, and schema-valid.
3. Scale check: confirm the recorded evidence includes 7 seeds, 3,360 main rollouts, 420 ablation rollouts, and 1,680 stress rollouts.
4. Baseline check: verify `goal_classifier`, `memory_retrieval_recovery`, `conformal_risk_filter`, `inverse_reward_fit`, `ensemble_uncertainty_planner`, `observed_only_bc`, and `oracle_goal` are present.
5. Stress check: confirm combined-stress and max-stress outcomes are represented in the raw and summary files.
6. Ablation check: confirm ablation results can test whether the proposed branch mechanism is necessary.
7. Paper build: run LaTeX/BibTeX to produce a clean PDF and copy only the numbered PDF to `C:/Users/wangz/Downloads/70.pdf`.
8. Artifact hygiene: confirm no numbered PDF is copied to the visible Desktop.
9. GitHub hygiene: confirm the matching public GitHub repository exists and the local commit is pushed.
10. Root-report hygiene: update `GLOBAL_POOL_STATUS.md`, `BATCH_STATUS.md`, `SUBMISSION_STATUS.md`, `MASTER_REPORT.md`, and `MASTER_SUBMISSION_REPORT.md`.

## Expected Risk

The existing evidence summary already reports that `branch_aware_recovery` reaches 0.952 success on combined stress while `goal_classifier` reaches 0.976, with paired difference -0.024 +/- 0.047. Unless direct verification contradicts that result, Paper 70 cannot honestly become ICLR-main-ready in this pass.

## Execution Order

1. Re-check repository cleanliness and result inventory.
2. Run code and CSV integrity gates.
3. Rebuild the paper PDF and repair recoverable build warnings.
4. Write a terminal audit with exact evidence and rejection rationale.
5. Update child status, local audit docs, and root reports.
6. Commit and push the Paper 70 repository.
7. Verify `Downloads/70.pdf`, no Desktop copy, public GitHub visibility, clean git state, and root report consistency.

