# Paper 70 Expanded Submission Plan

Date: 2026-06-21

Target: rebuild Paper 70 into a 25+ page ICLR-style frozen submission archive under the expanded standard. The goal is not to make the result look flattering. The goal is to determine whether explicit branch-aware language-free task recovery survives hostile review against strong learned, memory, conformal, sequence, and planning baselines.

## Starting Point

- Current version: v4 real MuJoCo rebuild.
- Current PDF: 3 pages at `C:/Users/wangz/Downloads/70.pdf`.
- Current terminal state: `KILL_ARCHIVE`.
- Current evidence scale: 3,360 main eval rows, 420 ablation rows, and 1,680 stress rows.
- Current blocker: `branch_aware_recovery` reaches 0.952 success on `combined_stress`, while `goal_classifier` reaches 0.976.
- Current stress blocker: at stress level 1.00, `branch_aware_recovery` reaches 0.839 success, while `goal_classifier` reaches 0.964.
- Current ablation blocker: `branch_no_branch_set` and `branch_no_failure_memory` beat the full branch method in the v4 ablation grid.
- Current manuscript blocker: short paper, placeholder bibliography, no formal identifiability analysis, no generated appendix tables, no validator, and no bright boxed citation settings.

## Submission Claim To Test

The strongest defensible claim is:

> Maintaining an explicit set of language-free task branches can recover from ambiguous physical corrections, hidden goal shifts, and embodiment shifts better than strong learned goal inference and uncertainty/planning baselines, while reducing false recovery under severe stress.

This claim must be falsified if any of the following happen:

- A learned, sequence, memory, conformal, or planning baseline matches or beats branch-aware recovery on hard splits.
- The branch mechanism only wins by increasing correction burden, false recovery, unsafe contact, or diagnostic probing.
- Removing the explicit branch set, failure memory, correction likelihood, diagnostic probe, or tail-risk objective does not harm the method by a preregistered margin.
- Strong baselines dominate at fixed false-recovery, fixed correction-budget, or maximum-stress operating points.

## Theory Additions

Add a formal section defining language-free task recovery as belief maintenance over latent task goals:

- Rollout notation: latent goal, observed hint, physical correction vector, correction dropout, hidden goal shift, control authority, and terminal task success.
- Branch-belief update: likelihood from correction alignment, diagnostic-probe information, failure-memory prior, and tail-risk planning objective.
- False-recovery risk: define committing to a wrong task branch as a decision-theoretic risk, not just a classification error.
- Identifiability proposition: if correction traces are separable by a supervised feature map, an explicit branch object is not identifiable as the necessary mechanism.
- Branch-necessity criterion: a component is supported only if removing it reduces hard-split success or fixed-risk recall by a frozen margin.
- Negative theorem: benchmarks with highly informative correction vectors can reward direct goal classifiers and make explicit branch maintenance redundant.

## Experiment Expansion

### Implementation

- Add argparse CLI for seeds, eval episodes, ablation episodes, stress episodes, training size, workers, splits, ablation splits, stress levels, results dir, and figures dir.
- Keep CPU-only execution and bounded RAM by using compact sklearn models, small sequence features, and streaming CSV writes.
- Isolate development runs under `results/dev_*` and `figures/dev_*`; preserve final frozen outputs under `results/` and `figures/`.
- Record a development log, then freeze the final protocol before the full run.

### Data Splits

Retain the original five splits and add harder falsification splits:

- `conflicting_corrections`: valid human corrections point toward different plausible goals across time.
- `delayed_correction`: useful correction evidence arrives late after early commitment pressure.
- `sparse_correction`: few nonverbal interventions are observed, stressing branch uncertainty.
- `misleading_demonstration`: initial hint strongly favors the wrong goal.
- `adversarial_hint_shift`: hint and physical correction are intentionally decoupled.
- `embodiment_control_loss`: control authority and drag shift after the initial correction.
- `obstacle_induced_correction`: corrections are partly safety/obstacle avoidance rather than task intent.
- `near_symmetric_goals`: goals are deliberately hard to distinguish from short correction traces.
- `correction_dropout_burst`: correction observations disappear in bursts.
- `combined_extreme_stress`: all major stressors combined.

### Methods

Evaluate the proposed method against uncomfortable baselines:

- Observed-only behavior cloning.
- Logistic goal classifier.
- Multinomial ridge classifier.
- Random forest goal classifier.
- HistGradientBoosting goal classifier.
- kNN memory retrieval.
- Inverse reward fit.
- Ensemble uncertainty planner.
- Conformal risk filter.
- HMM-style sequence filter over latent goals.
- Particle belief planner.
- Receding-horizon MPC with inferred goal.
- Correction-only Bayes filter.
- Branch-aware recovery v4.
- Branch-aware recovery v5.
- Oracle active goal.

### Proposed v5 Development

Before freeze only:

- Add calibrated branch-belief updates from correction alignment, hint reliability, and late correction evidence.
- Penalize premature commitment when branch entropy is high.
- Separate task-intent corrections from obstacle-avoidance corrections using trajectory geometry.
- Add a correction-budget-aware diagnostic probe policy, not unlimited probing.
- Add tail-risk objective terms for false recovery, unsafe contact, and correction burden.
- Keep a change only if it is mechanistically justified and improves at least one predefined development gate without hiding regressions.

### Metrics

Report all predefined metrics:

- Success, false recovery, unsafe contact, mean corrections, path length, diagnostic steps, final confidence, and final-goal accuracy by split.
- AUROC/AUPRC for latent-goal identification where score outputs exist.
- Recall/success at fixed false-recovery budgets: 5%, 10%, and 20%.
- Success at fixed correction budgets: 0, 1, 2, and 3 observed corrections.
- Seed-level paired deltas against every non-oracle baseline.
- Aggregate hard-split metrics and valid/nominal retention metrics.
- Stress sweep over correction noise, dropout, hint reliability, hidden-shift probability, drag, control limit, obstacle pressure, and branch symmetry.

### Decision Gates

Use frozen gates after development:

- `KILL_ARCHIVE` if branch-aware v5 fails to beat the strongest non-oracle hard-split baseline by at least 0.030 success.
- `KILL_ARCHIVE` if v5 fails to beat the strongest combined/extreme-stress baseline by at least 0.030 success.
- `KILL_ARCHIVE` if v5 does not have the best or within-0.030 best success at fixed 10% false-recovery budget.
- `KILL_ARCHIVE` if v5 loses the maximum-stress gate to any non-oracle baseline.
- `KILL_ARCHIVE` if any removed-component ablation matches or beats full v5 within 0.020 success or fixed-risk success.
- `KILL_ARCHIVE` if v5 wins only by using substantially more corrections, diagnostics, or unsafe contacts than the best baseline.
- `STRONG_REVISE` only if all local gates pass; ICLR-main readiness still requires real-robot or public-benchmark validation and a manual related-work audit.

## Manuscript Expansion

The final paper must be at least 25 pages without filler:

- Main paper: problem setup, method, theory, calibration protocol, experimental design, main result, false-recovery analysis, correction-budget analysis, ablations, stress tests, failure cases, and limitations.
- Appendix: full metrics table, full paired statistics, all seed metrics, all ablations, stress sweep, negative cases, protocol freeze, and reproducibility checklist.
- Replace placeholder references with verified primary sources for goal recognition, inverse reinforcement learning, shared autonomy, corrective feedback, conformal prediction, uncertainty baselines, MuJoCo, and scikit-learn.
- Use bright boxed clickable in-text citations and cross-references through `hyperref`.

## Validation And Artifact Rules

- Build final numbered PDF only at `C:/Users/wangz/Downloads/70.pdf`.
- Never copy any PDF to the visible Desktop.
- Add `scripts/render_submission_assets.py`, `scripts/build_submission_pdf.ps1`, and `scripts/validate_submission_artifacts.py`.
- Validator must check expected row counts, generated figures, generated tables, citation-box settings, 25+ page PDF, Downloads-only output, public repo URL, and Desktop hygiene.
- Render representative PDF pages to PNG and visually inspect title/citations, figures, dense tables, appendix pages, and references.
- Commit and push the public GitHub repo after validation.
- Update `GLOBAL_POOL_STATUS.md`, `BATCH_STATUS.md`, `MASTER_REPORT.md`, `SUBMISSION_STATUS.md`, `MASTER_SUBMISSION_REPORT.md`, and `SUBMISSION_AUDIT_MATRIX.csv`.
