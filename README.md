# 70 Language-Free Task Recovery

Submission-hardening version: v5-expanded

Terminal decision: KILL_ARCHIVE for ICLR main conference.

Paper 70 was rebuilt into a 49-page ICLR-style negative submission archive for language-free task recovery under physical corrections. The frozen protocol tests an explicit branch-aware recovery mechanism against strong non-oracle learned, filtering, retrieval, planning, and uncertainty baselines under nominal settings, ambiguous nonverbal corrections, hidden goal shifts, embodiment shifts, delayed or sparse corrections, misleading demonstrations, adversarial hint shifts, control loss, obstacle-induced corrections, near-symmetric goals, dropout bursts, combined stress, and combined extreme stress.

The result is negative. On hard splits, `branch_aware_recovery_v5` reaches 0.566 success, while the strongest non-oracle baseline, `random_forest_goal_classifier`, reaches 0.731. On combined and extreme stress, v5 reaches 0.410 while the random forest baseline reaches 0.618. At maximum stress, v5 reaches 0.194 while `conformal_risk_filter` reaches 0.319. The frozen ablation gate also fails because multiple component removals or classifier-only variants match or beat the full v5 method.

## Frozen Evidence

- Training examples: 1,800
- Main method-evaluation rows: 11,520
- Seed summary rows: 1,920
- Split-method metric rows: 240
- Pairwise comparison rows: 225
- Ablation rows: 1,536
- Stress-sweep rows: 2,880
- Negative-case rows: 8

## Reproduce The Frozen Run

```powershell
python src\run_experiment.py --seeds 8 --episodes 6 --ablation-episodes 4 --stress-episodes 3 --train-scenes 1800 --workers 4 --splits nominal ambiguous_nonverbal_correction hidden_goal_shift embodiment_shift combined_stress conflicting_corrections delayed_correction sparse_correction misleading_demonstration adversarial_hint_shift embodiment_control_loss obstacle_induced_correction near_symmetric_goals correction_dropout_burst combined_extreme_stress --ablation-splits combined_stress conflicting_corrections delayed_correction near_symmetric_goals --stress-splits combined_stress adversarial_hint_shift combined_extreme_stress --stress-levels 0.0 0.25 0.5 0.75 1.0 --results-dir results --figures-dir figures
```

## Rebuild And Validate PDF

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_submission_pdf.ps1
python scripts\validate_submission_artifacts.py
```

Canonical local PDF: `C:/Users/wangz/Downloads/70.pdf`

PDF pages: 49

PDF SHA256: `521B0D9A3D568D4FD33A77CF37606EFAE36466243ED9DC69930A6CD9781433E3`

The final PDF is intentionally kept in Downloads only. No visible Desktop PDF copy should be made.

## Public Repository

GitHub: https://github.com/Jason-Wang313/70_language_free_task_recovery

This repository archives the failed submission-ready evidence honestly rather than presenting the mechanism as ICLR-main ready.
