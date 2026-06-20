# Submission Readiness Decision

Decision: KILL_ARCHIVE

ICLR main-conference readiness: NO.

Reason: the v5-expanded rebuild creates real frozen evidence, but the proposed branch-aware mechanism fails the decisive gates. On hard splits, `branch_aware_recovery_v5` reaches 0.566 success while `random_forest_goal_classifier` reaches 0.731. On combined and extreme stress, v5 reaches 0.410 while the same baseline reaches 0.618. At maximum stress, v5 reaches 0.194 while `conformal_risk_filter` reaches 0.319. The ablation gate also fails because `branch_no_branch_set`, `branch_no_conformal_budget`, `branch_no_diagnostic_probe`, `branch_no_entropy_commit_penalty`, `branch_no_failure_memory`, `branch_no_late_correction_guard`, `branch_no_obstacle_disambiguation`, `branch_no_tail_risk_objective`, `branch_v4_replay`, and `classifier_only_branch` match or beat full v5.

Honest terminal action: archive/kill for ICLR main. Do not submit this paper to ICLR main in its current form.

Revival condition: the project would need a materially stronger mechanism that beats strong learned and safety-filtering baselines under the frozen stress families, plus real-robot or public-benchmark validation and a manual full-paper related-work audit.

Final artifact: `C:/Users/wangz/Downloads/70.pdf`, 49 pages, SHA256 `521B0D9A3D568D4FD33A77CF37606EFAE36466243ED9DC69930A6CD9781433E3`.
