# Paper 70 Expanded Terminal Decision

Decision: KILL_ARCHIVE

Reason: v5 does not beat strongest non-oracle hard-split baseline random_forest_goal_classifier by 0.030 (v5=0.566, best=0.731); v5 does not beat strongest combined/extreme baseline random_forest_goal_classifier by 0.030 (v5=0.410, best=0.618); v5 loses maximum-stress gate to conformal_risk_filter (v5=0.194, best=0.319); ablation gate fails because branch_no_branch_set, branch_no_conformal_budget, branch_no_diagnostic_probe, branch_no_entropy_commit_penalty, branch_no_failure_memory, branch_no_late_correction_guard, branch_no_obstacle_disambiguation, branch_no_tail_risk_objective, branch_v4_replay, classifier_only_branch matches or beats full v5

Training rows: 1800
Main method-evaluation rows: 11520
Seed summary rows: 1920
Split-method metric rows: 240
Ablation rows: 1536
Stress rows: 2880

This decision is generated from frozen CSV artifacts, not hand-transcribed table values.

Final PDF: C:/Users/wangz/Downloads/70.pdf
PDF pages: 49
PDF SHA256: 521B0D9A3D568D4FD33A77CF37606EFAE36466243ED9DC69930A6CD9781433E3
Final QA: rendered-page visual inspection passed for title/citation styling, main figures, dense appendix tables, terminal decision split, and references. Validator passed for frozen counts, generated figures, TeX links, Downloads PDF placement, repo URL, and Desktop hygiene.
