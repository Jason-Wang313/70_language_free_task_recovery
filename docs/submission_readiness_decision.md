# Submission Readiness Decision

Decision: KILL_ARCHIVE

ICLR main-conference readiness: NO.

Reason: the v4 rebuild replaces the synthetic scaffold with real MuJoCo evidence, but the proposed mechanism fails the decisive baseline test. On combined stress, `branch_aware_recovery` reaches 0.952 success while `goal_classifier` reaches 0.976. At stress level 1.00, branch-aware recovery reaches 0.839 while the classifier reaches 0.964. The ablations do not rescue the mechanism.

Honest terminal action: archive/kill for ICLR main. Do not submit this paper to ICLR main in its current form.

Revival condition: the project would need a materially stronger mechanism that beats learned baselines on held-out physical correction tasks, plus real-robot or public-benchmark validation and a manual full-paper related-work audit.
