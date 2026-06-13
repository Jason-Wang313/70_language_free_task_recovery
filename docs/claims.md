# Claims

- Mechanism claim tested: language-free task recovery should keep action-critical task hypotheses explicit until nonverbal physical corrections collapse the ambiguity.
- Evidence claim: the v4 runner evaluates this claim in MuJoCo with ambiguous demonstrations, correction-only supervision, hidden goal shifts, embodiment shift, learned baselines, ablations, and stress sweeps.
- Main result: `branch_aware_recovery` does not clear the strongest non-oracle baseline. On combined stress, branch-aware recovery reaches 0.952 success, while `goal_classifier` reaches 0.976.
- Stress result: at stress level 1.00, branch-aware recovery reaches 0.839 success, while `goal_classifier` reaches 0.964.
- Ablation result: the ablation suite does not validate the proposed mechanism; `branch_full` reaches 0.843 on its combined-stress ablation grid, and several removed-component variants match or exceed it.
- Scope claim: this is a real MuJoCo negative result, not a real-robot or public-benchmark submission.
- Unsupported claim explicitly avoided: no ICLR-main-ready robotics claim or state-of-the-art claim is made.
