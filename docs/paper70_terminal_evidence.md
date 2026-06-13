# Paper 70 Terminal Evidence

Date: 2026-06-13

Terminal decision: KILL_ARCHIVE

## Experiment Scale

- Main eval rows: 3,360
- Ablation rows: 420
- Stress rows: 1,680
- Seeds: 0, 1, 2, 3, 4, 5, 6
- Eval episodes per seed/split: 12
- Training examples: 1,800

## Combined-Stress Result

| Method | Success | 95 CI | False Recovery | Corrections |
|---|---:|---:|---:|---:|
| oracle_goal | 1.000 | 0.000 | 0.500 | 0.000 |
| goal_classifier | 0.976 | 0.030 | 0.583 | 2.250 |
| branch_aware_recovery | 0.952 | 0.049 | 0.500 | 1.976 |
| memory_retrieval_recovery | 0.929 | 0.043 | 0.548 | 2.095 |
| conformal_risk_filter | 0.917 | 0.071 | 0.571 | 2.024 |
| inverse_reward_fit | 0.917 | 0.050 | 0.762 | 2.548 |
| ensemble_uncertainty_planner | 0.881 | 0.070 | 0.321 | 2.274 |
| observed_only_bc | 0.083 | 0.036 | 0.952 | 5.560 |

Paired branch-aware recovery versus goal classifier: -0.024 success difference with 0.047 95 CI.

## Stress-Level 1.00 Result

| Method | Success | 95 CI |
|---|---:|---:|
| oracle_goal | 1.000 | 0.000 |
| goal_classifier | 0.964 | 0.045 |
| conformal_risk_filter | 0.893 | 0.083 |
| branch_aware_recovery | 0.839 | 0.103 |
| ensemble_uncertainty_planner | 0.839 | 0.128 |

## Ablation Outcome

The ablation suite does not validate the proposed component story. On the ablation combined-stress grid, `branch_full` reaches 0.843 success while `branch_no_branch_set` and `branch_no_failure_memory` reach 0.929. This is inconsistent with the claim that the explicit branch set and memory are decisive.

## Terminal Rationale

The paper now has real MuJoCo evidence and strong implemented baselines. The evidence falsifies the ICLR-main mechanism claim: a simple learned classifier over nonverbal correction traces matches or beats the branch-aware mechanism. The paper is therefore archived as a negative result.
