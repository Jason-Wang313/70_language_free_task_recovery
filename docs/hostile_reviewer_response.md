# Hostile Reviewer Response

Paper: 70 Language-Free Task Recovery

## Strongest Technical Threats

- Vision Language Action Models for Embodied Intelligence A Structured Taxonomy Critical Analysis and Future Research Directions (2026)
- VLS: Steering Pretrained Robot Policies via Vision-Language Models (2026)
- Red-Teaming Vision-Language-Action Models via Quality Diversity Prompt Generation for Robust Robot Policies (2026)
- Integrating Motion Planning in Vision Language Action Agents (2025)
- When Vision Overrides Language: Evaluating and Mitigating Counterfactual Failures in VLAs (2026)
- MoE-ACT: Scaling Multi-Task Bimanual Manipulation with Sparse Language-Conditioned Mixture-of-Experts Transformers (2026)
- Language-free graphical signage improves human performance and reduces anxiety when working collaboratively with robots (2018)
- PAD-Labeling of User and Embodied Agent Dialogues by a Large Language Model: Analysis of Negative Emotional Interaction Patterns (2025)

## ICLR Main Response

A hostile ICLR reviewer would still be correct to reject this as a main-conference submission, but for a better and more specific reason than v3. The paper now has real MuJoCo evidence and implemented baselines. That evidence shows that the proposed branch-aware mechanism does not beat the strongest learned goal-classifier baseline on combined stress, and it falls behind the classifier at maximum stress.

The 2026-06-15 continuation audit rechecked the exact numbers from the raw CSVs: on combined stress, `branch_aware_recovery` reaches 0.952 success while `goal_classifier` reaches 0.976, with branch-minus-classifier paired success difference -0.024 +/- 0.047. At stress level 1.00, `branch_aware_recovery` reaches 0.839 success while `goal_classifier` reaches 0.964. The ablation grid is also hostile to the claim: `branch_full` reaches 0.843 success while `branch_no_branch_set` and `branch_no_failure_memory` each reach 0.929.

## Honest Action

The paper is marked `KILL_ARCHIVE`. This avoids converting a real negative result into an overstated main-conference claim.

## What Would Be Needed To Revive

- A branch mechanism that beats learned correction classifiers on held-out physical correction tasks.
- Real robot or public benchmark validation.
- Lower false recovery under hidden goal shifts.
- A clean ablation story showing the branch set is necessary.
- Manual full-paper related-work audit.
