# Paper 70 Rebuild Plan: Language-Free Task Recovery

Date: 2026-06-13

## Goal

Rebuild Paper 70 into a real ICLR-main-target robotics submission candidate, or terminate it honestly as `STRONG_REVISE` / `KILL_ARCHIVE` if real evidence does not justify submission. The central question is whether a language-free, branch-aware task-recovery mechanism can infer and recover a user's intended task from physical corrections better than strong observed-action, uncertainty, memory, and supervised baselines.

## Core Claim To Test

When language is absent or misleading, robots should keep multiple task hypotheses alive until physical interaction evidence collapses the ambiguity. The proposed mechanism should improve closed-loop task recovery under ambiguous goals, wrong initial demonstrations, hidden task modes, and nonverbal corrections.

## High-Fidelity Benchmark

Build a MuJoCo tabletop manipulation benchmark with a planar end-effector or pusher that must complete one of several plausible tasks without language:

- Target-selection ambiguity: multiple objects/goals are compatible with the initial motion.
- Correction-only supervision: the robot receives corrective pushes, blocked motions, or redirected waypoints instead of text.
- Hidden mode shifts: the intended goal, obstacle constraint, or object affordance changes after the initial observation.
- Embodiment/control shift: actuator limits, friction, contact noise, or observation noise changes at evaluation.
- Combined stress: ambiguous intent plus contact disturbance plus dynamics shift.

The benchmark must produce real MuJoCo rollouts, not synthetic probability tables. Each rollout should log states, actions, contacts, correction events, task hypotheses, final success, recovery latency, intervention count, path cost, and safety/contact violations.

## Methods To Implement

- `observed_only_bc`: imitates the initial observed trajectory and ignores corrections except as new state observations.
- `goal_classifier`: supervised classifier over candidate task goals from state/action/correction traces.
- `inverse_rl_reward_fit`: fits a simple reward over candidate goals from corrected trajectories.
- `ensemble_uncertainty_planner`: keeps an ensemble over next-state/task predictions and probes high-uncertainty states.
- `memory_retrieval_recovery`: retrieves nearest prior correction episodes and replays the inferred recovery.
- `conformal_risk_filter`: abstains or probes when candidate risk is high.
- `branch_aware_recovery`: proposed method; maintains explicit candidate task branches, chooses diagnostic probes, collapses branches using physical correction likelihoods, and plans to the surviving goal.
- `oracle_goal`: upper bound with access to the true hidden task.

## Metrics

- Closed-loop task success.
- Recovery success after the first correction.
- Steps-to-recover / recovery latency.
- Number of required human corrections.
- Tail risk over worst-case task families.
- False recovery rate: confidently commits to the wrong task.
- Safety/contact violation rate.
- Calibration of branch confidence after correction.

## Experimental Rigor

- Use at least 5 random seeds; target 7 if runtime stays manageable.
- Use multiple task families and held-out combinations, not just random seeds of the same setup.
- Include mean, 95 percent confidence intervals, and paired comparisons against the strongest non-oracle baseline.
- Include ablations: no branch set, no diagnostic probe, no correction likelihood, no failure memory, no risk objective.
- Include stress sweeps over correction noise, dynamics shift, number of candidate goals, and misleading initial demonstrations.
- Save raw rollouts and per-seed metrics so every reported number is auditable.

## Submission Gate

The paper can only move above archive if `branch_aware_recovery` clears the best non-oracle baseline on the hardest combined split with a meaningful effect size, lower false recovery, and no hidden safety regression. If it only matches learned baselines, wins only against weak baselines, or depends on oracle-like assumptions, the terminal decision remains `KILL_ARCHIVE` or at best `STRONG_REVISE`.

## Deliverables

- Replace the synthetic script with a reproducible MuJoCo experiment runner.
- Generate raw rollout CSVs, metrics, pairwise statistics, ablations, stress sweep tables, and figures.
- Rewrite README, claims, reviewer attacks, novelty boundary, final audit, ICLR gate, and submission decision around actual evidence.
- Rewrite `paper/main.tex` as either a real negative-result paper or a submission-candidate manuscript.
- Compile `paper/main.pdf`, copy exactly to `C:/Users/wangz/Downloads/70.pdf`, and do not copy any PDF to Desktop.
- Commit and push the final Paper 70 repo, then update the shared root reports before moving to Paper 71.
