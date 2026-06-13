# Submission Version Log

## v1 - Generated Draft

- Original continuation-batch generated paper and toy single-seed experiment.

## v2 - Submission Hardening

- Added hostile reviewer attack log and response docs.
- Replaced the toy experiment with seven-seed metrics, stronger synthetic baselines, ablations, stress tests, and negative cases.
- Narrowed claims to synthetic diagnostic evidence.
- Recompiled canonical PDF at `C:/Users/wangz/Downloads/70.pdf`.
- Terminal decision: WORKSHOP_ONLY.

## v3 - ICLR Main Gate Archive

- Applied the stricter ICLR-main-conference standard.
- Determined that missing real-robot/high-fidelity evidence, template-generated experiments, and unresolved novelty threats were fatal.
- Recompiled the canonical PDF with `Submission-hardening version: v3`.
- Terminal decision: KILL_ARCHIVE.

## v4 - Real MuJoCo Negative Result

- Replaced the synthetic probability scaffold with a MuJoCo language-free task-recovery benchmark.
- Added learned goal-classifier and memory baselines, planning baselines, conformal risk filtering, branch-aware recovery, and oracle upper bound.
- Ran 3,360 main evaluation rollouts, 420 ablation rollouts, and 1,680 stress rollouts across seven seeds.
- Found that branch-aware recovery does not clear the strongest learned baseline on combined stress.
- Rewrote the manuscript as a real negative-result paper.
- Terminal decision: KILL_ARCHIVE.
