# Novelty Boundary Map

## Crowded Territory

- Generic task inference from demonstrations or corrections.
- Uncertainty-aware planning.
- Classifier-based goal inference.
- Retrieval from prior correction episodes.
- Conformal abstention or risk filtering.
- Vision-language-action robustness without a new embodied evidence source.

## Claimed Boundary Tested

Language-free task recovery keeps multiple task hypotheses explicit until physical correction evidence collapses the branch set.

## v4 Evidence Outcome

The boundary is not strong enough. In MuJoCo combined stress, the explicit branch mechanism reaches 0.952 success, while the supervised goal classifier reaches 0.976. At maximum stress, branch-aware recovery reaches 0.839 while the goal classifier reaches 0.964. The ablation grid also fails to show that the full branch mechanism is necessary.

## What Falsified The Claim

Observed correction features plus a simple learned goal classifier match or beat the explicit branch mechanism on the hardest evaluation setting. The branch object therefore does not currently justify an ICLR-main novelty claim.
