# Experiment Rigor Checklist

## v4 Real-Evidence Rigor

- [x] Real MuJoCo dynamics benchmark.
- [x] Multiple task families: nominal, ambiguous nonverbal correction, hidden goal shift, embodiment shift, combined stress.
- [x] Seven random seeds.
- [x] 3,360 main eval rollouts.
- [x] 420 ablation rollouts.
- [x] 1,680 stress-sweep rollouts.
- [x] Learned baseline: supervised goal classifier trained from correction traces.
- [x] Retrieval baseline: correction-memory nearest-neighbor recovery.
- [x] Planning baselines: inverse reward fit, ensemble uncertainty planner, conformal risk filter.
- [x] Oracle upper bound.
- [x] Raw rollout CSVs.
- [x] Per-seed metrics with confidence intervals.
- [x] Pairwise statistics against branch-aware recovery.
- [x] Paper-specific figures.
- [x] Negative cases.

## Remaining ICLR Main Blockers

- [ ] Real-robot validation.
- [ ] External public benchmark comparison.
- [ ] Hardware correction interface.
- [ ] Manual exhaustive full-paper related-work synthesis.
- [ ] Mechanism clears the strongest learned baseline.

Decision: fail ICLR main empirical-rigor gate; archive as a real MuJoCo negative result.
