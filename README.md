# 70 Language-Free Task Recovery

Submission-hardening version: v4

Terminal decision: KILL_ARCHIVE for ICLR main conference.

Paper 70 was rebuilt from the v3 synthetic scaffold into a real MuJoCo language-free task-recovery benchmark. The new runner evaluates nonverbal correction-based recovery under ambiguous demonstrations, hidden goal shifts, embodiment shift, and combined stress. It implements learned and planning baselines, branch-aware recovery, ablations, stress sweeps, raw rollout logs, and paper-specific figures.

The result is negative. On the hardest combined-stress split, `branch_aware_recovery` reaches 0.952 success, while the strongest non-oracle baseline, `goal_classifier`, reaches 0.976. At maximum stress, branch-aware recovery reaches 0.839 while the goal classifier reaches 0.964. The proposed branch mechanism does not clear strong learned baselines, and the ablations do not support a clean component story.

## Reproduce Real MuJoCo Evidence

```powershell
python src\run_experiment.py
```

The default full run uses seven seeds, 12 eval episodes per seed/split, 10 ablation episodes per seed, 8 stress episodes per seed/level, and 1,800 training examples.

Main outputs:

- `results/language_free_raw.csv`
- `results/metrics.csv`
- `results/pairwise_stats.csv`
- `results/ablation_metrics.csv`
- `results/stress_sweep.csv`
- `figures/language_free_success_by_split.png`
- `figures/language_free_false_recovery_by_split.png`
- `figures/language_free_stress_sweep.png`

## Rebuild PDF

```powershell
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

Canonical local PDF: `C:/Users/wangz/Downloads/70.pdf`

No visible Desktop PDF copy should be made.
