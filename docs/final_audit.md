# Final Audit

1. Chosen thesis: language-free task recovery explores recovering task intent from nonverbal physical corrections when language is absent or misleading.
2. ICLR-main decision: KILL_ARCHIVE.
3. Submission-hardening version: v4.
4. Evidence: real MuJoCo benchmark with 3,360 main eval rollouts, 420 ablation rollouts, 1,680 stress rollouts, learned baselines, branch-aware recovery, raw CSVs, and figures.
5. Terminal result: branch-aware recovery does not clear the strongest learned baseline. On combined stress, branch-aware recovery reaches 0.952 success versus 0.976 for `goal_classifier`, with paired success difference -0.024 +/- 0.047.
6. Stress result: at stress level 1.00, branch-aware recovery reaches 0.839 success versus 0.964 for `goal_classifier`.
7. Ablation result: the component story is not validated; removed-component variants match or exceed the full branch mechanism on the ablation grid.
8. Closest hostile prior work: see `docs/hostile_prior_work.md`, `docs/hostile_prior_work_100_cards.csv`, and `docs/hostile_reviewer_response.md`.
9. Reproducibility: `python src\run_experiment.py` regenerates metrics and figures.
10. Claim-validity status: main-conference claims killed; real negative evidence retained.
11. Exact Downloads PDF path: `C:/Users/wangz/Downloads/70.pdf`
12. GitHub URL: https://github.com/Jason-Wang313/70_language_free_task_recovery
13. Confirmation: no visible Desktop copy was requested or made.
14. 2026-06-15 continuation audit: source compilation, CSV integrity, result scale, PDF/BibTeX rebuild, Downloads-only artifact placement, and public GitHub target were rechecked. Decision remains KILL_ARCHIVE.
