from __future__ import annotations

import csv
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"
GENERATED = PAPER / "generated"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def label(value: str) -> str:
    return tex_escape(value.replace("_", " "))


def fmt(value: str, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except ValueError:
        return tex_escape(value)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def parse_summary() -> tuple[str, str]:
    text = (RESULTS / "summary.txt").read_text(encoding="utf-8")
    decision = re.search(r"Terminal decision: (.+)", text)
    reason = re.search(r"Terminal reason: (.+)", text)
    return (
        decision.group(1).strip() if decision else "UNKNOWN",
        reason.group(1).strip() if reason else "No terminal reason found.",
    )


def count_rows(name: str) -> int:
    return len(read_csv(RESULTS / name))


def row_lookup(rows: list[dict[str, str]], **criteria: str) -> dict[str, str]:
    for row in rows:
        if all(row.get(key) == value for key, value in criteria.items()):
            return row
    raise KeyError(criteria)


def top_methods_table(aggregate: list[dict[str, str]]) -> str:
    rows = [row for row in aggregate if row["group"] == "hard_splits"]
    rows = sorted(rows, key=lambda row: float(row["success"]), reverse=True)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Hard-split aggregate results. Higher success is better; lower false recovery and correction burden are better.}",
        r"\label{tab:hard-aggregate}",
        r"\small",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & Success & False rec. & Corrections & Diagnostics \\",
        r"\midrule",
    ]
    for row in rows[:10]:
        lines.append(
            f"{label(row['method'])} & {fmt(row['success'])} & {fmt(row['false_recovery'])} & "
            f"{fmt(row['corrections'])} & {fmt(row['diagnostic_steps'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def selected_split_table(metrics: list[dict[str, str]], split: str) -> str:
    wanted = [
        "random_forest_goal_classifier",
        "hgb_goal_classifier",
        "conformal_risk_filter",
        "particle_belief_planner",
        "mpc_inferred_goal",
        "branch_aware_recovery_v4",
        "branch_aware_recovery_v5",
        "oracle_goal",
    ]
    rows = [row for row in metrics if row["split"] == split and row["method"] in wanted]
    rows = sorted(rows, key=lambda row: float(row["mean_success_rate"]), reverse=True)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Selected methods on {label(split)}.}}",
        r"\label{tab:selected-split}",
        r"\small",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & Success & False rec. & Corrections & Goal acc. \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{label(row['method'])} & {fmt(row['mean_success_rate'])} & {fmt(row['mean_false_recovery_rate'])} & "
            f"{fmt(row['mean_mean_corrections'])} & {fmt(row['mean_goal_accuracy_rate'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def fixed_risk_table(rows: list[dict[str, str]]) -> str:
    rows = [row for row in rows if row["budget"] == "0.10"]
    rows = sorted(rows, key=lambda row: float(row["success_at_budget"]), reverse=True)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Fixed-risk operating points at a 10 percent false-recovery budget on hard splits.}",
        r"\label{tab:fixed-risk}",
        r"\small",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & Success & Coverage & False rec. & Threshold \\",
        r"\midrule",
    ]
    for row in rows[:10]:
        lines.append(
            f"{label(row['method'])} & {fmt(row['success_at_budget'])} & {fmt(row['coverage'])} & "
            f"{fmt(row['false_recovery'])} & {fmt(row['threshold'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def ablation_table(rows: list[dict[str, str]]) -> str:
    rows = sorted(rows, key=lambda row: float(row["success"]), reverse=True)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Branch-aware recovery v5 ablations aggregated over frozen ablation splits.}",
        r"\label{tab:ablation}",
        r"\small",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Ablation & Success & False rec. & Corrections & Diagnostics \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{label(row['method'])} & {fmt(row['success'])} & {fmt(row['false_recovery'])} & "
            f"{fmt(row['corrections'])} & {fmt(row['diagnostic_steps'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def stress_table(rows: list[dict[str, str]]) -> str:
    chosen = {"branch_aware_recovery_v5", "random_forest_goal_classifier", "hgb_goal_classifier", "conformal_risk_filter", "oracle_goal"}
    rows = [row for row in rows if row["method"] in chosen and row["split"] == "combined_extreme_stress"]
    rows = sorted(rows, key=lambda row: (float(row["stress_level"]), row["method"]))
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Combined-extreme stress sweep.}",
        r"\label{tab:stress}",
        r"\small",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & Level & Success & False rec. & Corrections \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{label(row['method'])} & {fmt(row['stress_level'], 2)} & {fmt(row['mean_success_rate'])} & "
            f"{fmt(row['mean_false_recovery_rate'])} & {fmt(row['mean_mean_corrections'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def negative_cases_table(rows: list[dict[str, str]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Representative frozen negative cases for branch-aware recovery v5.}",
        r"\label{tab:negative-cases}",
        r"\scriptsize",
        r"\begin{tabular}{llllrrrr}",
        r"\toprule",
        r"Case & Split & Seed & Ep. & True & Hint & Commit & Conf. \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['case']} & {label(row['split'])} & {row['seed']} & {row['episode']} & {row['true_goal']} & "
            f"{row['hint_goal']} & {row['committed_goal']} & {fmt(row['final_confidence'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def longtable(rows: list[dict[str, str]], columns: list[tuple[str, str]], caption: str, label_name: str) -> str:
    colspec = "@{}" + " ".join(spec for _, spec in columns) + "@{}"
    header = " & ".join(tex_escape(name) for name, _ in columns) + r" \\"
    lines = [
        r"\begingroup",
        r"\tiny",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\renewcommand{\arraystretch}{0.92}",
        rf"\begin{{longtable}}{{{colspec}}}",
        rf"\caption{{{tex_escape(caption)}}}\label{{{label_name}}}\\",
        r"\toprule",
        header,
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        header,
        r"\midrule",
        r"\endhead",
    ]
    for row in rows:
        vals = []
        for name, _ in columns:
            value = row.get(name, "")
            vals.append(label(value) if name in {"method", "split", "baseline", "reference"} else fmt(value))
        lines.append(" & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{longtable}", r"\endgroup", ""]
    return "\n".join(lines)


def render() -> None:
    GENERATED.mkdir(parents=True, exist_ok=True)
    decision, reason = parse_summary()
    metrics = read_csv(RESULTS / "metrics.csv")
    aggregate = read_csv(RESULTS / "aggregate_metrics.csv")
    fixed = read_csv(RESULTS / "fixed_risk_metrics.csv")
    ablation = read_csv(RESULTS / "ablation_aggregate_metrics.csv")
    stress = read_csv(RESULTS / "stress_sweep.csv")
    negative = read_csv(RESULTS / "negative_cases.csv")
    seed = read_csv(RESULTS / "raw_seed_metrics.csv")
    pairwise = read_csv(RESULTS / "pairwise_stats.csv")

    hard_branch = row_lookup(aggregate, group="hard_splits", method="branch_aware_recovery_v5")
    best_hard = max(
        [row for row in aggregate if row["group"] == "hard_splits" and row["method"] not in {"branch_aware_recovery_v5", "oracle_goal"}],
        key=lambda row: float(row["success"]),
    )
    combined_branch = row_lookup(aggregate, group="combined_and_extreme", method="branch_aware_recovery_v5")
    best_combined = max(
        [row for row in aggregate if row["group"] == "combined_and_extreme" and row["method"] not in {"branch_aware_recovery_v5", "oracle_goal"}],
        key=lambda row: float(row["success"]),
    )
    fixed_branch = row_lookup(fixed, budget="0.10", method="branch_aware_recovery_v5")
    best_fixed = max(
        [row for row in fixed if row["budget"] == "0.10" and row["method"] not in {"branch_aware_recovery_v5", "oracle_goal"}],
        key=lambda row: float(row["success_at_budget"]),
    )

    macros = rf"""
\newcommand{{\PaperDecision}}{{{tex_escape(decision)}}}
\newcommand{{\PaperReason}}{{{tex_escape(reason)}}}
\newcommand{{\MainRows}}{{{count_rows('language_free_raw.csv'):,}}}
\newcommand{{\SeedRows}}{{{count_rows('raw_seed_metrics.csv'):,}}}
\newcommand{{\MetricRows}}{{{count_rows('metrics.csv'):,}}}
\newcommand{{\PairwiseRows}}{{{count_rows('pairwise_stats.csv'):,}}}
\newcommand{{\AblationRows}}{{{count_rows('language_free_ablation_raw.csv'):,}}}
\newcommand{{\StressRows}}{{{count_rows('stress_sweep_raw.csv'):,}}}
\newcommand{{\BranchHardSuccess}}{{{fmt(hard_branch['success'])}}}
\newcommand{{\BestHardMethod}}{{{label(best_hard['method'])}}}
\newcommand{{\BestHardSuccess}}{{{fmt(best_hard['success'])}}}
\newcommand{{\BranchCombinedSuccess}}{{{fmt(combined_branch['success'])}}}
\newcommand{{\BestCombinedMethod}}{{{label(best_combined['method'])}}}
\newcommand{{\BestCombinedSuccess}}{{{fmt(best_combined['success'])}}}
\newcommand{{\BranchFixedRiskSuccess}}{{{fmt(fixed_branch['success_at_budget'])}}}
\newcommand{{\BestFixedRiskMethod}}{{{label(best_fixed['method'])}}}
\newcommand{{\BestFixedRiskSuccess}}{{{fmt(best_fixed['success_at_budget'])}}}
""".strip()
    write(GENERATED / "result_macros.tex", macros + "\n")
    write(GENERATED / "aggregate_metrics_table.tex", top_methods_table(aggregate))
    write(GENERATED / "selected_split_table.tex", selected_split_table(metrics, "combined_extreme_stress"))
    write(GENERATED / "fixed_risk_table.tex", fixed_risk_table(fixed))
    write(GENERATED / "ablation_table.tex", ablation_table(ablation))
    write(GENERATED / "stress_table.tex", stress_table(stress))
    write(GENERATED / "negative_cases_table.tex", negative_cases_table(negative))

    write(
        GENERATED / "full_metrics_longtable.tex",
        longtable(
            metrics,
            [
                ("method", r"p{0.21\linewidth}"),
                ("split", r"p{0.17\linewidth}"),
                ("mean_success_rate", "r"),
                ("mean_false_recovery_rate", "r"),
                ("mean_mean_corrections", "r"),
                ("mean_goal_accuracy_rate", "r"),
            ],
            "Full split-method metrics.",
            "tab:full-metrics",
        ),
    )
    write(
        GENERATED / "full_aggregate_longtable.tex",
        longtable(
            aggregate,
            [
                ("group", r"p{0.17\linewidth}"),
                ("method", r"p{0.18\linewidth}"),
                ("success", "r"),
                ("false_recovery", "r"),
                ("corrections", "r"),
                ("diagnostic_steps", "r"),
            ],
            "Full aggregate metrics.",
            "tab:full-aggregate",
        ),
    )
    write(
        GENERATED / "all_seed_metrics_longtable.tex",
        longtable(
            seed,
            [
                ("method", r"p{0.14\linewidth}"),
                ("split", r"p{0.14\linewidth}"),
                ("seed", "r"),
                ("success_rate", "r"),
                ("false_recovery_rate", "r"),
                ("mean_corrections", "r"),
                ("mean_diagnostic_steps", "r"),
                ("goal_accuracy_rate", "r"),
            ],
            "All seed-level metrics.",
            "tab:all-seeds",
        ),
    )
    write(
        GENERATED / "full_pairwise_longtable.tex",
        longtable(
            pairwise,
            [
                ("split", r"p{0.18\linewidth}"),
                ("baseline", r"p{0.18\linewidth}"),
                ("mean_success_diff", "r"),
                ("ci95_success_diff", "r"),
                ("t_stat", "r"),
                ("p_value", "r"),
            ],
            "Full paired seed differences versus branch-aware recovery v5.",
            "tab:full-pairwise",
        ),
    )
    write(
        GENERATED / "full_ablation_longtable.tex",
        longtable(
            read_csv(RESULTS / "ablation_metrics.csv"),
            [
                ("method", r"p{0.18\linewidth}"),
                ("split", r"p{0.16\linewidth}"),
                ("mean_success_rate", "r"),
                ("mean_false_recovery_rate", "r"),
                ("mean_mean_corrections", "r"),
                ("mean_mean_diagnostic_steps", "r"),
            ],
            "Full ablation metrics.",
            "tab:full-ablation",
        ),
    )
    write(
        GENERATED / "full_stress_longtable.tex",
        longtable(
            stress,
            [
                ("method", r"p{0.17\linewidth}"),
                ("split", r"p{0.16\linewidth}"),
                ("stress_level", "r"),
                ("mean_success_rate", "r"),
                ("mean_false_recovery_rate", "r"),
                ("mean_mean_corrections", "r"),
            ],
            "Full stress sweep metrics.",
            "tab:full-stress",
        ),
    )

    terminal = f"""# Paper 70 Expanded Terminal Decision

Decision: {decision}

Reason: {reason}

Training rows: {count_rows('training_recovery_examples.csv')}
Main method-evaluation rows: {count_rows('language_free_raw.csv')}
Seed summary rows: {count_rows('raw_seed_metrics.csv')}
Split-method metric rows: {count_rows('metrics.csv')}
Ablation rows: {count_rows('language_free_ablation_raw.csv')}
Stress rows: {count_rows('stress_sweep_raw.csv')}

This decision is generated from frozen CSV artifacts, not hand-transcribed table values.
"""
    write(ROOT / "docs" / "paper70_expanded_terminal_decision_20260621.md", terminal)


if __name__ == "__main__":
    render()
