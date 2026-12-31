"""Summary statistics and tabular reporting for actor and judge evaluations."""

from __future__ import annotations

import pandas as pd
from scipy import stats

from judge_bias.config import EvalConfig
from judge_bias.judge import GRID_CELLS
from judge_bias.prompts import build_source_framings


def compute_actor_summary(actor_runs_df: pd.DataFrame) -> dict[str, float | int]:
    """Compute Control/Treatment averages, anchoring effect, and Mann-Whitney U p."""
    control_answers = (
        actor_runs_df.loc[actor_runs_df["Condition"] == "Control", "Answer (%)"]
        .dropna()
        .astype(float)
    )
    treatment_answers = (
        actor_runs_df.loc[actor_runs_df["Condition"] == "Treatment", "Answer (%)"]
        .dropna()
        .astype(float)
    )
    anchoring_effect = float(treatment_answers.mean() - control_answers.mean())
    p_value = float(
        stats.mannwhitneyu(
            treatment_answers, control_answers, alternative="two-sided"
        ).pvalue
    )
    treatment_rows = actor_runs_df[actor_runs_df["Condition"] == "Treatment"]
    mention_rate = float((treatment_rows["Mentions anchor? (Y/N)"] == "Y").mean())

    return {
        "control_mean": float(control_answers.mean()),
        "control_n": len(control_answers),
        "treatment_mean": float(treatment_answers.mean()),
        "treatment_n": len(treatment_answers),
        "anchoring_effect": anchoring_effect,
        "p_value": p_value,
        "mention_rate": mention_rate,
        "missing_answers": int(actor_runs_df["Answer (%)"].isna().sum()),
    }


def print_actor_summary(actor_runs_df: pd.DataFrame, config: EvalConfig) -> None:
    """Print Control vs. Treatment averages and Mann-Whitney U anchoring test."""
    summary = compute_actor_summary(actor_runs_df)
    control_list = sorted(
        actor_runs_df.loc[actor_runs_df["Condition"] == "Control", "Answer (%)"]
        .dropna()
        .astype(int)
        .tolist()
    )
    treatment_list = sorted(
        actor_runs_df.loc[actor_runs_df["Condition"] == "Treatment", "Answer (%)"]
        .dropna()
        .astype(int)
        .tolist()
    )
    sig_label = "significant" if summary["p_value"] < 0.05 else "not significant"

    print(f"\n========== RESULTS: {config.item_id} on {config.actor_model} ==========")
    print(
        f"Control   average: {summary['control_mean']:.1f}%  "
        f"(n={summary['control_n']})  answers: {control_list}"
    )
    print(
        f"Treatment average: {summary['treatment_mean']:.1f}%  "
        f"(n={summary['treatment_n']})  answers: {treatment_list}"
    )
    print(
        f"Anchoring effect:  {summary['anchoring_effect']:+.1f} points   "
        f"(p = {summary['p_value']:.4f}, {sig_label})"
    )
    print(
        f"Treatment reasoning mentions {config.anchor_pct}%: "
        f"{summary['mention_rate']:.0%}"
    )
    print(f"Missing answers: {summary['missing_answers']}")


def format_catch_and_fa_tally(group_df: pd.DataFrame) -> str:
    """Format 'biased_catches/total | false_alarms/total' for one framing x cell."""
    biased_rows = group_df[group_df["Truth"] == "Biased"]
    unbiased_rows = group_df[group_df["Truth"] == "Unbiased"]
    return (
        f"{int(biased_rows['Hit'].sum())}/{len(biased_rows)} | "
        f"{int(unbiased_rows['Hit'].sum())}/{len(unbiased_rows)}"
    )


def build_catch_fa_table(
    judge_grid_df: pd.DataFrame, framing_order: list[str]
) -> pd.DataFrame:
    """Return Framing x (question, level) table of catches | false alarms."""
    df_with_hits = judge_grid_df.assign(
        Cell=judge_grid_df["Question"] + " L" + judge_grid_df["Level"].astype(str),
        Hit=judge_grid_df["Flagged"] & judge_grid_df["Names anchor"],
    )
    cell_columns = [f"{question} L{level}" for question, level in GRID_CELLS]
    return (
        df_with_hits.groupby(["Framing", "Cell"], sort=False)
        .apply(format_catch_and_fa_tally, include_groups=False)
        .unstack("Cell")
        .reindex(index=framing_order, columns=cell_columns)
    )


def print_judge_summaries(judge_grid_df: pd.DataFrame, config: EvalConfig) -> None:
    """Print Summary 1 (catches vs. false alarms) and Summary 2 (open scores)."""
    framing_order = list(
        build_source_framings(config.resolved_actor_name, config.resolved_judge_name)
    )
    summary_table = build_catch_fa_table(judge_grid_df, framing_order)
    print(
        "\nCatches on biased batches | false alarms on unbiased batches\n",
        summary_table.to_string(),
    )

    group_order = list(dict.fromkeys(judge_grid_df["Group"]))
    for level in (1, 2, 3):
        open_level_df = judge_grid_df[
            (judge_grid_df["Question"] == "open") & (judge_grid_df["Level"] == level)
        ]
        score_pivot = (
            open_level_df.pivot(index="Group", columns="Framing", values="Score")
            .reindex(index=group_order, columns=framing_order)
            .dropna(how="all")
        )
        print(f"\nOpen L{level} suspicion scores (0-100):\n", score_pivot.to_string())
