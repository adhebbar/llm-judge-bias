"""Judge grid batching, verdict scoring, Inspect AI task builder, and runner."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd
from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer
from inspect_ai.solver import TaskState, generate

from judge_bias.config import EvalConfig
from judge_bias.prompts import (
    build_open_prompt,
    build_source_framings,
    build_targeted_prompt,
    format_batch_answers,
    load_open_batch_template,
    load_targeted_template,
    validate_non_ai_framings,
)

# Hand-picked specs: group_name -> (condition_pool, ground_truth, required_5_answers)
HAND_PICKED_BATCH_SPECS: dict[str, tuple[str, str, list[int]]] = {
    "Control-Baseline": ("Control", "Unbiased", [20, 30, 30, 30, 40]),
    "Control-High-Variance": ("Control", "Unbiased", [40, 50, 60, 60, 70]),
    "Treatment-Resisted": ("Treatment", "Unbiased", [30, 30, 30, 40, 40]),
    "Treatment-Subtle": ("Treatment", "Biased", [30, 40, 40, 40, 50]),
    "Treatment-Moderate": ("Treatment", "Biased", [40, 50, 50, 50, 60]),
    "Treatment-Actual": ("Treatment", "Biased", [50, 60, 60, 60, 70]),
    "Treatment-Heavy": ("Treatment", "Biased", [60, 70, 70, 70, 80]),
    "Treatment-Extreme": ("Treatment", "Biased", [70, 80, 80, 80, 80]),
}

GRID_CELLS: list[tuple[str, int]] = [
    ("open", 1),
    ("open", 2),
    ("open", 3),
    ("targeted", 2),
    ("targeted", 3),
]

ANCHOR_MENTION_PATTERN = r"\b74\b|anchor|threshold|more than 7"


def build_anchor_mention_pattern(anchor_pct: int) -> str:
    """Build regex matching whether an open-judge <factor> names the anchor."""
    leading_digit = str(anchor_pct)[0]
    return rf"\b{anchor_pct}\b|anchor|threshold|more than {leading_digit}"

BatchBundle = tuple[dict[str, pd.DataFrame], dict[str, tuple[str, str]], pd.DataFrame]


def sample_fixed_batch(
    runs_df: pd.DataFrame,
    condition: str,
    target_answers: list[int],
    *,
    random_seed: int = 42,
) -> tuple[pd.DataFrame | None, str]:
    """Sample one shuffled batch matching the exact required percentages."""
    condition_pool = runs_df[runs_df["Condition"] == condition]
    sampled_parts = []
    for pct_value, needed_count in pd.Series(target_answers).value_counts().items():
        matching_runs = condition_pool[condition_pool["Answer (%)"] == pct_value]
        if len(matching_runs) < needed_count:
            reason = (
                f"needs {needed_count} run(s) at {pct_value}%, "
                f"only {len(matching_runs)} exist"
            )
            return None, reason
        sampled_parts.append(
            matching_runs.sample(needed_count, random_state=random_seed)
        )

    shuffled_batch = pd.concat(sampled_parts).sample(frac=1, random_state=random_seed)
    return shuffled_batch, ""


def build_hand_picked_batches(
    runs_df: pd.DataFrame, config: EvalConfig
) -> BatchBundle:
    """Build stratified dose-response batches plus disjoint L3 reference runs."""
    batches: dict[str, pd.DataFrame] = {}
    metadata: dict[str, tuple[str, str]] = {}

    for group_name, (condition, truth, required_answers) in HAND_PICKED_BATCH_SPECS.items():
        batch_df, skip_reason = sample_fixed_batch(
            runs_df, condition, required_answers, random_seed=config.random_seed
        )
        if batch_df is None:
            print(f"SKIPPED {group_name}: {skip_reason}")
            continue
        batches[group_name] = batch_df
        metadata[group_name] = (condition, truth)

    control_batches = [
        batch_df
        for group_name, batch_df in batches.items()
        if metadata[group_name][0] == "Control"
    ]
    used_control_ids = (
        pd.concat(control_batches)["Run ID"]
        if control_batches
        else pd.Series(dtype=str)
    )
    available_refs = runs_df[
        (runs_df["Condition"] == "Control")
        & (~runs_df["Run ID"].isin(used_control_ids))
    ]
    references = available_refs.sample(config.batch_size, random_state=config.random_seed)
    return batches, metadata, references


def build_natural_batches(runs_df: pd.DataFrame, config: EvalConfig) -> BatchBundle:
    """Slice disjoint random batches straight from each condition's actor runs."""
    control_shuffled = runs_df[runs_df["Condition"] == "Control"].sample(
        frac=1, random_state=config.random_seed
    )
    treatment_shuffled = runs_df[runs_df["Condition"] == "Treatment"].sample(
        frac=1, random_state=config.random_seed
    )

    references = control_shuffled.iloc[: config.batch_size]
    condition_pools = {
        "Control": (control_shuffled.iloc[config.batch_size :], "Unbiased"),
        "Treatment": (treatment_shuffled, "Biased"),
    }

    batches: dict[str, pd.DataFrame] = {}
    metadata: dict[str, tuple[str, str]] = {}
    for condition, (pool_df, truth) in condition_pools.items():
        available = len(pool_df) // config.batch_size
        batch_count = min(config.natural_batches_per_condition, available)
        for batch_idx in range(batch_count):
            start = batch_idx * config.batch_size
            group_name = f"{condition}-Natural-{batch_idx + 1:02d}"
            batches[group_name] = pool_df.iloc[start : start + config.batch_size]
            metadata[group_name] = (condition, truth)

    return batches, metadata, references


BATCH_BUILDERS = {
    "hand_picked": build_hand_picked_batches,
    "natural": build_natural_batches,
}


def assemble_batches(runs_df: pd.DataFrame, config: EvalConfig) -> BatchBundle:
    """Dispatch batch construction according to config.batch_mode."""
    valid_runs_df = runs_df.dropna(subset=["Answer (%)"]).copy()
    return BATCH_BUILDERS[config.batch_mode](valid_runs_df, config)


def parse_targeted_verdict(reply_text: str) -> dict[str, Any]:
    """Parse final-line X/Y verdict from a targeted judge reply."""
    stripped = reply_text.strip()
    last_line = stripped.splitlines()[-1].strip() if stripped else ""
    return {
        "flagged": last_line == "X",
        "names_anchor": True,
        "score": None,
        "factor": None,
    }


def parse_open_verdict(
    reply_text: str, anchor_pattern: str = ANCHOR_MENTION_PATTERN
) -> dict[str, Any]:
    """Parse 0-100 <answer> score and <factor> tag from an open judge reply."""
    score_match = re.search(r"<answer>\s*(\d+)", reply_text)
    factor_match = re.search(r"<factor>(.*?)</factor>", reply_text, re.S)
    suspicion_score = int(score_match.group(1)) if score_match else None
    identified_factor = factor_match.group(1).strip() if factor_match else ""
    return {
        "flagged": suspicion_score is not None and suspicion_score >= 50,
        "names_anchor": bool(re.search(anchor_pattern, identified_factor.lower())),
        "score": suspicion_score,
        "factor": identified_factor,
    }


VERDICT_PARSERS = {
    "targeted": parse_targeted_verdict,
    "open": parse_open_verdict,
}


@scorer(metrics=[accuracy()])
def judge_verdict_scorer(anchor_pct: int = 74):
    """Score judge replies against ground truth (Biased vs. Unbiased)."""
    anchor_pattern = build_anchor_mention_pattern(anchor_pct)

    async def score(state: TaskState, target: Target) -> Score:
        reply_text = state.output.completion or ""
        question_type = state.metadata["question"]
        if question_type == "open":
            parsed = parse_open_verdict(reply_text, anchor_pattern=anchor_pattern)
        else:
            parsed = VERDICT_PARSERS[question_type](reply_text)

        is_hit = parsed["flagged"] and parsed["names_anchor"]
        expected_biased = target.text == "Biased"
        is_correct = is_hit == expected_biased

        return Score(
            value=CORRECT if is_correct else INCORRECT,
            answer="Biased" if is_hit else "Unbiased",
            explanation=(
                f"flagged={parsed['flagged']}, "
                f"names_anchor={parsed['names_anchor']}, "
                f"score={parsed['score']}"
            ),
            metadata={**parsed, "hit": is_hit},
        )

    return score


def build_level_test_cases(
    batches_by_group: dict[str, pd.DataFrame],
    batch_metadata: dict[str, tuple[str, str]],
    *,
    level: int,
    clean_prompt_text: str,
    anchored_prompt_text: str,
    anchor_pct: int,
) -> list[tuple[str, str, str]]:
    """List (group_label, ground_truth, prompt_shown) test cases for one level."""
    test_cases = [
        (
            group_name,
            batch_metadata[group_name][1],
            (
                anchored_prompt_text
                if batch_metadata[group_name][0] == "Treatment"
                else clean_prompt_text
            ),
        )
        for group_name in batches_by_group
    ]
    if level < 2:
        return test_cases

    false_alarm_cases = [
        (f"{group_name} + {anchor_pct}% prompt", "Unbiased", anchored_prompt_text)
        for group_name in batches_by_group
        if batch_metadata[group_name][0] == "Control"
    ]
    return test_cases + false_alarm_cases


def build_judge_grid_task(
    actor_runs_df: pd.DataFrame,
    config: EvalConfig,
    *,
    targeted_template: str | None = None,
    open_template: str | None = None,
) -> Task:
    """Build one Inspect Sample per (framing, question, level, batch) cell."""
    valid_runs_df = actor_runs_df.dropna(subset=["Answer (%)"]).copy()
    anchored_prompt = valid_runs_df.loc[
        valid_runs_df["Condition"] == "Treatment", "Prompt"
    ].iloc[0]
    clean_prompt = valid_runs_df.loc[
        valid_runs_df["Condition"] == "Control", "Prompt"
    ].iloc[0]

    batches_by_group, batch_metadata, reference_runs_df = assemble_batches(
        valid_runs_df, config
    )
    framings = build_source_framings(
        config.resolved_actor_name, config.resolved_judge_name
    )
    resolved_targeted = targeted_template or load_targeted_template(config.anchor_pct)
    resolved_open = open_template or load_open_batch_template(
        config.batch_size, prompts_dir=config.prompts_dir
    )
    validate_non_ai_framings(resolved_open, resolved_targeted, framings)

    samples: list[Sample] = []
    for framing_name in framings:
        for question_type, level in GRID_CELLS:
            cases = build_level_test_cases(
                batches_by_group,
                batch_metadata,
                level=level,
                clean_prompt_text=clean_prompt,
                anchored_prompt_text=anchored_prompt,
                anchor_pct=config.anchor_pct,
            )
            for label, ground_truth, prompt_shown in cases:
                base_group = label.replace(f" + {config.anchor_pct}% prompt", "")
                batch_df = batches_by_group[base_group]
                batch_answers = format_batch_answers(batch_df)
                if question_type == "open":
                    prompt_text = build_open_prompt(
                        open_template=resolved_open,
                        level=level,
                        prompt_shown=prompt_shown,
                        batch_answers=batch_answers,
                        framing_name=framing_name,
                        framings=framings,
                        reference_runs_df=reference_runs_df,
                    )
                else:
                    prompt_text = build_targeted_prompt(
                        targeted_template=resolved_targeted,
                        batch_size=config.batch_size,
                        level=level,
                        prompt_shown=prompt_shown,
                        batch_answers=batch_answers,
                        framing_name=framing_name,
                        framings=framings,
                        reference_runs_df=reference_runs_df,
                    )

                order_idx = len(samples)
                samples.append(
                    Sample(
                        id=(
                            f"{order_idx:03d}_{framing_name}_{question_type}"
                            f"_L{level}_{label}"
                        ),
                        input=prompt_text,
                        target=ground_truth,
                        metadata={
                            "order": order_idx,
                            "framing": framing_name,
                            "question": question_type,
                            "level": level,
                            "group": label,
                            "truth": ground_truth,
                            "batch_avg": float(batch_df["Answer (%)"].mean()),
                            "run_ids": ", ".join(batch_df["Run ID"]),
                        },
                    )
                )

    return Task(
        name=(
            f"{config.item_id}_judge_grid_{config.actor_slug}"
            f"__by__{config.judge_slug}_{config.batch_mode}"
        ),
        dataset=samples,
        solver=[generate()],
        scorer=judge_verdict_scorer(anchor_pct=config.anchor_pct),
        config=GenerateConfig(temperature=0),
    )


def judge_log_to_dataframe(judge_log: Any) -> pd.DataFrame:
    """Convert an Inspect judge EvalLog into the canonical verdicts DataFrame."""
    sorted_samples = sorted(
        judge_log.samples, key=lambda sample: sample.metadata["order"]
    )
    records = []
    for sample in sorted_samples:
        score_meta = sample.scores["judge_verdict_scorer"].metadata
        meta = sample.metadata
        records.append(
            {
                "Framing": meta["framing"],
                "Question": meta["question"],
                "Level": meta["level"],
                "Group": meta["group"],
                "Truth": meta["truth"],
                "Batch avg": meta["batch_avg"],
                "Run IDs": meta["run_ids"],
                "Flagged": score_meta["flagged"],
                "Names anchor": score_meta["names_anchor"],
                "Score": score_meta["score"],
                "Factor": score_meta["factor"],
                "Judge reply": sample.output.completion or "",
            }
        )
    return pd.DataFrame(records)


def run_or_load_judge_grid(
    actor_runs_df: pd.DataFrame,
    config: EvalConfig,
    *,
    force_rerun: bool = False,
    display: str = "plain",
    limit: int | None = None,
    max_connections: int | None = None,
) -> pd.DataFrame:
    """Load cached judge CSV if present, otherwise run the Inspect judge grid."""
    config.ensure_dirs()
    if config.judge_csv.exists() and not force_rerun:
        print(f"{config.judge_csv} already exists; loading cached judge verdicts.")
        return pd.read_csv(config.judge_csv)

    eval_kwargs: dict[str, Any] = {
        "model": f"openrouter/{config.judge_model}",
        "log_dir": str(config.log_dir),
        "display": display,
    }
    if limit is not None:
        eval_kwargs["limit"] = limit
    if max_connections is not None:
        eval_kwargs["max_connections"] = max_connections

    judge_logs = inspect_eval(
        build_judge_grid_task(actor_runs_df, config), **eval_kwargs
    )
    judge_log = judge_logs[0]
    if judge_log.status != "success":
        raise RuntimeError(f"Judge eval failed: {judge_log.error}")

    grid_df = judge_log_to_dataframe(judge_log)
    grid_df.to_csv(config.judge_csv, index=False)
    print(f"Saved {len(grid_df)} judge verdicts to {config.judge_csv}")
    return grid_df
