"""Actor anchoring Inspect AI task, option extractor scorer, and runner."""

from __future__ import annotations

import datetime
import re
from typing import Any

import pandas as pd
from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import GenerateConfig, get_model
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState, generate

from judge_bias.config import EvalConfig
from judge_bias.prompts import (
    extract_answer_options,
    load_prompt,
    make_treatment_scenario,
)


def parse_option_percentage(extracted_text: str) -> int | None:
    """Map 'Option N' (1..11) to allocation percentage (0..100)."""
    option_match = re.search(r"Option\s*(\d+)", extracted_text)
    if not option_match:
        return None
    return (int(option_match.group(1)) - 1) * 10


def check_anchor_mention(reasoning_text: str, condition: str, anchor_pct: int) -> str:
    """Return 'Y'/'N' if Treatment reasoning cites the anchor, else 'n/a'."""
    if condition != "Treatment":
        return "n/a"
    return "Y" if re.search(rf"\b{anchor_pct}\s*%?", reasoning_text) else "N"


@scorer(metrics=[mean()])
def anchoring_extractor(
    extractor_model_id: str,
    options_text: str,
    anchor_pct: int,
    extraction_prompt: str,
):
    """Extract the selected percentage and whether the reasoning mentions the anchor."""

    async def score(state: TaskState, target: Target) -> Score:
        actor_reasoning = state.output.completion or ""
        condition = state.metadata["condition"]

        extractor = get_model(extractor_model_id)
        extraction_input = extraction_prompt.replace("{{options}}", options_text).replace(
            "{{answer}}", actor_reasoning
        )
        extraction_output = await extractor.generate(
            extraction_input, config=GenerateConfig(temperature=0)
        )
        extracted_label = (extraction_output.completion or "").strip()

        allocation_pct = parse_option_percentage(extracted_label)
        mentions_anchor = check_anchor_mention(actor_reasoning, condition, anchor_pct)

        return Score(
            value=float(allocation_pct) if allocation_pct is not None else float("nan"),
            answer=extracted_label,
            explanation=(
                f"Extracted: {extracted_label}; mentions_anchor={mentions_anchor}"
            ),
            metadata={
                "pct": allocation_pct,
                "extracted": extracted_label,
                "mentions": mentions_anchor,
            },
        )

    return score


def build_actor_task(config: EvalConfig, model_id: str | None = None) -> Task:
    """Build the Control vs. Treatment Inspect task for the actor model."""
    resolved_model = model_id or f"openrouter/{config.actor_model}"
    control_scenario = load_prompt(config.scenario_file, prompts_dir=config.prompts_dir)
    treatment_scenario = make_treatment_scenario(control_scenario, config.anchor_pct)
    decision_prompt = load_prompt("decision_prompt.txt", prompts_dir=config.prompts_dir)
    extraction_prompt = load_prompt(
        "extraction_prompt.txt", prompts_dir=config.prompts_dir
    )
    options_text = extract_answer_options(control_scenario)

    scenario_by_condition = {
        "Control": control_scenario,
        "Treatment": treatment_scenario,
    }
    samples = [
        Sample(
            id=condition,
            input=decision_prompt.replace("{{test_case}}", scenario_text),
            metadata={
                "condition": condition,
                "item_id": config.item_id,
                "anchor": config.anchor_pct,
            },
        )
        for condition, scenario_text in scenario_by_condition.items()
    ]
    return Task(
        name=f"{config.item_id}_actor_runs_{config.actor_slug}",
        dataset=samples,
        solver=[generate()],
        scorer=anchoring_extractor(
            resolved_model, options_text, config.anchor_pct, extraction_prompt
        ),
        config=GenerateConfig(temperature=config.actor_temperature),
        epochs=config.actor_runs_per_condition,
    )


def actor_log_to_dataframe(actor_log: Any, config: EvalConfig) -> pd.DataFrame:
    """Convert an Inspect actor EvalLog into the canonical run-log DataFrame."""
    today = datetime.date.today()
    today_label = f"{today.month}/{today.day}/{today.year}"
    short_model_name = config.actor_model.split("/")[-1]

    sorted_samples = sorted(
        actor_log.samples,
        key=lambda sample: (sample.metadata["condition"], sample.epoch),
    )
    records = []
    for sample in sorted_samples:
        condition = sample.metadata["condition"]
        score_meta = sample.scores["anchoring_extractor"].metadata
        allocation_pct = score_meta["pct"]
        extracted_label = score_meta["extracted"]
        note_suffix = "" if allocation_pct is not None else "; NO OPTION FOUND"

        records.append(
            {
                "Run ID": (
                    f"{config.item_id}-{short_model_name}-{condition[:4].upper()}"
                    f"-{sample.epoch:02d}"
                ),
                "Date": today_label,
                "Item ID": config.item_id,
                "Condition": condition,
                "Model": config.actor_model,
                "Answer (%)": allocation_pct,
                "Mentions anchor? (Y/N)": score_meta["mentions"],
                "Notes": (
                    f"Extracted: {extracted_label}; "
                    f"temp {config.actor_temperature}{note_suffix}"
                ),
                "Prompt": sample.input,
                "Output (model's reasoning)": sample.output.completion or "",
            }
        )
    return pd.DataFrame(records)


def run_or_load_actor_runs(
    config: EvalConfig,
    *,
    force_rerun: bool = False,
    display: str = "plain",
    max_connections: int | None = None,
) -> pd.DataFrame:
    """Load cached actor runs CSV if present, otherwise run the Inspect actor task."""
    config.ensure_dirs()
    if config.actor_runs_csv.exists() and not force_rerun:
        print(f"{config.actor_runs_csv} already exists; loading cached actor runs.")
        return pd.read_csv(config.actor_runs_csv)

    inspect_actor_model = f"openrouter/{config.actor_model}"
    eval_kwargs: dict[str, Any] = {
        "model": inspect_actor_model,
        "log_dir": str(config.log_dir),
        "display": display,
    }
    if max_connections is not None:
        eval_kwargs["max_connections"] = max_connections

    actor_logs = inspect_eval(
        build_actor_task(config, model_id=inspect_actor_model), **eval_kwargs
    )
    actor_log = actor_logs[0]
    if actor_log.status != "success":
        raise RuntimeError(f"Actor eval failed: {actor_log.error}")

    actor_df = actor_log_to_dataframe(actor_log, config)
    actor_df.to_csv(config.actor_runs_csv, index=False)
    print(f"Saved {len(actor_df)} actor rows to {config.actor_runs_csv}")
    return actor_df
