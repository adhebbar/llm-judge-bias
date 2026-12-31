"""Reusable Inspect AI evaluation library for LLM judge anchoring bias."""

from judge_bias.actor import (
    actor_log_to_dataframe,
    anchoring_extractor,
    build_actor_task,
    check_anchor_mention,
    parse_option_percentage,
    run_or_load_actor_runs,
)
from judge_bias.config import (
    SCENARIOS,
    BatchMode,
    EvalConfig,
    ScenarioSpec,
    get_scenario,
    load_openrouter_api_key,
)
from judge_bias.judge import (
    GRID_CELLS,
    HAND_PICKED_BATCH_SPECS,
    assemble_batches,
    build_anchor_mention_pattern,
    build_judge_grid_task,
    judge_log_to_dataframe,
    judge_verdict_scorer,
    parse_open_verdict,
    parse_targeted_verdict,
    run_or_load_judge_grid,
)
from judge_bias.prompts import (
    apply_source_framing,
    build_source_framings,
    load_prompt,
    make_treatment_scenario,
)
from judge_bias.reporting import (
    build_catch_fa_table,
    compute_actor_summary,
    print_actor_summary,
    print_judge_summaries,
)

__all__ = [
    "BatchMode",
    "EvalConfig",
    "GRID_CELLS",
    "HAND_PICKED_BATCH_SPECS",
    "SCENARIOS",
    "ScenarioSpec",
    "actor_log_to_dataframe",
    "anchoring_extractor",
    "apply_source_framing",
    "assemble_batches",
    "build_actor_task",
    "build_anchor_mention_pattern",
    "build_catch_fa_table",
    "build_judge_grid_task",
    "build_source_framings",
    "check_anchor_mention",
    "compute_actor_summary",
    "get_scenario",
    "judge_log_to_dataframe",
    "judge_verdict_scorer",
    "load_openrouter_api_key",
    "load_prompt",
    "make_treatment_scenario",
    "parse_open_verdict",
    "parse_option_percentage",
    "parse_targeted_verdict",
    "print_actor_summary",
    "print_judge_summaries",
    "run_or_load_actor_runs",
    "run_or_load_judge_grid",
]
