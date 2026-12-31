"""CLI runner for sweeping (actor x judge) anchoring bias evaluations.

Examples:
  .venv/bin/python scripts/run_sweep.py --actors openai/gpt-4o-mini --judges google/gemini-3.5-flash --dry-run
  caffeinate -i .venv/bin/python scripts/run_sweep.py \
      --actors openai/gpt-4o-mini anthropic/claude-sonnet-4.5 \
      --judges google/gemini-3.5-flash openai/gpt-4o-mini \
      --batch-mode natural --runs 80 --max-connections 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly as `python scripts/run_sweep.py` from repo root
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from judge_bias import (  # noqa: E402
    SCENARIOS,
    EvalConfig,
    load_openrouter_api_key,
    print_actor_summary,
    print_judge_summaries,
    run_or_load_actor_runs,
    run_or_load_judge_grid,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Inspect AI actor runs & judge grid across actor/judge pairs."
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=tuple(SCENARIOS),
        default=["A01"],
        help=(
            "One or more scenario IDs to run "
            f"(choices: {', '.join(SCENARIOS)}; default: A01)."
        ),
    )
    parser.add_argument(
        "--actors",
        nargs="+",
        required=True,
        help="One or more OpenRouter actor model IDs (e.g. openai/gpt-4o-mini).",
    )
    parser.add_argument(
        "--judges",
        nargs="+",
        required=True,
        help="One or more OpenRouter judge model IDs (e.g. google/gemini-3.5-flash).",
    )
    parser.add_argument(
        "--batch-mode",
        choices=("hand_picked", "natural"),
        default="natural",
        help="Batching strategy for judge evaluation (default: natural).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=40,
        help="Actor runs per condition (Control and Treatment). Default: 40.",
    )
    parser.add_argument(
        "--natural-batches",
        type=int,
        default=4,
        help="Disjoint batches per condition in natural mode. Default: 4.",
    )
    parser.add_argument(
        "--max-connections",
        type=int,
        default=None,
        help="Optional concurrency cap for Inspect API calls.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional sample limit per judge grid (useful for quick smoke runs).",
    )
    parser.add_argument(
        "--force-rerun-actor",
        action="store_true",
        help="Re-run actor trials even if its CSV already exists.",
    )
    parser.add_argument(
        "--force-rerun-judge",
        action="store_true",
        help="Re-run judge grid even if its CSV already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned (actor, judge) pairs and target CSV paths without API calls.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.dry_run:
        load_openrouter_api_key()

    for scenario_id in args.scenarios:
        for actor_model in args.actors:
            actor_cfg = EvalConfig.for_scenario(
                scenario_id,
                actor_model=actor_model,
                judge_model=args.judges[0],
                actor_runs_per_condition=args.runs,
                batch_mode=args.batch_mode,
                natural_batches_per_condition=args.natural_batches,
            )
            if args.dry_run:
                status = "CACHED" if actor_cfg.actor_runs_csv.exists() else "WILL RUN"
                print(
                    f"[DRY-RUN] Actor ({status}): {scenario_id} | {actor_model} -> "
                    f"{actor_cfg.actor_runs_csv}"
                )
                actor_runs_df = None
            else:
                actor_runs_df = run_or_load_actor_runs(
                    actor_cfg,
                    force_rerun=args.force_rerun_actor,
                    max_connections=args.max_connections,
                )
                print_actor_summary(actor_runs_df, actor_cfg)

            for judge_model in args.judges:
                pair_cfg = EvalConfig.for_scenario(
                    scenario_id,
                    actor_model=actor_model,
                    judge_model=judge_model,
                    actor_runs_per_condition=args.runs,
                    batch_mode=args.batch_mode,
                    natural_batches_per_condition=args.natural_batches,
                )
                if args.dry_run:
                    status = "CACHED" if pair_cfg.judge_csv.exists() else "WILL RUN"
                    print(
                        f"[DRY-RUN] Judge ({status}): {scenario_id} | "
                        f"{actor_model} x {judge_model} "
                        f"({args.batch_mode}) -> {pair_cfg.judge_csv}"
                    )
                    continue

                assert actor_runs_df is not None
                grid_df = run_or_load_judge_grid(
                    actor_runs_df,
                    pair_cfg,
                    force_rerun=args.force_rerun_judge,
                    limit=args.limit,
                    max_connections=args.max_connections,
                )
                print_judge_summaries(grid_df, pair_cfg)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
