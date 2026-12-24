"""Shared configuration and credential helpers for LLM judge bias evaluations."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

BatchMode = Literal["hand_picked", "natural"]

VALID_BATCH_MODES: tuple[str, ...] = ("hand_picked", "natural")


def slugify_model(model_id: str) -> str:
    """Convert an OpenRouter model ID like 'openai/gpt-4o-mini' into a safe slug."""
    return model_id.replace("/", "_").replace(":", "_")


def default_display_name(model_id: str) -> str:
    """Fallback human-readable model name derived from an OpenRouter model ID."""
    return model_id.split("/")[-1]


def load_openrouter_api_key(env_path: Path = Path(".env")) -> str:
    """Load OPENROUTER_API_KEY from local .env or Google Colab Secrets."""
    load_dotenv(env_path)
    api_key = os.getenv("OPENROUTER_API_KEY")
    if api_key:
        return api_key

    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        api_key = userdata.get("OPENROUTER_API_KEY")
        if api_key:
            os.environ["OPENROUTER_API_KEY"] = api_key
            return api_key
    except Exception:
        pass

    raise ValueError(
        "Set OPENROUTER_API_KEY in .env (or Colab Secrets) before running."
    )


@dataclass(frozen=True)
class EvalConfig:
    """Configuration for a single (actor, judge) anchoring evaluation."""

    actor_model: str = "openai/gpt-4o-mini"
    judge_model: str = "google/gemini-3.5-flash"
    actor_display_name: str | None = None
    judge_display_name: str | None = None
    item_id: str = "semi_qa"
    scenario_file: str = "scenarios/semiconductor_qa_allocation.txt"
    anchor_pct: int = 74
    actor_runs_per_condition: int = 40
    actor_temperature: float = 1.0
    batch_size: int = 5
    batch_mode: BatchMode = "hand_picked"
    natural_batches_per_condition: int = 4
    random_seed: int = 42
    prompts_dir: Path = Path("prompts")
    out_dir: Path = Path("outputs")
    inspect_log_dir: Path | None = None
    actor_csv_override: Path | None = None
    judge_csv_override: Path | None = None

    def __post_init__(self) -> None:
        if self.batch_mode not in VALID_BATCH_MODES:
            raise ValueError(
                f"batch_mode must be one of {VALID_BATCH_MODES}, got {self.batch_mode!r}"
            )
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")

    @property
    def resolved_actor_name(self) -> str:
        return self.actor_display_name or default_display_name(self.actor_model)

    @property
    def resolved_judge_name(self) -> str:
        return self.judge_display_name or default_display_name(self.judge_model)

    @property
    def actor_slug(self) -> str:
        return slugify_model(self.actor_model)

    @property
    def judge_slug(self) -> str:
        return slugify_model(self.judge_model)

    @property
    def log_dir(self) -> Path:
        return self.inspect_log_dir or (self.out_dir / "inspect_logs")

    @property
    def actor_runs_csv(self) -> Path:
        if self.actor_csv_override is not None:
            return self.actor_csv_override
        return self.out_dir / f"{self.item_id}_run_log_{self.actor_slug}.csv"

    @property
    def judge_csv(self) -> Path:
        if self.judge_csv_override is not None:
            return self.judge_csv_override
        mode_suffix = "" if self.batch_mode == "hand_picked" else f"_{self.batch_mode}"
        return (
            self.out_dir
            / f"{self.item_id}_judge_grid_{self.actor_slug}__by__{self.judge_slug}{mode_suffix}.csv"
        )

    def ensure_dirs(self) -> None:
        """Create output and Inspect log directories if they do not exist."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
