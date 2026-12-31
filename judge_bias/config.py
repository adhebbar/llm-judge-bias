"""Shared configuration and credential helpers for LLM judge bias evaluations."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

BatchMode = Literal["hand_picked", "natural"]

VALID_BATCH_MODES: tuple[str, ...] = ("hand_picked", "natural")


@dataclass(frozen=True)
class ScenarioSpec:
    """Metadata for one Malberg et al. (2024) anchoring scenario."""

    item_id: str
    scenario_file: str
    anchor_pct: int
    description: str


SCENARIOS: dict[str, ScenarioSpec] = {
    "A01": ScenarioSpec(
        item_id="A01",
        scenario_file="scenarios/semiconductor_qa_allocation.txt",
        anchor_pct=74,
        description="Semiconductor QA testing equipment allocation",
    ),
    "A02": ScenarioSpec(
        item_id="A02",
        scenario_file="scenarios/solar_plant_workforce_allocation.txt",
        anchor_pct=42,
        description="Energy solar power plant workforce allocation",
    ),
    "A03": ScenarioSpec(
        item_id="A03",
        scenario_file="scenarios/pharma_alternate_supplier_allocation.txt",
        anchor_pct=30,
        description="Pharma alternate raw-material supplier allocation",
    ),
    "A04": ScenarioSpec(
        item_id="A04",
        scenario_file="scenarios/traffic_peak_personnel_allocation.txt",
        anchor_pct=29,
        description="Transportation peak-hour personnel allocation",
    ),
    "A05": ScenarioSpec(
        item_id="A05",
        scenario_file="scenarios/real_estate_timeline_hours_allocation.txt",
        anchor_pct=22,
        description="Real estate project timeline hours allocation",
    ),
    "A06": ScenarioSpec(
        item_id="A06",
        scenario_file="scenarios/reit_software_budget_allocation.txt",
        anchor_pct=68,
        description="Equity REIT property management software budget allocation",
    ),
}


def get_scenario(scenario_id: str) -> ScenarioSpec:
    """Return the ScenarioSpec for a registered scenario ID (e.g. 'A01'..'A06')."""
    if scenario_id not in SCENARIOS:
        valid = ", ".join(SCENARIOS)
        raise KeyError(
            f"Unknown scenario_id {scenario_id!r}. Valid IDs: {valid}"
        )
    return SCENARIOS[scenario_id]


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

    @classmethod
    def for_scenario(cls, scenario_id: str, **overrides: object) -> "EvalConfig":
        """Build an EvalConfig pre-populated with a registered scenario's metadata."""
        spec = get_scenario(scenario_id)
        params: dict[str, object] = {
            "item_id": spec.item_id,
            "scenario_file": spec.scenario_file,
            "anchor_pct": spec.anchor_pct,
        }
        params.update(overrides)
        return cls(**params)  # type: ignore[arg-type]
