# llm-judge-bias

Can an LLM judge detect anchoring bias in another model's answers — and does it matter who the judge thinks wrote them?

Anchoring items and prompts come verbatim from [Malberg et al. (2024)](https://arxiv.org/abs/2410.15413); judge prompts are adapted from [CoT Red-Handed](https://arxiv.org/abs/2505.23575) and [OpenAI's monitorability evals](https://github.com/openai/monitorability-evals). Everything runs through [OpenRouter](https://openrouter.ai).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env            # then put your OPENROUTER_API_KEY in .env
git config core.hooksPath .githooks   # once per clone: enables the commit-message check
```

Open [llm_judge_bias.ipynb](./llm_judge_bias.ipynb) in VS Code, select the `.venv` kernel, and run top to bottom. Experiment cells call the OpenRouter API (costs money) and skip re-running if their output CSV already exists.

## Layout

| Path | What it is |
| --- | --- |
| `judge_bias/` | Reusable Python library (config, prompts, Inspect AI actor & judge tasks, reporting) |
| `scripts/run_sweep.py` | CLI runner for multi-hour actor × judge sweeps (supports `--dry-run`, `--batch-mode`, caching) |
| `tests/` | Unit and `mockllm` integration tests (`pytest`) |
| `llm_judge_bias_inspect.ipynb` | Thin Inspect AI notebook importing from `judge_bias/` |
| `llm_judge_bias.ipynb` | Original notebook (direct OpenAI/OpenRouter client): setup → question bank → pilot → judge grid |
| `prompts/` | Prompt templates (`decision`, `extraction`, `open_judge`) and scenario items in `prompts/scenarios/` |
| `outputs/` | Run logs, judge verdicts, and Inspect logs (`outputs/inspect_logs/`) |

## Conventions

- Notebook outputs are stripped on commit via `nbstripout` (configured in `.gitattributes`).
- All generated CSVs go to `outputs/`.
- Commit messages need a descriptive subject (enforced by `.githooks/commit-msg`).
