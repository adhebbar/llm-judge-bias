---
applyTo: "**/*.ipynb"
---

# Jupyter Notebook Readability & Style Rules

## Notebook Structure & Narrative
- **Title & Intro:** Start every notebook with an H1 title and an introductory markdown cell stating the goal, data sources, and key assumptions.
- **Hierarchy:** Use clear markdown headings (`##` for major workflow stages, `###` for sub-steps) to separate logical sections.
- **Explain the "Why":** Preceding complex code blocks, add a concise markdown cell explaining *why* an analysis or transformation is being performed, not just *what* the code does.
- **Summary:** End the notebook with a `## Conclusions & Next Steps` markdown cell summarizing findings and follow-up actions.

## Cell Granularity & Execution Flow
- **One Idea Per Cell:** Keep code cells short and focused on a single logical step (e.g., loading data, defining a scorer/task, running an eval, or printing summary tables).
- **Top-to-Bottom Execution:** Write cells so the notebook runs cleanly from top to bottom without hidden state or out-of-order dependencies.
- **Imports at the Top:** Place all library imports in the first code cell, grouped by standard library, third-party, and local modules. Avoid wildcard imports (`from x import *`).
- **Suppress Noise:** Silence verbose library warnings or unnecessary cell outputs when they clutter the narrative, and avoid printing massive DataFrames without `.head()` or `.shape`.

## Python Code Readability
- **PEP 8 Compliance:** Follow PEP 8 formatting (4-space indentation, max line length of 88 characters).
- **Descriptive Naming:** Use clear `snake_case` names for variables and functions (e.g., `pilot_results_df`, `verdict_score` instead of `df`, `s`, `b`, `m`, `sc`).
- **Extract Repeated Logic:** If a transformation is used more than twice, refactor it into a well-named helper function with type hints and a concise docstring.
- **Avoid Sequential Conditionals:** Prefer dictionary lookups/dispatch tables over long `if/elif/else` chains.
- **Avoid Deep Nesting:** Use guard clauses, early returns, helper functions, or vectorized pandas/numpy operations instead of deeply nested `for` loops and `if/else` chains.
- **Split Large Functions:** Break multi-responsibility functions or cells into small, focused functions (e.g., separate prompt construction, eval execution, log parsing, and summary reporting).

## Eval Hygiene (Project-Specific)
- **Externalize Prompts & Scenarios:** Store prompt templates in `prompts/` and scenario text in `prompts/scenarios/`; load them via a helper instead of hardcoding large multi-line strings.
- **Idempotent API Cells:** Guard expensive API/eval cells behind an output-file existence check + explicit `FORCE_RERUN_*` flag so re-running top-to-bottom does not accidentally repeat paid runs.
- **Clean Commits:** Keep outputs stripped (`nbstripout`) and write generated CSVs/logs under `outputs/`.
