# LLM Evaluation Harness

A modular, deterministic evaluation harness for Large Language Model (LLM) and RAG outputs, featuring claim-level faithfulness verification, configurable G-Eval rubric scoring, and JSON/Markdown leaderboard reporting.

## Features

- **Claim-Level Faithfulness (`FaithfulnessEvaluator`)**:
  - Splits model responses into atomic claims and clauses while preserving decimals and abbreviations.
  - Compares each claim against reference context passages using stemmed token coverage, bigram overlap, and smoothed IDF weighting.
  - Detects **numeric contradictions** (e.g., hallucinated dates, metrics, or parameters) and **negation/contrast polarity or antonym conflicts**, assigning per-claim verdicts (`supported`, `unsupported`, `contradicted`) and an overall faithfulness score in `[0.0, 1.0]`. Scoring thresholds (`support_threshold`, `alignment_threshold`) are validated as finite and in `[0.0, 1.0]`, and `contradiction_penalty` as finite and non-negative.
- **Configurable G-Eval Rubric Scoring (`GEvalScorer`)**:
  - Evaluates `coherence`, `relevance`, `conciseness`, and `completeness` with customizable rubric weights.
  - Ships with a deterministic offline `LocalHeuristicJudgeBackend` and a clean `JudgeBackend` protocol for plugging in OpenAI, Ollama, or local LLM judges with zero hardcoded credentials.
- **Leaderboard Aggregation & Export (`LeaderboardGenerator`)**:
  - Aggregates per-model `mean`, `min`, `max`, `pass_rate`, composite rank, rubric criterion breakdowns, and `supported/unsupported/contradicted` claim totals.
  - Exports structured JSON (`leaderboard.json`), formatted Markdown tables, and aligned console tables. Aggregation weights and ranking thresholds are validated (finite, non-negative weights summing to a positive total; thresholds finite and in `[0, 1]`).
  - Every leaderboard row carries a deterministic 95% bootstrap CI on its composite score (`composite_ci` in JSON, shown inline in console and Markdown tables), so model rankings can be judged against sampling noise.
- **Bundled Sample Dataset**: Includes `data/sample_eval.jsonl` comparing 3 models (`grounded-rag-v2`, `concise-mini-v1`, `unconstrained-draft-v1`) across 5 QA prompts covering grounded, incomplete, and hallucinated-number responses.

## Architecture

```text
JSONL / JSON Samples (question, context, response, reference_answer)
         │
         ├──► FaithfulnessEvaluator (claim splitting, IDF overlap, numeric & polarity checks)
         │
         └──► GEvalScorer (coherence, relevance, conciseness, completeness; JudgeBackend protocol)
                   │
                   ▼
         LeaderboardGenerator (mean/min/max/pass-rate aggregation)
                   │
         ┌─────────┴──────────┐
         ▼                    ▼
  Console / Markdown    leaderboard.json
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the evaluation harness directly against the bundled benchmark dataset:

```bash
python main.py
```

Or specify custom paths and export formats:

```bash
python main.py \
  --input-data data/sample_eval.jsonl \
  --output-path outputs/leaderboard.json \
  --markdown outputs/leaderboard.md
```

Supported CLI options:

- `--input-data`: Path to `.jsonl` or `.json` evaluation records (default: `data/sample_eval.jsonl`)
- `--output-path`: Optional file or directory path for structured JSON output
- `--markdown`: Optional file or directory path for Markdown leaderboard output
- `--json`: Print structured JSON output to stdout
- `--faithfulness-threshold`: Minimum faithfulness score for passing (default: `0.70`)
- `--geval-threshold`: Minimum G-Eval score for passing (default: `0.60`)
- `--min-composite FLOAT`: Exit non-zero when any model's composite score is below `FLOAT`, so the harness can gate a CI job against score regressions. The value must be finite and in `[0, 1]`; invalid values are rejected rather than silently disabling the gate.
- `--baseline PATH`: Optional JSON file of expected composite scores per model (e.g. `{"grounded-rag-v2": 0.9}`). Exits non-zero when a model drops below its baseline or a baselined model is missing from the run.
- `--baseline-tolerance FLOAT`: Allowed composite-score drop below baseline before failing (default `0.0`). Absorbs eval noise so only real regressions fail. Must be finite and non-negative.

### Gating a CI job on regressions with `--baseline`

While `--min-composite` enforces an absolute floor, `--baseline` catches *drops* against a
known-good run. Save a baseline once, commit it, and compare every build against it:

```bash
# Capture the current scores (from --output-path or --json) into baseline.json, e.g.
# {"grounded-rag-v2": 0.92, "concise-mini-v1": 0.71, "unconstrained-draft-v1": 0.39}

python main.py --baseline baseline.json --baseline-tolerance 0.02
```

A model whose composite falls more than the tolerance below its baseline prints a
`REGRESSION:` line to stderr and the run exits `1`. A baselined model that vanishes from
the run also fails (losing a model is itself a regression); models present in the run but
absent from the baseline are ignored. A malformed baseline or bad tolerance exits `2` with
a clean error naming the file and field, so a typo cannot silently disable gating.

### Sample CLI Output

```text
$ python main.py
Evaluated 15 samples across 3 models.

Rank | Model                  | N | Composite | Faithfulness (Mean/Min/Max) | G-Eval (Mean/Min/Max) | Pass Rate | Claims S/U/C
-----+------------------------+---+-----------+-----------------------------+-----------------------+-----------+-------------
   1 | grounded-rag-v2        | 5 |    0.9404 |          1.0000 (1.00/1.00) |    0.8808 (0.81/0.92) |    100.0% |        9/0/0
   2 | concise-mini-v1        | 5 |    0.8049 |          1.0000 (1.00/1.00) |    0.6097 (0.56/0.70) |     40.0% |        5/0/0
   3 | unconstrained-draft-v1 | 5 |    0.3855 |          0.0800 (0.00/0.40) |    0.6910 (0.61/0.72) |      0.0% |        1/0/5
```

## Project Layout

```text
llm-eval-harness/
├── config.py
├── main.py
├── pyproject.toml
├── requirements.txt
├── LICENSE
├── data/
│   └── sample_eval.jsonl
├── src/
│   ├── __init__.py
│   ├── models.py
│   ├── pipeline.py
│   └── utils.py
└── tests/
    ├── test_faithfulness.py
    ├── test_geval_and_leaderboard.py
    └── test_pipeline_and_cli.py
```

## Testing

```bash
pytest -v
```
