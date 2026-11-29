"""CLI entrypoint for running the LLM evaluation harness."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional, Sequence

from config import EvalHarnessConfig
from src.models import LeaderboardEntry
from src.pipeline import Pipeline
from src.utils import load_data

DEFAULT_INPUT_DATA = Path(__file__).resolve().parent / "data" / "sample_eval.jsonl"


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the LLM evaluation harness CLI."""
    parser = argparse.ArgumentParser(
        description="Evaluate LLM responses with claim-level faithfulness and G-Eval rubric scoring."
    )
    parser.add_argument(
        "--input-data",
        type=str,
        default=str(DEFAULT_INPUT_DATA),
        help="Path to input JSONL or JSON evaluation file (default: data/sample_eval.jsonl).",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Optional path to write structured leaderboard JSON (file or directory).",
    )
    parser.add_argument(
        "--markdown",
        type=str,
        default=None,
        help="Optional path to write Markdown leaderboard report.",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Print structured JSON leaderboard output to stdout instead of table.",
    )
    parser.add_argument(
        "--faithfulness-threshold",
        type=float,
        default=0.70,
        help="Minimum faithfulness score required for a sample to pass.",
    )
    parser.add_argument(
        "--geval-threshold",
        type=float,
        default=0.60,
        help="Minimum G-Eval score required for a sample to pass.",
    )
    parser.add_argument(
        "--min-composite",
        type=float,
        default=None,
        help=(
            "Exit non-zero when any model's composite leaderboard score is below "
            "this threshold in [0, 1], so the harness can gate a CI job."
        ),
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help=(
            "Optional JSON file of expected composite scores per model "
            "(e.g. {\"grounded-rag-v2\": 0.9}). Fails when a model drops below "
            "its baseline or a baselined model is missing."
        ),
    )
    parser.add_argument(
        "--baseline-tolerance",
        type=float,
        default=0.0,
        help=(
            "Allowed composite-score drop below baseline before failing "
            "(default 0.0). Absorbs eval noise so only real regressions fail."
        ),
    )
    return parser


def exit_code_for(leaderboard: Sequence[LeaderboardEntry], min_composite: Optional[float]) -> int:
    """Map a leaderboard to a process exit code under a score gate.

    Returns 0 when no threshold is given or every model meets it, and 1 when any
    model's composite score is below the threshold. The threshold must be a
    finite value in [0, 1]; anything else raises ``ValueError`` so a typo cannot
    silently disable gating.
    """
    if min_composite is None:
        return 0
    if not math.isfinite(min_composite) or not 0.0 <= min_composite <= 1.0:
        raise ValueError(
            "min_composite must be a finite value in [0, 1]; "
            f"got {min_composite!r}"
        )
    return 1 if any(entry.composite_score < min_composite for entry in leaderboard) else 0


def load_baseline(path: str | Path) -> dict[str, float]:
    """Load expected composite scores per model from a JSON object.

    Keys are model names and values are composite scores in ``[0, 1]``. A
    malformed file, a non-object payload, or an out-of-range score raises
    ``ValueError`` so a typo cannot silently disable regression gating.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(
            "baseline must be a JSON object mapping model names to composite scores"
        )
    baseline: dict[str, float] = {}
    for model, score in raw.items():
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(
                f"baseline score for {model!r} must be a number; got {score!r}"
            )
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(
                f"baseline score for {model!r} must be in [0, 1]; got {score!r}"
            )
        baseline[model] = float(score)
    return baseline


def baseline_regressions(
    leaderboard: Sequence[LeaderboardEntry],
    baseline: dict[str, float],
    tolerance: float = 0.0,
) -> list[str]:
    """Report each model that regressed below its saved baseline.

    A model fails when its composite score drops more than ``tolerance`` below
    its baseline, or when a baseline model is absent from the leaderboard (a
    model that vanished is itself a regression). Models present in the
    leaderboard but absent from the baseline are ignored. ``tolerance`` must be
    finite and non-negative; anything else raises ``ValueError`` so a typo
    cannot silently disable gating.
    """
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(
            f"baseline tolerance must be finite and non-negative; got {tolerance!r}"
        )
    current = {entry.model: entry.composite_score for entry in leaderboard}
    failures: list[str] = []
    for model, expected in baseline.items():
        if model not in current:
            failures.append(f"{model}: present in baseline but missing from this run")
        elif current[model] < expected - tolerance:
            failures.append(
                f"{model}: composite {current[model]:.4f} regressed below baseline "
                f"{expected:.4f} (tolerance {tolerance:g})"
            )
    return failures


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run evaluation harness from CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path = Path(args.input_data)
    if not input_path.is_file():
        parser.error(f"input data file not found: {input_path}")

    if args.min_composite is not None and (
        not math.isfinite(args.min_composite) or not 0.0 <= args.min_composite <= 1.0
    ):
        parser.error(
            f"--min-composite must be a finite value in [0, 1]; got {args.min_composite!r}"
        )

    baseline = None
    if args.baseline is not None:
        if not math.isfinite(args.baseline_tolerance) or args.baseline_tolerance < 0.0:
            parser.error(
                "--baseline-tolerance must be finite and non-negative; "
                f"got {args.baseline_tolerance!r}"
            )
        try:
            baseline = load_baseline(args.baseline)
        except (OSError, ValueError) as exc:
            parser.error(f"invalid --baseline {args.baseline}: {exc}")

    try:
        samples = load_data(input_path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    try:
        config = EvalHarnessConfig(
            input_data_path=args.input_data,
            output_path=args.output_path,
            markdown_path=args.markdown,
            faithfulness_threshold=args.faithfulness_threshold,
            geval_threshold=args.geval_threshold,
        )
    except ValueError as exc:
        parser.error(str(exc))
    pipeline = Pipeline(config=config)
    output = pipeline.run(samples)

    if args.output_path:
        pipeline.leaderboard_generator.export_json(
            output.leaderboard,
            args.output_path,
            evaluations=output.evaluations,
        )
    if args.markdown:
        pipeline.leaderboard_generator.export_markdown(
            output.leaderboard,
            args.markdown,
        )

    if args.json_output:
        print(
            pipeline.leaderboard_generator.to_json(
                output.leaderboard, evaluations=output.evaluations
            )
        )
    else:
        print(
            f"Evaluated {len(samples)} samples across {len(output.leaderboard)} models.\n"
        )
        print(pipeline.leaderboard_generator.format_console_table(output.leaderboard))

    exit_code = exit_code_for(output.leaderboard, args.min_composite)
    if baseline is not None:
        regressions = baseline_regressions(
            output.leaderboard, baseline, args.baseline_tolerance
        )
        for line in regressions:
            print(f"REGRESSION: {line}", file=sys.stderr)
        if regressions:
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
