"""Integration tests for input parsing, Pipeline, error handling, and CLI."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from main import main as cli_main
from src.pipeline import Pipeline
from src.utils import load_data

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_EVAL = REPO_ROOT / "data" / "sample_eval.jsonl"


def test_sample_eval_pipeline_ranks_grounded_above_incomplete_and_hallucinated() -> None:
    samples = load_data(SAMPLE_EVAL)
    assert len(samples) == 15

    output = Pipeline().run(samples)
    assert [entry.model for entry in output.leaderboard] == [
        "grounded-rag-v2",
        "concise-mini-v1",
        "unconstrained-draft-v1",
    ]
    grounded, incomplete, hallucinated = output.leaderboard
    assert grounded.faithfulness.mean == pytest.approx(1.0)
    assert grounded.pass_rate == pytest.approx(1.0)
    assert incomplete.faithfulness.mean > hallucinated.faithfulness.mean
    assert incomplete.criterion_means["completeness"] < grounded.criterion_means["completeness"]
    assert hallucinated.claim_summary["contradicted"] >= 4


def test_empty_and_malformed_input_handling(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("", encoding="utf-8")
    assert load_data(empty_file) == []

    empty_out = Pipeline().run([])
    assert empty_out.leaderboard == []
    assert empty_out.evaluations == []
    assert "No evaluation samples found" in empty_out.markdown

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSONL"):
        load_data(bad_json)

    missing_fields = tmp_path / "missing.jsonl"
    missing_fields.write_text('{"model": "m1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing required field"):
        load_data(missing_fields)

    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "does_not_exist.jsonl")


def test_cli_execution_and_file_exports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    json_dir = tmp_path / "out_dir"
    md_file = tmp_path / "leaderboard.md"

    exit_code = cli_main(
        [
            "--input-data",
            str(SAMPLE_EVAL),
            "--output-path",
            str(json_dir),
            "--markdown",
            str(md_file),
            "--json",
        ]
    )
    assert exit_code == 0

    captured = capsys.readouterr()
    stdout_payload = json.loads(captured.out)
    assert len(stdout_payload["models"]) == 3
    assert stdout_payload["models"][0]["model"] == "grounded-rag-v2"

    assert (json_dir / "leaderboard.json").exists()
    assert md_file.exists()
    assert "grounded-rag-v2" in md_file.read_text(encoding="utf-8")


def test_cli_malformed_input_reports_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json")
    with pytest.raises(SystemExit) as excinfo:
        cli_main(["--input-data", str(bad)])
    assert excinfo.value.code == 2
    assert "Malformed JSON" in capsys.readouterr().err


def test_cli_subprocess_default_run() -> None:
    proc = subprocess.run(
        [sys.executable, "main.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Evaluated 15 samples across 3 models." in proc.stdout
    assert "grounded-rag-v2" in proc.stdout
    assert "unconstrained-draft-v1" in proc.stdout


def _entry(composite: float, model: str = "m"):
    from src.models import LeaderboardEntry, MetricStats

    stats = MetricStats(mean=0.0, min=0.0, max=0.0)
    return LeaderboardEntry(
        rank=1,
        model=model,
        sample_count=1,
        composite_score=composite,
        pass_rate=0.0,
        faithfulness=stats,
        g_eval=stats,
        criterion_means={},
    )


def test_exit_code_no_threshold_always_succeeds() -> None:
    from main import exit_code_for

    assert exit_code_for([_entry(0.0)], None) == 0


def test_exit_code_gates_on_min_composite() -> None:
    from main import exit_code_for

    assert exit_code_for([_entry(0.4)], 0.5) == 1
    assert exit_code_for([_entry(0.5)], 0.5) == 0
    assert exit_code_for([_entry(0.9), _entry(0.4)], 0.5) == 1
    assert exit_code_for([], 0.5) == 0


def test_exit_code_rejects_invalid_threshold() -> None:
    from main import exit_code_for

    for bad in (float("nan"), float("inf"), -0.1, 1.5):
        with pytest.raises(ValueError, match="min_composite must be a finite value"):
            exit_code_for([_entry(1.0)], bad)


def test_load_baseline_parses_scores(tmp_path: Path) -> None:
    from main import load_baseline

    p = tmp_path / "baseline.json"
    p.write_text(json.dumps({"a": 0.9, "b": 0.5}), encoding="utf-8")
    assert load_baseline(p) == {"a": 0.9, "b": 0.5}


def test_load_baseline_rejects_bad_payloads(tmp_path: Path) -> None:
    from main import load_baseline

    with pytest.raises(ValueError, match="JSON object"):
        p = tmp_path / "list.json"
        p.write_text(json.dumps([0.9]), encoding="utf-8")
        load_baseline(p)

    with pytest.raises(ValueError, match="must be a number"):
        p = tmp_path / "str.json"
        p.write_text(json.dumps({"a": "0.9"}), encoding="utf-8")
        load_baseline(p)

    with pytest.raises(ValueError, match=r"must be in \[0, 1\]"):
        p = tmp_path / "range.json"
        p.write_text(json.dumps({"a": 2.0}), encoding="utf-8")
        load_baseline(p)

    with pytest.raises(OSError):
        load_baseline(tmp_path / "nope.json")


def test_baseline_regressions_flags_drop_and_missing() -> None:
    from main import baseline_regressions

    board = [_entry(0.8, "a"), _entry(0.7, "b")]
    assert baseline_regressions(board, {"a": 0.8, "b": 0.7}) == []

    fails = baseline_regressions(board, {"a": 0.9})
    assert len(fails) == 1 and "a" in fails[0]

    # A tolerance that covers the drop keeps the gate green.
    assert baseline_regressions(board, {"a": 0.85}, tolerance=0.1) == []

    # A baselined model that vanished from the run is itself a regression.
    fails = baseline_regressions(board, {"ghost": 0.5})
    assert len(fails) == 1 and "missing" in fails[0]

    # Extra leaderboard models not in the baseline are ignored.
    assert baseline_regressions(board, {"a": 0.8}) == []


def test_baseline_regressions_rejects_bad_tolerance() -> None:
    from main import baseline_regressions

    for bad in (float("nan"), float("inf"), -0.1):
        with pytest.raises(ValueError, match="baseline tolerance"):
            baseline_regressions([_entry(0.5)], {"a": 0.5}, tolerance=bad)


def test_cli_baseline_gate_passes_and_fails(tmp_path: Path) -> None:
    ok = tmp_path / "ok.json"
    ok.write_text(
        json.dumps(
            {
                "grounded-rag-v2": 0.0,
                "concise-mini-v1": 0.0,
                "unconstrained-draft-v1": 0.0,
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["--baseline", str(ok)]) == 0

    # The weakest sample model is guaranteed below 1.0 -> regression -> fail.
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"unconstrained-draft-v1": 1.0}), encoding="utf-8")
    assert cli_main(["--baseline", str(bad)]) == 1


def test_cli_baseline_missing_model_fails(tmp_path: Path) -> None:
    ghost = tmp_path / "ghost.json"
    ghost.write_text(json.dumps({"ghost-model": 0.0}), encoding="utf-8")
    assert cli_main(["--baseline", str(ghost)]) == 1


def test_cli_baseline_clean_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli_main(["--baseline", str(tmp_path / "nope.json")])
    assert excinfo.value.code == 2
    assert "invalid --baseline" in capsys.readouterr().err

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"a": 2.0}), encoding="utf-8")
    with pytest.raises(SystemExit) as excinfo:
        cli_main(["--baseline", str(bad)])
    assert excinfo.value.code == 2
    assert "baseline score" in capsys.readouterr().err


def test_cli_min_composite_gates_the_run() -> None:
    assert cli_main(["--min-composite", "0.0"]) == 0
    assert cli_main(["--min-composite", "1.0"]) == 1


def test_cli_missing_input_file_reports_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli_main(["--input-data", str(tmp_path / "does_not_exist.jsonl")])
    assert excinfo.value.code == 2
    assert "input data file not found" in capsys.readouterr().err


def test_cli_invalid_thresholds_report_clean_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli_main(["--faithfulness-threshold", "1.5"])
    assert excinfo.value.code == 2
    assert "faithfulness_threshold" in capsys.readouterr().err

    with pytest.raises(SystemExit) as excinfo:
        cli_main(["--min-composite", "2.0"])
    assert excinfo.value.code == 2
    assert "min-composite" in capsys.readouterr().err
