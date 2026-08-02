"""CLI integration tests."""

from __future__ import annotations

import json
from pathlib import Path


class ScriptedProposer:
    """Deterministic proposer: returns pre-scripted code for each call."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def propose(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if not self._responses:
            raise RuntimeError("ScriptedProposer ran out of responses")
        return self._responses.pop(0)


def test_cli_heal_with_report(tmp_path: Path):
    """Test that --report writes a valid JSON report."""
    from self_heal.cli import main

    # Create a test file with a broken function
    test_file = tmp_path / "my_module.py"
    test_file.write_text("def divide():\n    return 1 / 0\n")

    # Create a test file
    test_test_file = tmp_path / "test_my_module.py"
    test_test_file.write_text("""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from my_module import divide

def test_divide():
    assert divide() == 0
""")

    report_path = tmp_path / "report.json"

    # Create a scripted proposer that fixes the division by zero
    # Need two responses: one for the test failure (assert fn(10, 0) == 0), one for the exception
    repaired = "def divide():\n    return 0\n"
    proposer = ScriptedProposer([repaired])

    # We need to patch the proposer creation
    import self_heal.cli as cli_module

    original_make_proposer = cli_module._make_proposer

    def mock_make_proposer(kind, model):
        return proposer

    cli_module._make_proposer = mock_make_proposer

    try:
        # Run the CLI
        exit_code = main(
            [
                "heal",
                f"{test_file}::divide",
                "--test",
                f"{test_test_file}::test_divide",
                "--attempts",
                "3",
                "--proposer",
                "claude",
                "--report",
                str(report_path),
            ]
        )
    finally:
        cli_module._make_proposer = original_make_proposer

    assert exit_code == 0
    assert report_path.exists()

    # Verify the report is valid JSON with expected structure
    report_data = json.loads(report_path.read_text())
    assert report_data["succeeded"] is True
    assert report_data["total_attempts"] == 2
    assert "final_value" in report_data
    assert "attempts" in report_data
    assert len(report_data["attempts"]) == 1
    assert report_data["attempts"][0]["attempt_number"] == 1
    assert report_data["attempts"][0]["failure"]["kind"] == "exception"
    assert report_data["attempts"][0]["failure"]["error_type"] == "ZeroDivisionError"
    assert report_data["attempts"][0]["failure"]["inputs"] == {"args": [], "kwargs": {}}
    assert report_data["attempts"][0]["diff"].startswith("--- original\n+++ proposed\n@@")
    assert report_data["attempts"][0]["succeeded"] is True
    assert report_data["attempts"][0]["error_after_repair"] is None


def test_cli_heal_failure_with_report(tmp_path: Path):
    """Test that --report works even when repair fails."""
    from self_heal.cli import main

    # Create a test file with a broken function
    test_file = tmp_path / "my_module.py"
    test_file.write_text("def always_fails():\n    raise ValueError('boom')\n")

    report_path = tmp_path / "report.json"

    # Create a scripted proposer that always returns broken code
    bad_repair = "def always_fails():\n    raise ValueError('still broken')\n"
    proposer = ScriptedProposer([bad_repair, bad_repair])

    import self_heal.cli as cli_module

    original_make_proposer = cli_module._make_proposer

    def mock_make_proposer(kind, model):
        return proposer

    cli_module._make_proposer = mock_make_proposer

    try:
        exit_code = main(
            [
                "heal",
                f"{test_file}::always_fails",
                "--attempts",
                "2",
                "--proposer",
                "claude",
                "--report",
                str(report_path),
            ]
        )
    finally:
        cli_module._make_proposer = original_make_proposer

    assert exit_code == 1
    assert report_path.exists()

    report_data = json.loads(report_path.read_text())
    assert report_data["succeeded"] is False
    assert report_data["total_attempts"] == 2
    assert len(report_data["attempts"]) == 2
    for attempt in report_data["attempts"]:
        assert "kind" in attempt["failure"]
        assert "error_type" in attempt["failure"]
        assert "message" in attempt["failure"]
        assert attempt["succeeded"] is False
        assert "error_after_repair" in attempt


def test_cli_heal_report_jsonl_appends_across_runs(tmp_path: Path):
    """Test that .jsonl reports append one JSON object per run."""
    from self_heal.cli import main

    report_path = tmp_path / "audit.jsonl"
    test_file = tmp_path / "my_module.py"
    test_file.write_text("def divide():\n    return 1 / 0\n")
    test_test_file = tmp_path / "test_my_module.py"
    test_test_file.write_text("""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from my_module import divide

def test_divide():
    assert divide() == 0
""")

    import self_heal.cli as cli_module

    original_make_proposer = cli_module._make_proposer
    proposers = [
        ScriptedProposer(["def divide():\n    return 0\n"]),
        ScriptedProposer(["def divide():\n    raise ValueError('still broken')\n"] * 2),
    ]

    def mock_make_proposer(kind, model):
        return proposers.pop(0)

    cli_module._make_proposer = mock_make_proposer

    try:
        success_code = main(
            [
                "heal",
                f"{test_file}::divide",
                "--test",
                f"{test_test_file}::test_divide",
                "--attempts",
                "3",
                "--proposer",
                "claude",
                "--report",
                str(report_path),
            ]
        )

        failure_file = tmp_path / "always_fails.py"
        failure_file.write_text("def always_fails():\n    raise ValueError('boom')\n")
        failure_code = main(
            [
                "heal",
                f"{failure_file}::always_fails",
                "--attempts",
                "2",
                "--proposer",
                "claude",
                "--report",
                str(report_path),
            ]
        )
    finally:
        cli_module._make_proposer = original_make_proposer

    assert success_code == 0
    assert failure_code == 1

    lines = report_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    second = json.loads(lines[1])
    assert first["succeeded"] is True
    assert second["succeeded"] is False
