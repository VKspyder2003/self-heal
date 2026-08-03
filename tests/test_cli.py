"""CLI integration tests."""

from __future__ import annotations

import json
import time
from pathlib import Path

from self_heal import cli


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


def test_revert_path_happy_path(tmp_path, capsys):
    target = tmp_path / "a.py"
    backup = tmp_path / "a.py.heal-backup"

    target.write_text("healed\n", encoding="utf-8")
    backup.write_text("original\n", encoding="utf-8")

    rc = cli.main(["revert", str(target)])
    out = capsys.readouterr()

    assert rc == 0
    assert target.read_text(encoding="utf-8") == "original\n"
    assert not backup.exists()
    assert "Restored" in out.out


def test_revert_path_refuses_when_modified_since_patch(tmp_path, capsys):
    target = tmp_path / "b.py"
    backup = tmp_path / "b.py.heal-backup"

    # backup created first (apply-time artifact)
    backup.write_text("original\n", encoding="utf-8")
    time.sleep(1.1)  # ensure mtime delta on coarse filesystems
    target.write_text("user edited after apply\n", encoding="utf-8")

    rc = cli.main(["revert", str(target)])
    out = capsys.readouterr()

    assert rc == 1
    assert backup.exists()
    assert target.exists()
    assert "Use --force" in out.err


def test_revert_path_force_overrides_modified_check(tmp_path, capsys):
    target = tmp_path / "c.py"
    backup = tmp_path / "c.py.heal-backup"

    backup.write_text("original\n", encoding="utf-8")
    time.sleep(1.1)
    target.write_text("edited\n", encoding="utf-8")

    rc = cli.main(["revert", str(target), "--force"])
    out = capsys.readouterr()

    assert rc == 0
    assert target.read_text(encoding="utf-8") == "original\n"
    assert not backup.exists()
    assert "Restored" in out.out


def test_revert_missing_backup_errors(tmp_path, capsys):
    target = tmp_path / "missing.py"
    target.write_text("x\n", encoding="utf-8")

    rc = cli.main(["revert", str(target)])
    out = capsys.readouterr()

    assert rc == 1
    assert "No backup exists" in out.err


def test_revert_clean_deletes_backups(tmp_path, monkeypatch, capsys):
    (tmp_path / "x.py.heal-backup").write_text("x\n", encoding="utf-8")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "y.py.heal-backup").write_text("y\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    rc = cli.main(["revert", "--clean"])
    out = capsys.readouterr()

    assert rc == 0
    assert "Deleted 2 backup(s)." in out.out
    assert not (tmp_path / "x.py.heal-backup").exists()
    assert not (tmp_path / "nested" / "y.py.heal-backup").exists()


def test_revert_all_restores_and_reports_counts(tmp_path, monkeypatch, capsys):
    # restorable
    t1 = tmp_path / "ok.py"
    b1 = tmp_path / "ok.py.heal-backup"
    t1.write_text("healed\n", encoding="utf-8")
    b1.write_text("orig\n", encoding="utf-8")

    # should be skipped (target newer than backup)
    b2 = tmp_path / "skip.py.heal-backup"
    b2.write_text("orig2\n", encoding="utf-8")
    time.sleep(1.1)
    t2 = tmp_path / "skip.py"
    t2.write_text("edited\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    rc = cli.main(["revert", "--all"])
    out = capsys.readouterr()

    assert rc == 0  # command succeeded with partial restore
    assert t1.read_text(encoding="utf-8") == "orig\n"
    assert not b1.exists()

    assert b2.exists()  # skipped
    assert "skipped 1" in out.out.lower() or "skipped 1" in out.err.lower()


def test_revert_clean_also_deletes_numbered_backups(tmp_path, monkeypatch, capsys):
    """Healing the same file twice leaves `.heal-backup.1` next to the
    pristine `.heal-backup`. Cleaning must sweep both or it reports
    success while leaving files on disk."""
    (tmp_path / "x.py.heal-backup").write_text("pristine\n", encoding="utf-8")
    (tmp_path / "x.py.heal-backup.1").write_text("once-healed\n", encoding="utf-8")
    (tmp_path / "x.py.heal-backup.2").write_text("twice-healed\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    rc = cli.main(["revert", "--clean"])
    out = capsys.readouterr()

    assert rc == 0
    assert "Deleted 3 backup(s)." in out.out
    assert not list(tmp_path.glob("*.heal-backup*"))


def test_revert_all_restores_only_the_pristine_backup(tmp_path, monkeypatch, capsys):
    """`.heal-backup` holds the original source; the numbered siblings are
    intermediate states. Restoring must pick the pristine one and leave the
    others alone rather than restoring whichever it walked into first."""
    target = tmp_path / "x.py"
    target.write_text("twice-healed\n", encoding="utf-8")
    (tmp_path / "x.py.heal-backup").write_text("pristine\n", encoding="utf-8")
    (tmp_path / "x.py.heal-backup.1").write_text("once-healed\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    rc = cli.main(["revert", "--all", "--force"])
    out = capsys.readouterr()

    assert rc == 0
    assert "Restored 1 backup(s)" in out.out
    assert target.read_text(encoding="utf-8") == "pristine\n"
    assert (tmp_path / "x.py.heal-backup.1").exists()


def test_cli_cache_stats_and_default(tmp_path, capsys):
    from self_heal.cli import main
    cache_path = tmp_path / "cache_cli_stats.db"

    # Run stats explicitly (should display 0 entries and None limits)
    rc = main(["cache", "--path", str(cache_path), "--stats"])
    assert rc == 0
    out = capsys.readouterr()
    assert "Total Entries:      0" in out.out
    assert "Total Hits:         0" in out.out
    assert "Max Age (Days):     None" in out.out
    assert "Max Entries Limit:  None" in out.out

    # Add a mock entry
    from self_heal import RepairCache
    from self_heal.types import Failure
    cache = RepairCache(cache_path)
    fail = Failure(kind="exception", error_type="ValueError", message="boom")
    cache.record("def f(): pass", fail, "def f(): return 1", succeeded=True)
    cache.close()

    # Run stats explicitly again
    rc = main(["cache", "--path", str(cache_path), "--stats"])
    assert rc == 0
    out = capsys.readouterr()
    assert "Total Entries:      1" in out.out
    assert "Successful Entries: 1" in out.out


def test_cli_cache_requires_action(tmp_path):
    import pytest

    from self_heal.cli import main
    cache_path = tmp_path / "cache_cli_req.db"

    # Running with no action should raise SystemExit with code 2
    with pytest.raises(SystemExit) as excinfo:
        main(["cache", "--path", str(cache_path)])
    assert excinfo.value.code == 2

    # Running with --older-than but without --prune should raise SystemExit with code 2
    with pytest.raises(SystemExit) as excinfo:
        main(["cache", "--path", str(cache_path), "--older-than", "5"])
    assert excinfo.value.code == 2


def test_cli_cache_validation_errors(tmp_path, capsys):
    from self_heal.cli import main
    cache_path = tmp_path / "cache_cli_val.db"

    # Test invalid --max-age-days
    rc = main(["cache", "--path", str(cache_path), "--stats", "--max-age-days", "0"])
    assert rc == 2
    out = capsys.readouterr()
    assert "Error: max_age_days must be > 0" in out.out or "Error: max_age_days must be > 0" in out.err

    # Test invalid --max-entries
    rc = main(["cache", "--path", str(cache_path), "--stats", "--max-entries", "-1"])
    assert rc == 2
    out = capsys.readouterr()
    assert "Error: max_entries must be > 0" in out.out or "Error: max_entries must be > 0" in out.err


def test_cli_cache_max_age_days_pruning(tmp_path, capsys):
    from self_heal.cli import main
    cache_path = tmp_path / "cache_cli_age_prune.db"

    # Initialize cache and insert entries
    from datetime import datetime, timedelta, timezone

    from self_heal import RepairCache
    from self_heal.types import Failure

    cache = RepairCache(cache_path)
    fail = Failure(kind="exception", error_type="ValueError", message="boom")
    cache.record("def f1(): pass", fail, "def f1(): return 1", succeeded=True)
    cache.record("def f2(): pass", fail, "def f2(): return 2", succeeded=True)

    # Backdate f1 to 10 days ago
    past_date = datetime.now(timezone.utc) - timedelta(days=10)
    sh1 = cache._source_hash("def f1(): pass")
    cache._conn.execute(
        "UPDATE repairs SET created_at = ? WHERE source_hash = ?",
        (past_date.isoformat(), sh1)
    )
    cache._conn.commit()
    cache.close()

    # Prune with --max-age-days=5 passed through CLI
    rc = main(["cache", "--path", str(cache_path), "--prune", "--max-age-days", "5"])
    assert rc == 0
    out = capsys.readouterr()
    assert "Pruned 1 entries from the cache." in out.out

    # Verify f1 is pruned, f2 remains
    cache = RepairCache(cache_path)
    assert cache.lookup("def f1(): pass", fail) is None
    assert cache.lookup("def f2(): pass", fail) == "def f2(): return 2"
    cache.close()


def test_cli_cache_max_entries_pruning(tmp_path, capsys):
    from self_heal.cli import main
    cache_path = tmp_path / "cache_cli_entries_prune.db"

    # Initialize cache and insert entries
    from datetime import datetime, timedelta, timezone

    from self_heal import RepairCache
    from self_heal.types import Failure

    cache = RepairCache(cache_path)
    fail = Failure(kind="exception", error_type="ValueError", message="boom")

    # Set up timestamps
    base_time = datetime.now(timezone.utc) - timedelta(hours=10)
    for i in range(1, 4):
        src = f"def f{i}(): pass"
        cache.record(src, fail, f"def f{i}(): return {i}", succeeded=True)
        sh = cache._source_hash(src)
        cache._conn.execute(
            "UPDATE repairs SET created_at = ? WHERE source_hash = ?",
            ((base_time + timedelta(minutes=i)).isoformat(), sh)
        )
    cache._conn.commit()
    cache.close()

    # Prune with --max-entries=2 passed through CLI
    rc = main(["cache", "--path", str(cache_path), "--prune", "--max-entries", "2"])
    assert rc == 0
    out = capsys.readouterr()
    assert "Pruned 1 entries from the cache." in out.out

    # Verify oldest f1 is pruned, f2 and f3 remain
    cache = RepairCache(cache_path)
    assert cache.lookup("def f1(): pass", fail) is None
    assert cache.lookup("def f2(): pass", fail) == "def f2(): return 2"
    assert cache.lookup("def f3(): pass", fail) == "def f3(): return 3"
    cache.close()


def test_cli_cache_prune_options(tmp_path, capsys):
    from self_heal.cli import main
    cache_path = tmp_path / "cache_cli_prune.db"

    # Test invalid --older-than
    rc = main(["cache", "--path", str(cache_path), "--prune", "--older-than", "0"])
    assert rc == 2
    out = capsys.readouterr()
    assert "Error: --older-than must be a positive integer." in out.out or "Error: --older-than must be a positive integer." in out.err

    # Test invalid --older-than negative
    rc = main(["cache", "--path", str(cache_path), "--prune", "--older-than", "-5"])
    assert rc == 2
    out = capsys.readouterr()
    assert "Error: --older-than must be a positive integer." in out.out or "Error: --older-than must be a positive integer." in out.err

    # Initialize cache and record entries
    from datetime import datetime, timedelta, timezone

    from self_heal import RepairCache
    from self_heal.types import Failure

    # Set up cache
    cache = RepairCache(cache_path)
    fail = Failure(kind="exception", error_type="ValueError", message="boom")
    cache.record("def f1(): pass", fail, "def f1(): return 1", succeeded=True)
    cache.record("def f2(): pass", fail, "def f2(): return 2", succeeded=True)

    # Backdate f1 to 10 days ago
    past_date = datetime.now(timezone.utc) - timedelta(days=10)
    sh1 = cache._source_hash("def f1(): pass")
    cache._conn.execute(
        "UPDATE repairs SET created_at = ? WHERE source_hash = ?",
        (past_date.isoformat(), sh1)
    )
    cache._conn.commit()
    cache.close()

    # Prune older than 5 days
    rc = main(["cache", "--path", str(cache_path), "--prune", "--older-than", "5"])
    assert rc == 0
    out = capsys.readouterr()
    assert "Pruned 1 entries from the cache." in out.out


def test_cli_cache_combined_prune_and_stats(tmp_path, capsys):
    from self_heal.cli import main
    cache_path = tmp_path / "cache_cli_combined.db"

    from datetime import datetime, timedelta, timezone

    from self_heal import RepairCache
    from self_heal.types import Failure

    # Set up cache
    cache = RepairCache(cache_path)
    fail = Failure(kind="exception", error_type="ValueError", message="boom")
    cache.record("def f1(): pass", fail, "def f1(): return 1", succeeded=True)

    # Backdate f1
    past_date = datetime.now(timezone.utc) - timedelta(days=10)
    sh1 = cache._source_hash("def f1(): pass")
    cache._conn.execute(
        "UPDATE repairs SET created_at = ? WHERE source_hash = ?",
        (past_date.isoformat(), sh1)
    )
    cache._conn.commit()
    cache.close()

    # Run with both --prune and --stats
    rc = main(["cache", "--path", str(cache_path), "--prune", "--older-than", "5", "--stats"])
    assert rc == 0
    out = capsys.readouterr()
    assert "Pruned 1 entries from the cache." in out.out
    assert "Total Entries:      0" in out.out
