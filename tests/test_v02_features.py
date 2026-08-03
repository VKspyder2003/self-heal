"""Tests for v0.2 features: cache, safety rails, callbacks, pytest plugin."""

from __future__ import annotations

import pytest

from self_heal import (
    RepairCache,
    RepairEvent,
    RepairLoop,
    SafetyConfig,
    UnsafeProposalError,
    repair,
)
from self_heal.safety import validate
from self_heal.types import Failure


class ScriptedProposer:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def propose(self, system, user):
        self.calls.append((system, user))
        if not self._responses:
            raise RuntimeError("ran out")
        return self._responses.pop(0)


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def test_cache_records_and_replays_successful_repair(tmp_path):
    cache = RepairCache(tmp_path / "cache.db")

    good = "def divide(a, b):\n    return 0 if b == 0 else a / b\n"
    proposer = ScriptedProposer([good])
    loop = RepairLoop(max_attempts=3, proposer=proposer, cache=cache)

    def divide(a, b):
        return a / b

    # First call hits the LLM and populates the cache.
    r1 = loop.run(divide, args=(10, 0))
    assert r1.succeeded
    assert len(proposer.calls) == 1

    # Second call with a FRESH loop + same cache should skip the LLM.
    proposer2 = ScriptedProposer([])
    loop2 = RepairLoop(max_attempts=3, proposer=proposer2, cache=cache)
    r2 = loop2.run(divide, args=(10, 0))
    assert r2.succeeded
    assert proposer2.calls == []  # cached

    stats = cache.stats()
    assert stats["entries"] >= 1
    assert stats["total_hits"] >= 1

    cache.close()


def test_cache_miss_for_different_failure(tmp_path):
    cache = RepairCache(tmp_path / "cache.db")
    fake_a = Failure(kind="exception", error_type="ValueError", message="boom A")
    fake_b = Failure(kind="exception", error_type="ValueError", message="boom B")

    cache.record("def f(): pass", fake_a, "def f(): return 1", True)
    assert cache.lookup("def f(): pass", fake_a) == "def f(): return 1"
    assert cache.lookup("def f(): pass", fake_b) is None

    cache.close()


def test_cache_success_not_overwritten_by_later_failure(tmp_path):
    # A previously cached successful repair must survive a later failed
    # attempt for the same (source, failure) key. Regression test for #46.
    cache = RepairCache(tmp_path / "cache.db")
    fail = Failure(kind="exception", error_type="ValueError", message="boom")
    src = "def f(): pass"

    cache.record(src, fail, "def f(): return 1", succeeded=True)
    cache.record(src, fail, "def f(): return bad", succeeded=False)

    assert cache.lookup(src, fail) == "def f(): return 1"

    cache.close()


def test_cache_failure_upgraded_by_later_success(tmp_path):
    # A failed entry should still be replaced when a success arrives.
    cache = RepairCache(tmp_path / "cache.db")
    fail = Failure(kind="exception", error_type="ValueError", message="boom")
    src = "def f(): pass"

    cache.record(src, fail, "def f(): return bad", succeeded=False)
    assert cache.lookup(src, fail) is None

    cache.record(src, fail, "def f(): return 1", succeeded=True)
    assert cache.lookup(src, fail) == "def f(): return 1"

    cache.close()


def test_cache_validation_raises_error(tmp_path):
    with pytest.raises(ValueError, match="max_age_days must be > 0"):
        RepairCache(tmp_path / "cache.db", max_age_days=0)
    with pytest.raises(ValueError, match="max_age_days must be > 0"):
        RepairCache(tmp_path / "cache.db", max_age_days=-5)
    with pytest.raises(ValueError, match="max_entries must be > 0"):
        RepairCache(tmp_path / "cache.db", max_entries=0)
    with pytest.raises(ValueError, match="max_entries must be > 0"):
        RepairCache(tmp_path / "cache.db", max_entries=-10)


def test_cache_stats_includes_limits(tmp_path):
    cache = RepairCache(tmp_path / "cache.db", max_age_days=30, max_entries=50)
    stats = cache.stats()
    assert stats["max_age_days"] == 30
    assert stats["max_entries"] == 50
    cache.close()


def test_cache_default_unbounded_does_not_prune(tmp_path):
    cache = RepairCache(tmp_path / "cache.db")
    assert cache.max_age_days is None
    assert cache.max_entries is None

    # Insert multiple entries and verify nothing is pruned
    fail = Failure(kind="exception", error_type="ValueError", message="boom")
    for i in range(10):
        cache.record(f"def f{i}(): pass", fail, f"def f{i}(): return {i}", succeeded=True)

    stats = cache.stats()
    assert stats["entries"] == 10

    # Manual prune should do nothing
    removed = cache.prune()
    assert removed == 0
    assert cache.stats()["entries"] == 10
    cache.close()


def test_cache_prune_returns_deleted_count(tmp_path):
    cache = RepairCache(tmp_path / "cache.db")
    fail = Failure(kind="exception", error_type="ValueError", message="boom")
    cache.record("def f1(): pass", fail, "def f1(): return 1", succeeded=True)
    cache.record("def f2(): pass", fail, "def f2(): return 2", succeeded=True)

    # Pruning everything older than now (which matches both)
    from datetime import datetime, timedelta, timezone
    future_date = datetime.now(timezone.utc) + timedelta(hours=1)
    removed = cache.prune(older_than=future_date)
    assert removed == 2

    stats = cache.stats()
    assert stats["entries"] == 0
    cache.close()


def test_cache_prune_by_age(tmp_path):
    # Set TTL to 5 days
    cache = RepairCache(tmp_path / "cache.db", max_age_days=5)
    fail = Failure(kind="exception", error_type="ValueError", message="boom")

    # Record two entries
    cache.record("def f1(): pass", fail, "def f1(): return 1", succeeded=True)
    cache.record("def f2(): pass", fail, "def f2(): return 2", succeeded=True)

    # Backdate f1 to 10 days ago
    from datetime import datetime, timedelta, timezone
    past_date = datetime.now(timezone.utc) - timedelta(days=10)
    sh1 = cache._source_hash("def f1(): pass")
    cache._conn.execute(
        "UPDATE repairs SET created_at = ? WHERE source_hash = ?",
        (past_date.isoformat(), sh1)
    )
    cache._conn.commit()

    # Run manual prune, should remove f1
    removed = cache.prune()
    assert removed == 1

    # Verify f2 remains but f1 is gone
    assert cache.lookup("def f2(): pass", fail) == "def f2(): return 2"
    assert cache.lookup("def f1(): pass", fail) is None
    cache.close()


def test_cache_prune_by_max_entries_with_tiebreaker(tmp_path):
    # Open cache with no limits first to insert 5 entries without auto-evicting
    cache = RepairCache(tmp_path / "cache.db")
    fail = Failure(kind="exception", error_type="ValueError", message="boom")

    # Insert 5 entries, manually set sequential created_at to verify deterministic ordering
    from datetime import datetime, timedelta, timezone
    base_time = datetime.now(timezone.utc) - timedelta(hours=10)

    # Insert f1, f2, f3, f4, f5
    for i in range(1, 6):
        src = f"def f{i}(): pass"
        cache.record(src, fail, f"def f{i}(): return {i}", succeeded=True)
        sh = cache._source_hash(src)
        # Offset time: f1 oldest, f5 newest
        entry_time = base_time + timedelta(minutes=i)
        cache._conn.execute(
            "UPDATE repairs SET created_at = ? WHERE source_hash = ?",
            (entry_time.isoformat(), sh)
        )
    cache._conn.commit()
    cache.close()

    # Open with cap set to 3 entries
    cache_with_limits = RepairCache(tmp_path / "cache.db", max_entries=3)

    # Prune should keep 3 newest (f3, f4, f5) and remove 2 oldest (f1, f2)
    removed = cache_with_limits.prune()
    assert removed == 2

    assert cache_with_limits.lookup("def f5(): pass", fail) == "def f5(): return 5"
    assert cache_with_limits.lookup("def f4(): pass", fail) == "def f4(): return 4"
    assert cache_with_limits.lookup("def f3(): pass", fail) == "def f3(): return 3"
    assert cache_with_limits.lookup("def f2(): pass", fail) is None
    assert cache_with_limits.lookup("def f1(): pass", fail) is None
    cache_with_limits.close()

    # Let's test rowid tiebreaker. Close the previous cache, then open a new one with no limits.
    # Insert two entries with the exact same timestamp
    # f6 and f7 with identical created_at. f6 is inserted first (smaller rowid), f7 is inserted second (larger rowid).
    cache_no_limits = RepairCache(tmp_path / "cache.db")
    same_time = datetime.now(timezone.utc)
    cache_no_limits.record("def f6(): pass", fail, "def f6(): return 6", succeeded=True)
    cache_no_limits.record("def f7(): pass", fail, "def f7(): return 7", succeeded=True)

    sh6 = cache_no_limits._source_hash("def f6(): pass")
    sh7 = cache_no_limits._source_hash("def f7(): pass")
    cache_no_limits._conn.execute(
        "UPDATE repairs SET created_at = ? WHERE source_hash IN (?, ?)",
        (same_time.isoformat(), sh6, sh7)
    )
    cache_no_limits._conn.commit()
    cache_no_limits.close()

    # Open cache with max_entries=1 (should keep the one with larger rowid, which is f7)
    cache_one = RepairCache(tmp_path / "cache.db", max_entries=1)
    removed = cache_one.prune()
    # stats show total entries before prune is 5 (f3, f4, f5, f6, f7)
    # Pruning down to 1 should remove 4 entries
    assert removed == 4

    assert cache_one.lookup("def f7(): pass", fail) == "def f7(): return 7"
    assert cache_one.lookup("def f6(): pass", fail) is None
    cache_one.close()


def test_cache_combined_retention_policy(tmp_path):
    # Setup cache with no limits first to insert records manually
    cache = RepairCache(tmp_path / "cache.db")
    fail = Failure(kind="exception", error_type="ValueError", message="boom")

    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc)

    # f1: 10 days ago (expired)
    cache.record("def f1(): pass", fail, "def f1(): return 1", succeeded=True)
    sh1 = cache._source_hash("def f1(): pass")
    cache._conn.execute("UPDATE repairs SET created_at = ? WHERE source_hash = ?", ((now - timedelta(days=10)).isoformat(), sh1))

    # f2: 2 days ago (valid but older than f3/f4)
    cache.record("def f2(): pass", fail, "def f2(): return 2", succeeded=True)
    sh2 = cache._source_hash("def f2(): pass")
    cache._conn.execute("UPDATE repairs SET created_at = ? WHERE source_hash = ?", ((now - timedelta(days=2)).isoformat(), sh2))

    # f3: 1 day ago (valid)
    cache.record("def f3(): pass", fail, "def f3(): return 3", succeeded=True)
    sh3 = cache._source_hash("def f3(): pass")
    cache._conn.execute("UPDATE repairs SET created_at = ? WHERE source_hash = ?", ((now - timedelta(days=1)).isoformat(), sh3))

    # f4: now (valid, newest)
    cache.record("def f4(): pass", fail, "def f4(): return 4", succeeded=True)
    sh4 = cache._source_hash("def f4(): pass")
    cache._conn.execute("UPDATE repairs SET created_at = ? WHERE source_hash = ?", (now.isoformat(), sh4))

    cache._conn.commit()
    cache.close()

    # Re-open with limits: 5 days limit, max 2 entries
    cache_with_limits = RepairCache(tmp_path / "cache.db", max_age_days=5, max_entries=2)

    # Prune should delete f1 (expired) and f2 (size limit exceeded, keeping f3, f4)
    removed = cache_with_limits.prune()
    assert removed == 2

    assert cache_with_limits.lookup("def f4(): pass", fail) == "def f4(): return 4"
    assert cache_with_limits.lookup("def f3(): pass", fail) == "def f3(): return 3"
    assert cache_with_limits.lookup("def f2(): pass", fail) is None
    assert cache_with_limits.lookup("def f1(): pass", fail) is None
    cache_with_limits.close()


def test_cache_auto_eviction_on_write(tmp_path):
    # Set cap to 2 entries
    cache = RepairCache(tmp_path / "cache.db", max_entries=2)
    fail = Failure(kind="exception", error_type="ValueError", message="boom")

    # Insert 3 entries. Each write should trigger auto-pruning.
    cache.record("def f1(): pass", fail, "def f1(): return 1", succeeded=True)
    assert cache.stats()["entries"] == 1

    cache.record("def f2(): pass", fail, "def f2(): return 2", succeeded=True)
    assert cache.stats()["entries"] == 2

    # This write exceeds max_entries = 2, so oldest (f1) is evicted during write
    cache.record("def f3(): pass", fail, "def f3(): return 3", succeeded=True)
    assert cache.stats()["entries"] == 2

    assert cache.lookup("def f3(): pass", fail) == "def f3(): return 3"
    assert cache.lookup("def f2(): pass", fail) == "def f2(): return 2"
    assert cache.lookup("def f1(): pass", fail) is None
    cache.close()


# ---------------------------------------------------------------------------
# Safety rails
# ---------------------------------------------------------------------------


def test_safety_blocks_eval():
    with pytest.raises(UnsafeProposalError):
        validate(
            "def f(x):\n    return eval(x)\n",
            SafetyConfig(level="moderate"),
        )


def test_safety_blocks_subprocess_import():
    with pytest.raises(UnsafeProposalError):
        validate(
            "import subprocess\ndef f():\n    subprocess.run(['ls'])\n",
            SafetyConfig(level="moderate"),
        )


def test_safety_blocks_os_system():
    with pytest.raises(UnsafeProposalError):
        validate(
            "import os\ndef f():\n    os.system('rm -rf /')\n",
            SafetyConfig(level="moderate"),
        )


def test_safety_allows_safe_code():
    validate(
        "import re\ndef f(s):\n    return re.sub(r'\\s+', ' ', s)\n",
        SafetyConfig(level="moderate"),
    )


def test_safety_strict_blocks_non_whitelisted_imports():
    with pytest.raises(UnsafeProposalError):
        validate(
            "import urllib.request\ndef f():\n    pass\n",
            SafetyConfig(level="strict"),
        )


def test_safety_strict_allows_whitelisted_stdlib():
    validate(
        "import math\ndef f(x):\n    return math.sqrt(x)\n",
        SafetyConfig(level="strict"),
    )


def test_safety_off_allows_everything():
    validate(
        "import subprocess\ndef f():\n    subprocess.run(['ls'])\n",
        SafetyConfig(level="off"),
    )


def test_loop_rejects_unsafe_proposal_and_records_error():
    unsafe = "import subprocess\ndef broken():\n    subprocess.run(['ls'])\n"
    fallback = "def broken():\n    return 0\n"
    proposer = ScriptedProposer([unsafe, fallback])
    loop = RepairLoop(
        max_attempts=3,
        proposer=proposer,
        safety=SafetyConfig(level="moderate"),
    )

    def broken():
        raise ValueError("boom")

    result = loop.run(broken)

    assert result.succeeded is True
    assert result.final_value == 0
    assert "safety:" in (result.attempts[0].error_after_repair or "")


# ---------------------------------------------------------------------------
# Event callbacks
# ---------------------------------------------------------------------------


def test_on_event_fires_for_complete_repair():
    repaired = "def divide(a, b):\n    return 0 if b == 0 else a / b\n"
    proposer = ScriptedProposer([repaired])
    events: list[RepairEvent] = []

    loop = RepairLoop(
        max_attempts=3,
        proposer=proposer,
        on_event=events.append,
    )

    def divide(a, b):
        return a / b

    loop.run(divide, args=(10, 0))

    types = [e.type for e in events]
    assert "attempt_start" in types
    assert "attempt_failed" in types
    assert "propose_start" in types
    assert "propose_complete" in types
    assert "install_success" in types
    assert "verify_success" in types
    assert "repair_succeeded" in types


def test_on_event_fires_cache_miss(tmp_path):
    cache = RepairCache(tmp_path / "cache.db")

    events: list[RepairEvent] = []
    proposer = ScriptedProposer(
        ["def divide(a, b):\n    return 0 if b == 0 else a / b\n"]
    )
    loop = RepairLoop(
        max_attempts=3,
        proposer=proposer,
        cache=cache,
        on_event=events.append,
    )

    def divide(a, b):
        return a / b

    loop.run(divide, args=(10, 0))
    types = [e.type for e in events]
    assert "cache_miss" in types

    cache.close()


def test_on_event_is_robust_to_observer_errors():
    """A buggy callback must not crash the repair loop."""
    repaired = "def f(x):\n    return 1\n"
    proposer = ScriptedProposer([repaired])

    def bad_callback(event):
        raise RuntimeError("observer buggy")

    loop = RepairLoop(max_attempts=3, proposer=proposer, on_event=bad_callback)

    def f(x):
        raise ValueError("boom")

    result = loop.run(f, args=(1,))
    assert result.succeeded is True


# ---------------------------------------------------------------------------
# Decorator-level integration
# ---------------------------------------------------------------------------


def test_repair_decorator_accepts_safety_string():
    repaired = "def f(x):\n    return 1\n"
    proposer = ScriptedProposer([repaired])

    @repair(max_attempts=3, proposer=proposer, safety="moderate")
    def f(x):
        raise ValueError("boom")

    assert f(1) == 1


def test_repair_decorator_accepts_cache_path(tmp_path):
    repaired = "def f(x):\n    return 1\n"
    proposer = ScriptedProposer([repaired])

    @repair(
        max_attempts=3,
        proposer=proposer,
        cache_path=tmp_path / "c.db",
    )
    def f(x):
        raise ValueError("boom")

    assert f(1) == 1
    assert f.repair_loop.cache is not None
    f.repair_loop.cache.close()
