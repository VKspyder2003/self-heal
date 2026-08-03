"""Command-line interface for self-heal.

Two subcommands:

    self-heal heal FILE::FUNCTION [--test TEST] [--apply]
        Repair a specific function. FUNCTION may be a bare name or a
        dotted `ClassName.method_name`. Optionally apply the fix back to
        the file on disk.

    self-heal bench [--proposer claude|openai|gemini|litellm] [--model ...]
        Run the benchmark harness from `benchmarks/`.

Examples
--------
    self-heal heal mymod.py::extract_price --test tests/test_mymod.py::test_rupees
    self-heal heal mymod.py::extract_price --apply --proposer openai --model gpt-5
    self-heal bench --proposer gemini --model gemini-2.5-flash
"""

from __future__ import annotations

import argparse
import difflib
import importlib.util
import inspect
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="self-heal",
        description="Automatic repair for failing Python code.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # heal subcommand
    p_heal = sub.add_parser("heal", help="Repair one function.")
    p_heal.add_argument(
        "target",
        help="`path/to/file.py::function_name`, or "
        "`path/to/file.py::ClassName.method_name` for a method",
    )
    p_heal.add_argument(
        "--test",
        action="append",
        default=[],
        help="Test reference `path/to/test.py::test_function`. Can be passed "
        "multiple times. If omitted, self-heal only repairs raised exceptions.",
    )
    p_heal.add_argument(
        "--proposer",
        default="claude",
        choices=["claude", "openai", "gemini", "litellm"],
    )
    p_heal.add_argument("--model", default=None)
    p_heal.add_argument("--attempts", type=int, default=3)
    p_heal.add_argument(
        "--apply",
        action="store_true",
        help="Write the proposed fix back to the source file.",
    )
    p_heal.add_argument(
        "--report",
        type=Path,
        help="Write a JSON report of the repair result to the given path.",
    )
    p_heal.add_argument(
        "--safety",
        default="moderate",
        choices=["off", "moderate", "strict"],
    )

    # bench subcommand
    p_bench = sub.add_parser("bench", help="Run the benchmark harness.")
    p_bench.add_argument("--proposer", default="claude")
    p_bench.add_argument("--model", default=None)
    p_bench.add_argument("--attempts", type=int, default=3)
    p_bench.add_argument("--tasks", default=None)
    p_bench.add_argument("--suite", default="default", choices=["default", "quixbugs"])

    # revert subcommand
    p_revert = sub.add_parser(
        "revert",
        help="Restore files from .heal-backup backups, or clean backups.",
    )
    p_revert.add_argument(
        "path",
        nargs="?",
        help="Path to restore from '<path>.heal-backup'.",
    )
    p_revert.add_argument(
        "--all",
        action="store_true",
        help="Restore every *.heal-backup under current working directory.",
    )
    p_revert.add_argument(
        "--clean",
        action="store_true",
        help="Delete every *.heal-backup under current working directory without restoring.",
    )
    p_revert.add_argument(
        "--force",
        action="store_true",
        help="Overwrite even if target appears modified since backup creation.",
    )

    # cache subcommand
    p_cache = sub.add_parser(
        "cache",
        help="Manage the repair cache database.",
    )
    p_cache.add_argument(
        "--path",
        default=".self_heal_cache.db",
        help="Path to the SQLite cache database file (default: .self_heal_cache.db).",
    )
    p_cache.add_argument(
        "--stats",
        action="store_true",
        help="Print cache database statistics.",
    )
    p_cache.add_argument(
        "--prune",
        action="store_true",
        help="Prune expired or excess cache entries.",
    )
    p_cache.add_argument(
        "--older-than",
        metavar="DAYS",
        type=int,
        default=None,
        help="Prune entries older than this number of days (takes priority for the prune operation).",
    )
    p_cache.add_argument(
        "--max-age-days",
        type=int,
        default=None,
        help="Configure the maximum age of cache entries in days for this operation.",
    )
    p_cache.add_argument(
        "--max-entries",
        type=int,
        default=None,
        help="Configure the maximum number of entries to retain in the cache for this operation.",
    )

    args = parser.parse_args(argv)

    if args.cmd == "heal":
        return _cmd_heal(args)
    if args.cmd == "bench":
        return _cmd_bench(args)
    if args.cmd == "revert":
        return _cmd_revert(args)
    if args.cmd == "cache":
        if not args.stats and not args.prune:
            parser.error("At least one of --stats or --prune must be specified.")
        if args.older_than is not None and not args.prune:
            parser.error("--older-than requires --prune.")
        return _cmd_cache(args)
    return 1


# ---------------------------------------------------------------------------
# cache
# ---------------------------------------------------------------------------


def _cmd_cache(args) -> int:
    path = Path(args.path)
    from datetime import datetime, timedelta, timezone

    from self_heal.cache import RepairCache

    if args.older_than is not None and args.older_than <= 0:
        print("Error: --older-than must be a positive integer.", file=sys.stderr)
        return 2

    try:
        cache = RepairCache(
            path,
            max_age_days=args.max_age_days,
            max_entries=args.max_entries,
        )
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2

    try:
        if args.prune:
            older_than = None
            if args.older_than is not None:
                older_than = datetime.now(timezone.utc) - timedelta(days=args.older_than)
            removed = cache.prune(older_than=older_than)
            print(f"Pruned {removed} entries from the cache.")

        if args.stats:
            stats = cache.stats()
            print(f"Cache Path:         {stats['path']}")
            print(f"Total Entries:      {stats['entries']}")
            print(f"Successful Entries: {stats['successful_entries']}")
            print(f"Total Hits:         {stats['total_hits']}")
            print(f"Max Age (Days):     {stats['max_age_days']}")
            print(f"Max Entries Limit:  {stats['max_entries']}")
        return 0
    finally:
        cache.close()


# ---------------------------------------------------------------------------
# heal
# ---------------------------------------------------------------------------


def _cmd_heal(args) -> int:
    file_part, _, fn_name = args.target.partition("::")
    if not file_part or not fn_name:
        print("target must be 'path/to/file.py::function_name'", file=sys.stderr)
        return 2

    src_path = Path(file_part).resolve()
    if not src_path.exists():
        print(f"file not found: {src_path}", file=sys.stderr)
        return 2

    module = _load_module_from_path(src_path)
    resolved = _resolve_target(module, fn_name)
    if resolved is None:
        print(f"function '{fn_name}' not found in {src_path}", file=sys.stderr)
        return 2
    owner, attr_name, target_fn = resolved

    test_callables = []
    for ref in args.test:
        t_file, _, t_name = ref.partition("::")
        if not t_file or not t_name:
            print(f"invalid --test {ref!r}", file=sys.stderr)
            return 2
        t_mod = _load_module_from_path(Path(t_file).resolve())
        t_fn = getattr(t_mod, t_name, None)
        if t_fn is None:
            print(f"test '{t_name}' not found in {t_file}", file=sys.stderr)
            return 2
        test_callables.append(_wrap_pytest_test(owner, attr_name, t_fn))

    proposer = _make_proposer(args.proposer, args.model)
    from self_heal import RepairLoop
    from self_heal.safety import SafetyConfig

    loop = RepairLoop(
        max_attempts=args.attempts,
        proposer=proposer,
        safety=SafetyConfig(level=args.safety),
        verbose=True,
    )
    result = loop.run(target_fn, tests=test_callables or None)

    if args.report:
        _write_report(args.report, result)

    if not result.succeeded:
        print(
            f"\n✗ self-heal could not repair {args.target} after {result.total_attempts} attempts",
            file=sys.stderr,
        )
        if result.attempts:
            last = result.attempts[-1].failure
            print(f"  last failure: {last.error_type}: {last.message}", file=sys.stderr)
        return 1

    winning = next(
        (a.proposed_source for a in reversed(result.attempts) if a.proposed_source),
        None,
    )
    if winning is None:
        print(f"\n✓ {args.target} already passes; no repair needed.")
        return 0

    original_source = inspect.getsource(target_fn)
    print(f"\n✓ repaired {args.target} in {result.total_attempts} attempts\n")
    print(_format_diff(original_source, winning))

    if args.apply:
        from self_heal._patch import PatchError, apply_function_patch, is_git_dirty

        if is_git_dirty(src_path):
            print(
                f"error: {src_path} has uncommitted changes. "
                "Commit or stash your changes before using --apply.",
                file=sys.stderr,
            )
            return 1
        try:
            patched = apply_function_patch(src_path, fn_name, original_source, winning)
        except PatchError as exc:
            print(f"error: patch failed: {exc}", file=sys.stderr)
            return 1
        where = (
            f" (backup: {patched.backup_path.name})"
            if patched.backup_path is not None
            else " (no backup written)"
        )
        print(f"\nApplied patch to {src_path}{where}.")
        for note in patched.notes:
            print(f"  note: {note}")

    return 0


# ---------------------------------------------------------------------------
# bench
# ---------------------------------------------------------------------------


def _cmd_bench(args) -> int:
    # Delegate to the existing benchmark script.
    sys.argv = ["benchmarks/run.py"]
    if args.proposer:
        sys.argv += ["--proposer", args.proposer]
    if args.model:
        sys.argv += ["--model", args.model]
    if args.attempts:
        sys.argv += ["--attempts", str(args.attempts)]
    if args.tasks:
        sys.argv += ["--tasks", args.tasks]
    if getattr(args, "suite", None) and args.suite != "default":
        sys.argv += ["--suite", args.suite]

    sys.path.insert(0, str(Path.cwd()))
    try:
        from benchmarks.run import main as bench_main  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        print(
            "benchmarks/ not found. Run this from a self-heal checkout, or "
            "copy benchmarks/ to your project.",
            file=sys.stderr,
        )
        return 2
    return bench_main()

# ---------------------------------------------------------------------------
# revert
# ---------------------------------------------------------------------------

def _cmd_revert(args) -> int:
    modes = [bool(args.path), bool(args.all), bool(args.clean)]
    if sum(modes) != 1:
        print(
            "Error: choose exactly one mode: PATH, --all, or --clean.",
            file=sys.stderr,
        )
        return 2

    # Mode 1: single path restore
    if args.path:
        target = Path(args.path)
        backup = _backup_path_for(target)

        restored, msg = _restore_one_backup(target, backup, force=args.force)
        stream = sys.stdout if restored else sys.stderr
        print(msg, file=stream)
        return 0 if restored else 1

    # Mode 2 / 3: tree walk
    backups = list(_iter_backups_under_cwd(include_numbered=args.clean))
    if not backups:
        if args.clean:
            print("Deleted 0 backup(s).")
        else:
            print("Restored 0 backup(s), skipped 0.")
        return 0

    if args.clean:
        deleted = 0
        for backup in backups:
            backup.unlink(missing_ok=False)
            deleted += 1
        print(f"Deleted {deleted} backup(s).")
        return 0

    # --all restore
    restored_count = 0
    skipped_count = 0
    for backup in backups:
        target = _target_from_backup(backup)
        restored, msg = _restore_one_backup(target, backup, force=args.force)
        if restored:
            restored_count += 1
            print(msg)
        else:
            skipped_count += 1
            print(msg, file=sys.stderr)

    print(f"Restored {restored_count} backup(s), skipped {skipped_count}.")
    return 0 if restored_count > 0 or skipped_count == 0 else 1


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _load_module_from_path(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return mod


def _resolve_target(
    module: ModuleType, dotted: str
) -> tuple[ModuleType | type, str, Any] | None:
    """Resolve `function` or `Class.method` against `module`.

    Returns `(owner, attr_name, function)` where `owner` is the object the
    function is bound to (the module itself, or the class for a method),
    or None if any part of the path is missing.
    """
    *containers, attr_name = dotted.split(".")
    owner = module
    for part in containers:
        owner = getattr(owner, part, None)
        if owner is None:
            return None
    fn = getattr(owner, attr_name, None)
    if fn is None:
        return None
    return owner, attr_name, fn


def _wrap_pytest_test(
    owner: ModuleType | type, attr_name: str, test_fn: Callable[[], Any]
) -> Callable[[Callable[..., Any]], None]:
    """Wrap a pytest-style test so self-heal can use it as a verifier.

    Replaces the target function on its owner and, for module-level
    functions, wherever else it is bound in the running interpreter (not
    just in its defining module), runs the test, then restores the
    original references. A method only needs its class patched, since
    every reference to the class sees the same object.

    The attribute is captured with `getattr_static` and restored as
    stored, because plain `getattr` unwraps a `staticmethod` or
    `classmethod`: setting the unwrapped function back would leave the
    class permanently mis-bound for the rest of the process. The candidate
    is re-wrapped in the same descriptor for the same reason.
    """
    try:
        original = inspect.getattr_static(owner, attr_name)
    except AttributeError:
        # Attribute is synthesised (module `__getattr__`, metaclass); there
        # is no stored descriptor to preserve.
        original = getattr(owner, attr_name)

    def as_stored(fn: Callable[..., Any]) -> Any:
        """Wrap `fn` in whatever descriptor the original was stored as."""
        if isinstance(original, staticmethod):
            return staticmethod(fn)
        if isinstance(original, classmethod):
            return classmethod(fn)
        return fn

    def verify(candidate_fn):
        patched: list[tuple[Any, Any]] = [(owner, original)]
        setattr(owner, attr_name, as_stored(candidate_fn))
        skipped: list[str] = []
        if isinstance(owner, ModuleType):
            for mod in list(sys.modules.values()):
                if mod is None or mod is owner:
                    continue
                try:
                    if getattr(mod, attr_name, None) is original:
                        patched.append((mod, original))
                        setattr(mod, attr_name, candidate_fn)
                except (AttributeError, ImportError):
                    skipped.append(getattr(mod, "__name__", repr(mod)))
                    continue
        if skipped:
            # A module that raises on attribute access may still hold a
            # reference to the original; say so rather than let the test
            # silently verify against unpatched code.
            print(
                f"warning: could not inspect {len(skipped)} module(s) for "
                f"references to '{attr_name}': {', '.join(sorted(skipped)[:5])}",
                file=sys.stderr,
            )
        try:
            test_fn()
        finally:
            for container, orig in patched:
                try:
                    setattr(container, attr_name, orig)
                except Exception as exc:  # noqa: BLE001 - reported, not handled
                    # Leaving a candidate installed silently would make every
                    # later verification test the wrong function.
                    print(
                        f"warning: could not restore '{attr_name}' on "
                        f"{container!r}: {exc}",
                        file=sys.stderr,
                    )

    verify.__name__ = getattr(test_fn, "__name__", "pytest_test")
    return verify


def _make_proposer(kind: str, model: str | None):
    if kind == "claude":
        from self_heal.llm import ClaudeProposer

        return ClaudeProposer(model=model or "claude-sonnet-4-6")
    if kind == "openai":
        from self_heal.llm import OpenAIProposer

        return OpenAIProposer(model=model or "gpt-4o-mini")
    if kind == "gemini":
        from self_heal.llm import GeminiProposer

        return GeminiProposer(model=model or "gemini-2.5-flash")
    if kind == "litellm":
        from self_heal.llm import LiteLLMProposer

        if not model:
            raise SystemExit("--model is required for --proposer litellm")
        return LiteLLMProposer(model=model)
    raise SystemExit(f"unknown proposer: {kind}")


def _write_report(path: Path, result) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if str(path).endswith(".jsonl"):
        with path.open("a", encoding="utf-8") as fh:
            fh.write(result.to_json(separators=(",", ":")))
            fh.write("\n")
        return
    path.write_text(result.to_json(indent=2), encoding="utf-8")


def _format_diff(before: str, after: str) -> str:
    return "\n".join(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile="original",
            tofile="proposed",
            lineterm="",
        )
    )

BACKUP_SUFFIX = ".heal-backup"


def _backup_path_for(target: Path) -> Path:
    return Path(f"{target}{BACKUP_SUFFIX}")


def _target_from_backup(backup: Path) -> Path:
    # "foo.py.heal-backup" -> "foo.py"
    return Path(str(backup)[: -len(BACKUP_SUFFIX)])


def _is_modified_since_backup(target: Path, backup: Path) -> bool:
    """
    True if target appears modified after backup was created.
    We use mtime as safety guard:
      - backup is written at apply-time
      - if target mtime is newer than backup mtime, user likely edited after apply
    """
    if not target.exists():
        return False
    return target.stat().st_mtime > backup.stat().st_mtime


_NUMBERED_BACKUP_RE = re.compile(re.escape(BACKUP_SUFFIX) + r"\.\d+$")


def _iter_backups_under_cwd(include_numbered: bool = False):
    """Yield backup files under the cwd.

    `apply_function_patch` never overwrites an existing backup, so healing
    the same file twice leaves `.heal-backup` (the pristine original)
    alongside `.heal-backup.1`, `.heal-backup.2`, and so on. Restoring
    wants only the pristine copy, but cleaning has to sweep them all or it
    reports success while leaving files behind.
    """
    cwd = Path.cwd()
    for root, _, files in os.walk(cwd):
        root_path = Path(root)
        for name in files:
            if name.endswith(BACKUP_SUFFIX) or (
                include_numbered and _NUMBERED_BACKUP_RE.search(name)
            ):
                yield root_path / name

def _restore_one_backup(target: Path, backup: Path, force: bool) -> tuple[bool, str]:
    """
    Returns (restored, message)
    """
    if not backup.exists():
        return False, f"No backup exists for {target} ({backup})."

    if _is_modified_since_backup(target, backup) and not force:
        return (
            False,
            f"Refusing to restore {target}: file changed since heal apply. "
            f"Use --force to overwrite.",
        )

    backup.replace(target)  # atomic move where possible
    return True, f"Restored {target} from {backup}."


if __name__ == "__main__":
    raise SystemExit(main())
