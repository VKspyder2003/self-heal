"""Write a repaired function back to its source file.

Locates the target `def`/`async def` with the stdlib `ast` module and
overwrites only that node's line span; lines outside the span are carried
over unchanged. Falls back to textual replacement in two cases: the file
cannot be parsed, or the target name is not found in the parsed tree.
Either way the result is re-parsed before anything is written, so a splice
that produces invalid Python leaves the file alone.

Only the repaired function's own lines are taken from `repaired_source`;
a repair that defines anything alongside it is refused rather than
spliced into the target's enclosing scope. The file's existing line
endings are preserved.

Shared by the `self-heal heal --apply` CLI and the pytest plugin's
`--heal-apply`.
"""

from __future__ import annotations

import ast
import itertools
import shutil
import subprocess
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "PatchError",
    "PatchResult",
    "apply_function_patch",
    "is_git_dirty",
]

_FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


class PatchError(RuntimeError):
    """Raised when the patch cannot be applied safely."""


@dataclass(frozen=True)
class PatchResult:
    """What `apply_function_patch` did.

    `backup_path` is None when no backup was requested, so a caller that
    prints it has to say what it means rather than assuming a file exists.
    `notes` carries anything the caller should tell the user about how the
    written result differs from the repair it was handed.
    """

    src_path: Path
    backup_path: Path | None
    notes: tuple[str, ...] = ()


def apply_function_patch(
    src_path: Path,
    fn_name: str,
    original_source: str,
    repaired_source: str,
    backup: bool = True,
) -> PatchResult:
    """Replace `fn_name` in `src_path` with `repaired_source`.

    `fn_name` may be a bare name (`"parse"`) or a dotted qualified name
    (`"Parser.parse"`). A bare name resolves to the module-level
    definition when one exists, otherwise to a uniquely-named nested
    definition. Ambiguous names raise PatchError rather than guessing.

    Raises PatchError on unrecoverable problems, including a splice that
    would leave the file unparseable; the file is only written once the
    new text is known to parse.
    """
    if not src_path.exists():
        raise PatchError(f"file not found: {src_path}")

    text, newline = _read_source(src_path)
    replaced = _ast_replace(text, fn_name, repaired_source)
    if replaced is None:
        replaced = _textual_replace(text, original_source, repaired_source)
    if replaced is None:
        raise PatchError(
            f"could not locate function '{fn_name}' in {src_path} "
            f"for replacement"
        )
    new_text, notes = replaced

    # Validated here rather than inside the two replacement strategies, so
    # the textual fallback cannot write unparseable code just because it
    # took the path the AST engine couldn't.
    if _parses(text):
        _require_parses(new_text, fn_name)
    else:
        # The file was already unparseable (which is why the fallback ran
        # at all), so a whole-file check would reject every repair. Check
        # the replacement on its own instead.
        _require_parses(textwrap.dedent(repaired_source), fn_name)

    # Back up only once the replacement is known-good, so a failed patch
    # doesn't litter the tree with stale .heal-backup files.
    backup_path = _next_backup_path(src_path) if backup else None
    if backup_path is not None:
        shutil.copy2(src_path, backup_path)

    _write_source(src_path, new_text, newline)
    return PatchResult(src_path=src_path, backup_path=backup_path, notes=tuple(notes))


def _read_source(src_path: Path) -> tuple[str, str]:
    """Return `(text, newline)`, with `text` normalised to `\\n` endings.

    Read with `newline=""` so Python's universal-newline translation
    doesn't quietly restyle the file: `read_text`/`write_text` turn an
    LF-only file into CRLF on Windows and a CRLF file into LF on POSIX,
    which shows up as an unrequested whole-file diff. Processing happens
    on `\\n` throughout and `_write_source` puts the original endings back.
    """
    with src_path.open("r", encoding="utf-8", newline="") as fh:
        raw = fh.read()
    newline = "\r\n" if "\r\n" in raw else "\n"
    return raw.replace("\r\n", "\n"), newline


def _write_source(src_path: Path, text: str, newline: str) -> None:
    """Write `text` back, restoring `newline` endings verbatim."""
    if newline != "\n":
        text = text.replace("\n", newline)
    with src_path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(text)


def _parses(text: str) -> bool:
    """True if `text` is syntactically valid Python."""
    try:
        ast.parse(text)
    except SyntaxError:
        return False
    return True


def _require_parses(text: str, fn_name: str) -> None:
    """Raise PatchError unless `text` is valid Python."""
    try:
        ast.parse(text)
    except SyntaxError as exc:
        raise PatchError(
            f"patching '{fn_name}' produced invalid Python ({exc}); "
            f"file left unchanged"
        ) from exc


def _next_backup_path(src_path: Path) -> Path:
    """First unused `.heal-backup` path next to `src_path`.

    The first backup holds the pristine pre-heal source. Overwriting it on
    a second run would destroy the only copy of the user's original code
    (the git-dirty guard does not catch this outside a repo), so later runs
    get a numbered suffix instead.
    """
    base = src_path.with_suffix(src_path.suffix + ".heal-backup")
    if not base.exists():
        return base
    for n in itertools.count(1):
        candidate = base.with_name(f"{base.name}.{n}")
        if not candidate.exists():
            return candidate
    raise AssertionError("unreachable: itertools.count is infinite")


def is_git_dirty(path: Path) -> bool:
    """Return True if `path` is git-tracked AND has uncommitted changes,
    OR if the git state could not be determined (fail-closed).

    Four real outcomes:
      - git says clean -> False
      - git says dirty -> True
      - git is unavailable (FileNotFoundError) -> False (not in a repo)
      - git timed out, errored, or returned non-zero -> True (unknown
        state treated as dirty so callers refuse to overwrite)
    """
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain", "--", str(path)],
            capture_output=True,
            text=True,
            cwd=path.parent,
            timeout=10,
        )
    except FileNotFoundError:
        # git binary not installed; treat as "not in a repo" so the
        # plugin can still apply patches outside git.
        return False
    except subprocess.TimeoutExpired:
        # git hung (lock contention, AV scan, etc.). We cannot confirm
        # clean state, so fail closed: caller sees "dirty" and refuses
        # to modify the file without --heal-apply-force.
        return True
    if proc.returncode != 0:
        # Unknown git error; fail closed.
        return True
    return bool(proc.stdout.strip())


def _collect_function_defs(tree: ast.Module) -> list[tuple[str, _FunctionNode]]:
    """Return `(qualname, node)` for every function definition in `tree`.

    Qualnames are scope paths, so a method reads as `Parser.parse` and a
    closure as `outer.inner`. Class bodies contribute their name to the
    path; `if`/`try` blocks and the like do not, because a function
    defined inside one is still in the enclosing scope.
    """
    found: list[tuple[str, _FunctionNode]] = []

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualname = f"{prefix}{child.name}"
                found.append((qualname, child))
                walk(child, f"{qualname}.")
            elif isinstance(child, ast.ClassDef):
                walk(child, f"{prefix}{child.name}.")
            else:
                walk(child, prefix)

    walk(tree, "")
    return found


def _is_overload_stub(node: _FunctionNode) -> bool:
    """True if `node` carries a `@overload` / `@typing.overload` decorator.

    Overload stubs are type-checker fictions: at runtime the trailing
    implementation is the only definition that survives, so a name shared
    with overload stubs is not genuinely ambiguous.
    """
    for decorator in node.decorator_list:
        name = (
            decorator.attr
            if isinstance(decorator, ast.Attribute)
            else getattr(decorator, "id", None)
        )
        if name == "overload":
            return True
    return False


def _statement_label(stmt: ast.stmt) -> str:
    """Short human-readable label for a statement, for error messages."""
    name = getattr(stmt, "name", None)
    if name:
        return str(name)
    return type(stmt).__name__


def _describe(qualname: str, node: _FunctionNode) -> str:
    """Human-readable `qualname @ line (decorators)` for error messages."""
    decorators = ", ".join(f"@{ast.unparse(d)}" for d in node.decorator_list)
    suffix = f", {decorators}" if decorators else ""
    return f"{qualname} (line {node.lineno}{suffix})"


def _select_target(
    candidates: list[tuple[str, _FunctionNode]], fn_name: str
) -> _FunctionNode | None:
    """Resolve `fn_name` to exactly one definition, or raise.

    An exact qualname match wins outright, so a bare `parse` resolves to
    the module-level `parse` even when a `Parser.parse` exists. Returns
    None when nothing matches (caller falls back). Raises PatchError when
    the name is ambiguous -- guessing there is how you end up patching
    `A.run` when the caller meant `B.run`.
    """
    exact = [(qualname, node) for qualname, node in candidates if qualname == fn_name]
    resolved = _resolve_or_raise(
        exact,
        # Same scope, same name: there is no more-qualified name the
        # caller could pass, so don't advise one. Say what collided.
        lambda: (
            f"ambiguous target: '{fn_name}' has {len(exact)} definitions in the "
            f"same scope [{'; '.join(_describe(q, n) for q, n in exact)}]. "
            f"self-heal cannot tell them apart by name -- patch this one by hand."
        ),
    )
    if resolved is not None:
        return resolved

    if "." in fn_name:
        # A qualified name that didn't match exactly is a miss, not a
        # reason to go hunting for same-named functions elsewhere.
        return None

    nested = [
        (qualname, node)
        for qualname, node in candidates
        if qualname.rsplit(".", 1)[-1] == fn_name
    ]
    return _resolve_or_raise(nested, lambda: _nested_collision_message(fn_name, nested))


def _nested_collision_message(
    fn_name: str, nested: list[tuple[str, _FunctionNode]]
) -> str:
    """Ambiguity message for same-named definitions in different scopes."""
    distinct = sorted({qualname for qualname, _ in nested})
    hint = (
        "pass a qualified name to disambiguate"
        if len(distinct) > 1
        else "self-heal cannot tell them apart by name -- patch this one by hand"
    )
    return (
        f"ambiguous target: several definitions named '{fn_name}' "
        f"[{'; '.join(_describe(q, n) for q, n in nested)}]; {hint}"
    )


def _resolve_or_raise(
    matches: list[tuple[str, _FunctionNode]],
    describe_collision: Callable[[], str],
) -> _FunctionNode | None:
    """Resolve `matches` to one node, or None when there are no matches.

    Raises PatchError when matches exist but cannot be narrowed to one.
    The message is built lazily so the non-colliding path pays nothing.
    """
    resolved = _resolve_one(matches)
    if resolved is not None:
        return resolved
    if matches:
        raise PatchError(describe_collision())
    return None


def _resolve_one(
    matches: list[tuple[str, _FunctionNode]],
) -> _FunctionNode | None:
    """Return the single real definition in `matches`, else None.

    A lone match resolves trivially. Several matches resolve only when
    all but one are `@overload` stubs, in which case the implementation
    is unambiguously the runtime definition.
    """
    if len(matches) == 1:
        return matches[0][1]
    if len(matches) > 1:
        implementations = [node for _, node in matches if not _is_overload_stub(node)]
        if len(implementations) == 1:
            return implementations[0]
    return None


@dataclass(frozen=True)
class _Span:
    """Which source lines a replacement overwrites, and how.

    `start`/`end` are 1-indexed and inclusive. `drop_new_decorators` asks
    the caller to strip the repair's own decorator lines off the block
    because the file's copies are being kept. `kept_dropped_decorators`
    records that the repair omitted decorators the file has, which is a
    silent divergence from the diff the user approved and so has to be
    reported back.
    """

    start: int
    end: int
    drop_new_decorators: bool = False
    kept_dropped_decorators: bool = False


def _replacement_span(node: _FunctionNode, repaired_fn: _FunctionNode) -> _Span:
    """Decide which lines of `node` the repair should overwrite.

    The existing decorator lines are overwritten only when the repair
    genuinely changes them. Two cases leave them alone:

    - the proposer dropped the decorators, so overwriting would silently
      delete them;
    - the proposer echoed the same decorators back, in which case
      rewriting the span would discard any comments interleaved between
      the decorators and the `def`.
    """
    end = node.end_lineno
    assert end is not None, "a parsed function node always has end_lineno"

    if not repaired_fn.decorator_list:
        return _Span(
            start=node.lineno,
            end=end,
            kept_dropped_decorators=bool(node.decorator_list),
        )

    original = [ast.unparse(d) for d in node.decorator_list]
    repaired = [ast.unparse(d) for d in repaired_fn.decorator_list]
    if original and original == repaired:
        return _Span(start=node.lineno, end=end, drop_new_decorators=True)

    start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
    return _Span(start=start, end=end)


def _ast_replace(
    source_text: str, fn_name: str, repaired_source: str
) -> tuple[str, list[str]] | None:
    """Replace `fn_name` in `source_text` by locating its AST node.

    Returns `(new_text, notes)`, or None when the file can't be parsed or
    the function isn't found, so the caller can fall back. Raises
    PatchError when the target is ambiguous or the repaired source is
    unusable.
    """
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return None

    dedented = textwrap.dedent(repaired_source).strip("\n")
    try:
        repaired_tree = ast.parse(dedented)
    except SyntaxError as exc:
        raise PatchError(
            f"repaired source for '{fn_name}' is not valid Python: {exc}"
        ) from exc

    bare_name = fn_name.rsplit(".", 1)[-1]
    repaired_fn = next(
        (
            stmt
            for stmt in repaired_tree.body
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
            and stmt.name == bare_name
        ),
        None,
    )
    if repaired_fn is None:
        raise PatchError(
            f"repaired source does not define a function named '{bare_name}'"
        )

    # Splicing these in would put them in the target's own scope (a helper
    # becomes a sibling method, an import becomes a class attribute), and
    # dropping them yields a file that parses but raises NameError when the
    # repair calls one. Neither is safe to decide automatically.
    extras = [stmt for stmt in repaired_tree.body if stmt is not repaired_fn]
    if extras:
        labels = ", ".join(sorted(_statement_label(stmt) for stmt in extras))
        raise PatchError(
            f"repaired source defines {len(extras)} statement(s) besides "
            f"'{bare_name}' ({labels}); self-heal cannot tell which scope they "
            f"belong in -- apply this repair by hand"
        )

    target = _select_target(_collect_function_defs(tree), fn_name)
    if target is None:
        return None

    span = _replacement_span(target, repaired_fn)
    notes: list[str] = []

    # Take only the repaired function's own lines. Splicing the whole
    # repaired source would drop anything defined alongside it into the
    # target's scope, where a helper silently becomes a sibling method and
    # an import becomes a class attribute.
    repaired_lines = dedented.split("\n")
    repaired_start = repaired_fn.lineno
    if not span.drop_new_decorators and repaired_fn.decorator_list:
        repaired_start = min(
            [repaired_fn.lineno, *(d.lineno for d in repaired_fn.decorator_list)]
        )
    assert repaired_fn.end_lineno is not None
    block = "\n".join(repaired_lines[repaired_start - 1 : repaired_fn.end_lineno])
    block = textwrap.indent(block, " " * target.col_offset)

    if span.kept_dropped_decorators:
        kept = ", ".join(f"@{ast.unparse(d)}" for d in target.decorator_list)
        notes.append(
            f"kept the existing decorators on '{fn_name}' ({kept}); the repair "
            f"omitted them, so the applied change differs from the diff above"
        )

    lines = source_text.splitlines(keepends=True)
    tail = lines[span.end :]
    # Re-add the trailing newline only if the file had one: appending
    # unconditionally silently reformats a file that ended without it.
    if tail or source_text.endswith("\n"):
        block += "\n"
    return "".join(lines[: span.start - 1] + [block] + tail), notes


def _textual_replace(
    source_text: str, original_source: str, repaired_source: str
) -> tuple[str, list[str]] | None:
    """Best-effort textual swap: find the original block, replace it.

    Tries the source as-given first, then a dedented variant (common
    when `inspect.getsource` returned an indented method body). Returns
    `(new_text, notes)`, or None if neither variant matches.

    Two things this does that a bare `str.replace` would not, because the
    AST engine's safety nets are exactly what is missing on this path:
    the replacement is re-indented to match the block it displaces (a
    proposer routinely returns a method dedented to column 0), and a block
    that occurs more than once is refused rather than silently patched at
    its first occurrence.
    """
    variants = (
        (original_source, repaired_source),
        (textwrap.dedent(original_source), textwrap.dedent(repaired_source)),
    )
    for original, repaired in variants:
        if not original or original not in source_text:
            continue
        occurrences = source_text.count(original)
        if occurrences > 1:
            raise PatchError(
                f"ambiguous textual match: the original source occurs "
                f"{occurrences} times and the file could not be parsed to tell "
                f"the copies apart -- patch this one by hand"
            )
        block = _match_indentation(original, repaired)
        note = (
            "used textual replacement: the target could not be located by "
            "name in the parsed file"
        )
        return source_text.replace(original, block, 1), [note]

    return None


def _match_indentation(original: str, repaired: str) -> str:
    """Re-indent `repaired` to the leading whitespace of `original`."""
    first_line = original.split("\n", 1)[0]
    indent = first_line[: len(first_line) - len(first_line.lstrip())]
    if not indent:
        return repaired
    return textwrap.indent(textwrap.dedent(repaired), indent)
