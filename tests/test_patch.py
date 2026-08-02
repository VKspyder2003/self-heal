"""Tests for the source-patching helpers used by CLI --apply and
pytest --heal-apply."""

from __future__ import annotations

import ast
import subprocess
import textwrap

import pytest

from self_heal._patch import (
    PatchError,
    apply_function_patch,
    is_git_dirty,
)


def test_textual_replace_preserves_surrounding_code(tmp_path):
    src = tmp_path / "mymod.py"
    src.write_text(
        textwrap.dedent(
            '''
            """module doc"""

            def other():
                return 42


            def buggy(x):
                return x + x


            CONST = 99
            '''
        ).lstrip(),
        encoding="utf-8",
    )

    original = "def buggy(x):\n    return x + x\n"
    repaired = "def buggy(x):\n    return x * x\n"

    result = apply_function_patch(src, "buggy", original, repaired)
    assert result.backup_path is not None
    assert result.backup_path.exists()
    assert result.backup_path.suffix == ".heal-backup"

    new_text = src.read_text(encoding="utf-8")
    assert "return x * x" in new_text
    assert "return x + x" not in new_text
    assert "CONST = 99" in new_text  # didn't clobber surrounding code
    assert "def other():" in new_text


def test_simple_decorated_function_is_replaced(tmp_path):
    """A single-decorator function is rewritten in place, decorator and
    all, with nothing else in the file disturbed."""
    src = tmp_path / "mod.py"
    src.write_text(
        textwrap.dedent(
            '''
            def cache(fn):
                return fn

            @cache
            def greet(name):
                return "hi " + name
            '''
        ).lstrip(),
        encoding="utf-8",
    )

    original = '@cache\ndef greet(name):\n    return "hi " + name\n'
    repaired = '@cache\ndef greet(name):\n    return f"Hello, {name}!"\n'

    apply_function_patch(src, "greet", original, repaired)
    new_text = src.read_text(encoding="utf-8")

    assert new_text.count("@cache") == 1
    assert new_text.count("def greet(") == 1
    namespace = {}
    exec(compile(new_text, "mod.py", "exec"), namespace)
    assert namespace["greet"]("Ada") == "Hello, Ada!"


def test_decorated_function_replaced_in_place(tmp_path):
    """The node's own line span is replaced; nothing else in the file
    moves, including comments and blank-line rhythm around it."""
    src = tmp_path / "mod.py"
    src.write_text(
        textwrap.dedent(
            '''
            import functools


            # keep this comment exactly where it is
            @functools.lru_cache(maxsize=None)
            @staticmethod
            def slow(
                n,
                base=2,
            ):
                return base ** n


            TRAILER = "untouched"
            '''
        ).lstrip(),
        encoding="utf-8",
    )

    repaired = textwrap.dedent(
        '''
        @functools.lru_cache(maxsize=None)
        @staticmethod
        def slow(n, base=2):
            return pow(base, n)
        '''
    ).strip()

    apply_function_patch(src, "slow", "", repaired)
    new_text = src.read_text(encoding="utf-8")

    assert "return pow(base, n)" in new_text
    assert "base ** n" not in new_text
    assert "# keep this comment exactly where it is" in new_text
    assert new_text.startswith("import functools\n")
    assert new_text.rstrip().endswith('TRAILER = "untouched"')
    # Exactly one definition survives; no append-at-end duplicate.
    assert new_text.count("def slow(") == 1


def test_method_inside_class_replaced_with_original_indentation(tmp_path):
    src = tmp_path / "mod.py"
    src.write_text(
        textwrap.dedent(
            '''
            class Parser:
                """doc"""

                def parse(self, raw):
                    return raw.split()

                def other(self):
                    return None
            '''
        ).lstrip(),
        encoding="utf-8",
    )

    repaired = "def parse(self, raw):\n    return [p for p in raw.split() if p]\n"

    apply_function_patch(src, "Parser.parse", "", repaired)
    new_text = src.read_text(encoding="utf-8")

    assert "    def parse(self, raw):" in new_text
    assert "        return [p for p in raw.split() if p]" in new_text
    assert "def other(self):" in new_text
    # Still a valid class, not a top-level function glued onto the file.
    namespace = {}
    exec(compile(new_text, "mod.py", "exec"), namespace)
    assert namespace["Parser"]().parse("a  b") == ["a", "b"]


def test_bare_name_prefers_module_level_over_method(tmp_path):
    src = tmp_path / "mod.py"
    src.write_text(
        textwrap.dedent(
            '''
            class Shadow:
                def compute(self):
                    return "method"


            def compute():
                return "module"
            '''
        ).lstrip(),
        encoding="utf-8",
    )

    apply_function_patch(
        src, "compute", "", 'def compute():\n    return "repaired"\n'
    )
    new_text = src.read_text(encoding="utf-8")

    # Execute rather than substring-match: with two near-identical bodies,
    # only calling them proves which definition was rewritten.
    namespace = {}
    exec(compile(new_text, "mod.py", "exec"), namespace)
    assert namespace["compute"]() == "repaired"
    assert namespace["Shadow"]().compute() == "method"  # NOT touched


def test_same_name_collision_is_an_error_not_a_guess(tmp_path):
    """Two same-named methods in different classes, no module-level
    definition: refuse rather than patching whichever comes first."""
    src = tmp_path / "mod.py"
    src.write_text(
        textwrap.dedent(
            '''
            class A:
                def run(self):
                    return "a"


            class B:
                def run(self):
                    return "b"
            '''
        ).lstrip(),
        encoding="utf-8",
    )
    before = src.read_text(encoding="utf-8")

    with pytest.raises(PatchError, match="ambiguous target"):
        apply_function_patch(src, "run", "", 'def run(self):\n    return "x"\n')

    assert src.read_text(encoding="utf-8") == before  # untouched
    assert not (tmp_path / "mod.py.heal-backup").exists()


def test_qualified_name_resolves_the_collision(tmp_path):
    src = tmp_path / "mod.py"
    src.write_text(
        textwrap.dedent(
            '''
            class A:
                def run(self):
                    return "a"


            class B:
                def run(self):
                    return "b"
            '''
        ).lstrip(),
        encoding="utf-8",
    )

    apply_function_patch(src, "B.run", "", 'def run(self):\n    return "fixed"\n')
    new_text = src.read_text(encoding="utf-8")

    namespace = {}
    exec(compile(new_text, "mod.py", "exec"), namespace)
    assert namespace["B"]().run() == "fixed"
    assert namespace["A"]().run() == "a"  # the other class was NOT touched


def test_async_def_is_supported(tmp_path):
    src = tmp_path / "mod.py"
    src.write_text(
        "async def fetch(url):\n    return url\n\n\nX = 1\n", encoding="utf-8"
    )

    apply_function_patch(
        src, "fetch", "", "async def fetch(url):\n    return url.strip()\n"
    )
    new_text = src.read_text(encoding="utf-8")

    assert "return url.strip()" in new_text
    assert "X = 1" in new_text


def test_decorators_are_kept_when_repair_omits_them(tmp_path):
    """A proposer that echoes back the body without the decorator must
    not silently strip it off the file."""
    src = tmp_path / "mod.py"
    src.write_text(
        textwrap.dedent(
            '''
            def register(fn):
                return fn


            @register
            def handler(x):
                return x
            '''
        ).lstrip(),
        encoding="utf-8",
    )

    apply_function_patch(src, "handler", "", "def handler(x):\n    return x * 2\n")
    new_text = src.read_text(encoding="utf-8")

    assert "@register" in new_text
    assert "return x * 2" in new_text
    assert new_text.count("def handler(") == 1


def test_dropping_decorators_is_reported_not_silent(tmp_path):
    """Keeping decorators the repair omitted makes the applied change
    differ from the diff the user approved, so it has to be surfaced."""
    src = tmp_path / "mod.py"
    src.write_text(
        textwrap.dedent(
            '''
            def register(fn):
                return fn


            @register
            def handler(x):
                return x
            '''
        ).lstrip(),
        encoding="utf-8",
    )

    result = apply_function_patch(
        src, "handler", "", "def handler(x):\n    return x * 2\n"
    )

    assert any("@register" in note for note in result.notes)


def test_changed_decorators_replace_the_originals(tmp_path):
    """When the repair genuinely rewrites the decorators, the file's own
    decorator lines are the ones that must go."""
    src = tmp_path / "mod.py"
    src.write_text(
        textwrap.dedent(
            '''
            def cache(fn):
                return fn


            def trace(fn):
                return fn


            @cache
            def compute(x):
                return x
            '''
        ).lstrip(),
        encoding="utf-8",
    )

    result = apply_function_patch(
        src, "compute", "", "@trace\ndef compute(x):\n    return x * 2\n"
    )
    new_text = src.read_text(encoding="utf-8")

    assert "@trace\ndef compute(x):" in new_text
    assert "@cache\ndef compute" not in new_text
    assert new_text.count("def compute(") == 1
    assert "def cache(fn):" in new_text  # the helper itself is untouched
    assert result.notes == ()


def test_comments_inside_the_decorator_span_survive(tmp_path):
    """When the repair echoes the same decorators back, the file's own
    decorator lines are left alone so interleaved comments aren't lost."""
    src = tmp_path / "mod.py"
    src.write_text(
        textwrap.dedent(
            '''
            def d(fn):
                return fn


            @d
            # WHY: needed for legacy callers
            @d
            def g():
                return 1
            '''
        ).lstrip(),
        encoding="utf-8",
    )

    apply_function_patch(src, "g", "", "@d\n@d\ndef g():\n    return 2\n")
    new_text = src.read_text(encoding="utf-8")

    assert "# WHY: needed for legacy callers" in new_text
    assert new_text.count("@d") == 2
    assert new_text.count("def g(") == 1
    assert "return 2" in new_text


def test_overload_stubs_do_not_make_the_implementation_ambiguous(tmp_path):
    """`@overload` stubs are type-checker fictions; the implementation is
    the only runtime definition, so the name is not really ambiguous."""
    src = tmp_path / "mod.py"
    src.write_text(
        textwrap.dedent(
            '''
            from typing import overload


            @overload
            def parse(x: int) -> int: ...
            @overload
            def parse(x: str) -> str: ...
            def parse(x):
                return x
            '''
        ).lstrip(),
        encoding="utf-8",
    )

    apply_function_patch(src, "parse", "", "def parse(x):\n    return x or None\n")
    new_text = src.read_text(encoding="utf-8")

    # Both stubs survive; only the implementation was rewritten.
    assert new_text.count("def parse(x: int) -> int: ...") == 1
    assert new_text.count("def parse(x: str) -> str: ...") == 1
    assert "return x or None" in new_text


def test_property_accessor_collision_names_the_conflicting_definitions(tmp_path):
    """A getter/setter pair shares a qualname and cannot be disambiguated
    by name, so the error must say what collided rather than advise a
    qualified name that would not help."""
    src = tmp_path / "mod.py"
    src.write_text(
        textwrap.dedent(
            '''
            class C:
                @property
                def v(self):
                    return self._v

                @v.setter
                def v(self, val):
                    self._v = val
            '''
        ).lstrip(),
        encoding="utf-8",
    )
    before = src.read_text(encoding="utf-8")

    with pytest.raises(PatchError) as excinfo:
        apply_function_patch(src, "C.v", "", "def v(self):\n    return self._v * 2\n")

    message = str(excinfo.value)
    assert "@property" in message and "@v.setter" in message
    assert "line 3" in message and "line 7" in message
    # Must not tell the caller to do something that cannot work.
    assert "pass a qualified name" not in message
    assert src.read_text(encoding="utf-8") == before


def test_splice_producing_invalid_python_is_rejected(tmp_path):
    """The final re-parse guard is the last line of defence. A tab-indented
    file trips it, because indentation is rebuilt with spaces."""
    src = tmp_path / "mod.py"
    original_text = "class C:\n\tdef m(self):\n\t\treturn 1\n\n\tdef n(self):\n\t\treturn 2\n"
    src.write_text(original_text, encoding="utf-8", newline="")

    with pytest.raises(PatchError, match="produced invalid Python"):
        apply_function_patch(src, "C.m", "", "def m(self):\n    return 99\n")

    assert src.read_text(encoding="utf-8") == original_text
    assert not (tmp_path / "mod.py.heal-backup").exists()


def test_line_endings_are_preserved(tmp_path):
    # Both styles are checked in one test on purpose: the LF case fails on
    # Windows and the CRLF case fails on POSIX, so asserting both keeps this
    # a deterministic xfail on every platform rather than a flaky XPASS.
    for ending in (b"\n", b"\r\n"):
        src = tmp_path / f"mod{len(ending)}.py"
        lines = [b"def f():", b"    return 1", b"", b"", b"CONST = 2", b""]
        src.write_bytes(ending.join(lines))

        apply_function_patch(src, "f", "", "def f():\n    return 3\n", backup=False)

        out = src.read_bytes()
        assert b"return 3" in out
        foreign = b"\n" if ending == b"\r\n" else b"\r"
        assert foreign not in out.replace(ending, b""), f"{ending!r} not preserved"


def test_extra_statements_in_repair_do_not_leak_into_the_target_scope(tmp_path):
    src = tmp_path / "mod.py"
    src.write_text(
        "class Foo:\n    def bar(self):\n        return 1\n", encoding="utf-8"
    )
    repaired = "def helper():\n    return 42\n\n\ndef bar(self):\n    return helper()\n"

    try:
        apply_function_patch(src, "Foo.bar", "", repaired, backup=False)
    except PatchError:
        return  # refusing outright is an acceptable outcome

    new_text = src.read_text(encoding="utf-8")
    namespace = {}
    exec(compile(new_text, "mod.py", "exec"), namespace)
    # `helper` must not have been captured as a method of Foo.
    assert not hasattr(namespace["Foo"], "helper")
    assert namespace["Foo"]().bar() == 42


def test_repair_that_would_break_the_file_is_rejected(tmp_path):
    src = tmp_path / "mod.py"
    original_text = "def f():\n    return 1\n"
    src.write_text(original_text, encoding="utf-8")

    with pytest.raises(PatchError, match="not valid Python"):
        apply_function_patch(src, "f", "", "def f(:\n    return 2\n")

    assert src.read_text(encoding="utf-8") == original_text


def test_repair_defining_the_wrong_function_is_rejected(tmp_path):
    src = tmp_path / "mod.py"
    original_text = "def f():\n    return 1\n"
    src.write_text(original_text, encoding="utf-8")

    with pytest.raises(PatchError, match="does not define a function named 'f'"):
        apply_function_patch(src, "f", "", "def g():\n    return 2\n")

    assert src.read_text(encoding="utf-8") == original_text


def test_unparseable_file_falls_back_to_textual_replace(tmp_path):
    """The AST engine can't help on a file that doesn't parse, but the
    textual fallback still can.

    The trailing `def` is truncated, which is a genuine SyntaxError. An
    earlier version of this test used `this is not python`, which parses
    fine as an `is not` comparison, so the fallback never ran.
    """
    src = tmp_path / "broken.py"
    src.write_text("def good():\n    return 1\n\ndef oops(\n", encoding="utf-8")

    with pytest.raises(SyntaxError):
        ast.parse(src.read_text(encoding="utf-8"))  # fixture really is broken

    result = apply_function_patch(
        src, "good", "def good():\n    return 1\n", "def good():\n    return 2\n"
    )
    assert "return 2" in src.read_text(encoding="utf-8")
    assert any("textual replacement" in note for note in result.notes)


def test_textual_fallback_reindents_a_dedented_method(tmp_path):
    """A proposer routinely returns a method dedented to column 0. The
    textual path has to re-indent it or it corrupts the class body."""
    src = tmp_path / "broken.py"
    src.write_text(
        "class C:\n"
        "    def m(self):\n"
        "        return 1\n"
        "\n"
        "    def keep(self):\n"
        "        return 'kept'\n"
        "\n"
        "def oops(\n",
        encoding="utf-8",
    )

    apply_function_patch(
        src,
        "m",
        "    def m(self):\n        return 1\n",
        "def m(self):\n    return 2\n",
    )
    new_text = src.read_text(encoding="utf-8")

    assert "    def m(self):\n        return 2\n" in new_text
    assert "    def keep(self):" in new_text  # still inside the class


def test_textual_fallback_refuses_an_ambiguous_match(tmp_path):
    """First-match replacement would silently patch whichever copy comes
    first, so a block that occurs twice is refused instead."""
    src = tmp_path / "broken.py"
    body = "def dup():\n    return 1\n"
    src.write_text(f"{body}\n{body}\ndef oops(\n", encoding="utf-8")
    before = src.read_text(encoding="utf-8")

    with pytest.raises(PatchError, match="ambiguous textual match"):
        apply_function_patch(src, "dup", body, "def dup():\n    return 2\n")

    assert src.read_text(encoding="utf-8") == before
    assert not (tmp_path / "broken.py.heal-backup").exists()


def test_textual_fallback_result_is_validated_before_writing(tmp_path):
    """The fallback path gets the same re-parse guard as the AST path."""
    src = tmp_path / "broken.py"
    src.write_text("def good():\n    return 1\n\ndef oops(\n", encoding="utf-8")
    before = src.read_text(encoding="utf-8")

    with pytest.raises(PatchError, match="produced invalid Python"):
        apply_function_patch(
            src, "good", "def good():\n    return 1\n", "def good(:\n    return 2\n"
        )

    assert src.read_text(encoding="utf-8") == before


def test_missing_target_raises_patch_error(tmp_path):
    src = tmp_path / "mod.py"
    src.write_text("def something():\n    return 1\n", encoding="utf-8")

    with pytest.raises(PatchError, match="could not locate"):
        apply_function_patch(
            src, "nonexistent",
            "def nonexistent():\n    return 0\n",
            "def nonexistent():\n    return 1\n",
        )


def test_is_git_dirty_detects_uncommitted_change(tmp_path):
    # Init a git repo, commit a clean file, then dirty it.
    repo = tmp_path / "repo"
    repo.mkdir()
    try:
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True, timeout=10)
        subprocess.run(
            ["git", "config", "user.email", "t@t.t"], cwd=repo, check=True, timeout=10
        )
        subprocess.run(
            ["git", "config", "user.name", "t"], cwd=repo, check=True, timeout=10
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("git not available")

    f = repo / "m.py"
    f.write_text("def a():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "m.py"], cwd=repo, check=True, timeout=10)
    subprocess.run(
        ["git", "commit", "-q", "-m", "init"], cwd=repo, check=True, timeout=10
    )

    assert is_git_dirty(f) is False

    f.write_text("def a():\n    return 2\n", encoding="utf-8")
    assert is_git_dirty(f) is True


def test_is_git_dirty_fails_closed_on_timeout(monkeypatch, tmp_path):
    """A git timeout must return True (fail-closed) so --heal-apply
    refuses to modify the file. Returning False would let patches land
    on a file whose actual state is unknown."""
    from self_heal import _patch

    file_in_repo = tmp_path / "maybe.py"
    file_in_repo.write_text("x = 1\n", encoding="utf-8")

    def fake_run(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd="git", timeout=10)

    monkeypatch.setattr(_patch.subprocess, "run", fake_run)
    assert _patch.is_git_dirty(file_in_repo) is True


def test_is_git_dirty_fails_closed_on_nonzero_exit(monkeypatch, tmp_path):
    from self_heal import _patch

    file_in_repo = tmp_path / "maybe.py"
    file_in_repo.write_text("x = 1\n", encoding="utf-8")

    class _Completed:
        returncode = 128
        stdout = ""
        stderr = "fatal: not a git repository (with a weird error)"

    monkeypatch.setattr(_patch.subprocess, "run", lambda *a, **k: _Completed())
    # Non-zero exit means git couldn't cleanly report; treat as dirty.
    assert _patch.is_git_dirty(file_in_repo) is True


def test_is_git_dirty_returns_false_when_git_absent(monkeypatch, tmp_path):
    from self_heal import _patch

    file_outside_repo = tmp_path / "foo.py"
    file_outside_repo.write_text("x = 1\n", encoding="utf-8")

    def fake_run(*_args, **_kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(_patch.subprocess, "run", fake_run)
    # Git not installed = we're not in a git repo, so --heal-apply can
    # proceed without a repo-dirty guard.
    assert _patch.is_git_dirty(file_outside_repo) is False


def test_apply_creates_backup_file(tmp_path):
    src = tmp_path / "x.py"
    original_text = "def f():\n    return 1\n"
    src.write_text(original_text, encoding="utf-8")

    result = apply_function_patch(
        src, "f", "def f():\n    return 1\n", "def f():\n    return 2\n"
    )
    assert result.backup_path is not None
    assert result.backup_path.read_text(encoding="utf-8") == original_text
    assert "return 2" in src.read_text(encoding="utf-8")


def test_second_apply_does_not_clobber_the_pristine_backup(tmp_path):
    """The first backup is the only copy of the user's original code. A
    second run must not overwrite it with the already-patched file."""
    src = tmp_path / "x.py"
    pristine = "def f():\n    return 1\n"
    src.write_text(pristine, encoding="utf-8")

    first = apply_function_patch(src, "f", "", "def f():\n    return 2\n")
    second = apply_function_patch(src, "f", "", "def f():\n    return 3\n")

    assert first.backup_path != second.backup_path
    assert first.backup_path.read_text(encoding="utf-8") == pristine
    assert "return 2" in second.backup_path.read_text(encoding="utf-8")
    assert "return 3" in src.read_text(encoding="utf-8")


def test_backup_false_reports_that_no_backup_was_written(tmp_path):
    src = tmp_path / "x.py"
    src.write_text("def f():\n    return 1\n", encoding="utf-8")

    result = apply_function_patch(
        src, "f", "", "def f():\n    return 2\n", backup=False
    )

    assert result.backup_path is None
    assert result.src_path == src
    assert not (tmp_path / "x.py.heal-backup").exists()


def test_missing_trailing_newline_is_not_silently_added(tmp_path):
    """Appending a newline the file never had is an unrequested edit."""
    src = tmp_path / "x.py"
    src.write_text("def f():\n    return 1", encoding="utf-8")

    apply_function_patch(src, "f", "", "def f():\n    return 2\n")

    assert src.read_text(encoding="utf-8") == "def f():\n    return 2"


def test_bare_name_resolves_to_a_method_when_nothing_shadows_it(tmp_path):
    """A bare name with no module-level definition resolves to the single
    method that carries it."""
    src = tmp_path / "mod.py"
    src.write_text(
        textwrap.dedent(
            '''
            class Parser:
                def parse(self, raw):
                    return raw
            '''
        ).lstrip(),
        encoding="utf-8",
    )

    apply_function_patch(
        src, "parse", "", "def parse(self, raw):\n    return raw.split()\n"
    )
    new_text = src.read_text(encoding="utf-8")

    assert "    def parse(self, raw):\n        return raw.split()\n" in new_text
    assert new_text.startswith("class Parser:")


def test_closures_are_addressable_by_qualified_name(tmp_path):
    """A nested function's qualname is its scope path, so `outer.inner`
    resolves to the closure and not to the module-level `inner`."""
    src = tmp_path / "mod.py"
    src.write_text(
        textwrap.dedent(
            '''
            def inner():
                return "module level"


            def outer():
                def inner():
                    return "closure"

                return inner()
            '''
        ).lstrip(),
        encoding="utf-8",
    )

    apply_function_patch(
        src, "outer.inner", "", 'def inner():\n    return "patched"\n'
    )
    namespace: dict = {}
    exec(compile(src.read_text(encoding="utf-8"), str(src), "exec"), namespace)

    assert namespace["outer"]() == "patched"
    assert namespace["inner"]() == "module level"  # the sibling is untouched


def test_qualified_name_that_matches_nothing_does_not_search_elsewhere(tmp_path):
    """A dotted miss is a miss. Falling back to a same-named function in
    another scope would patch code the caller did not name."""
    src = tmp_path / "mod.py"
    original_text = "class A:\n    def run(self):\n        return 1\n"
    src.write_text(original_text, encoding="utf-8")

    with pytest.raises(PatchError, match="could not locate"):
        apply_function_patch(
            src, "B.run", "", "def run(self):\n    return 2\n"
        )

    assert src.read_text(encoding="utf-8") == original_text


def test_repair_defining_extra_statements_is_refused(tmp_path):
    """Splicing extras puts them in the target's scope; dropping them
    yields a file that parses but raises NameError. Refuse instead."""
    src = tmp_path / "mod.py"
    original_text = "class Foo:\n    def bar(self):\n        return 1\n"
    src.write_text(original_text, encoding="utf-8")
    repaired = "import os\n\n\ndef bar(self):\n    return os.sep\n"

    with pytest.raises(PatchError, match="besides 'bar'"):
        apply_function_patch(src, "Foo.bar", "", repaired)

    assert src.read_text(encoding="utf-8") == original_text
    assert not (tmp_path / "mod.py.heal-backup").exists()


def test_crlf_file_keeps_crlf_on_every_line(tmp_path):
    """Byte-for-byte, not just textually: a mixed-ending file is the
    tell-tale sign the replacement block skipped the conversion."""
    src = tmp_path / "mod.py"
    src.write_bytes(b"def f():\r\n    return 1\r\n\r\nCONST = 2\r\n")

    apply_function_patch(
        src, "f", "", "def f():\n    return 3\n", backup=False
    )

    out = src.read_bytes()
    assert out == b"def f():\r\n    return 3\r\n\r\nCONST = 2\r\n"
