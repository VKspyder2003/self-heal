"""Tests for CLI target resolution.

`self-heal heal FILE::TARGET` accepts a bare function name or a dotted
`Class.method`. The dotted form is what lets `apply_function_patch`
disambiguate same-named definitions, so it has to survive the round trip
from argv through to the patcher.
"""

from __future__ import annotations

import contextlib
import textwrap

from self_heal.cli import _load_module_from_path, _resolve_target, _wrap_pytest_test

MODULE_SOURCE = '''
class Parser:
    def parse(self, raw):
        return raw.split()


class Shadow:
    def parse(self, raw):
        return "shadow"


def parse(raw):
    return raw
'''


def _module(tmp_path, name="target_mod"):
    src = tmp_path / f"{name}.py"
    src.write_text(textwrap.dedent(MODULE_SOURCE).lstrip(), encoding="utf-8")
    return src, _load_module_from_path(src)


def test_bare_name_resolves_to_the_module_level_function(tmp_path):
    _, module = _module(tmp_path)

    owner, attr_name, fn = _resolve_target(module, "parse")

    assert owner is module
    assert attr_name == "parse"
    assert fn("a b") == "a b"


def test_dotted_name_resolves_to_the_method_on_its_class(tmp_path):
    _, module = _module(tmp_path)

    owner, attr_name, fn = _resolve_target(module, "Parser.parse")

    assert owner is module.Parser
    assert attr_name == "parse"
    assert fn(module.Parser(), "a b") == ["a", "b"]


def test_unknown_names_resolve_to_none(tmp_path):
    _, module = _module(tmp_path)

    assert _resolve_target(module, "nope") is None
    assert _resolve_target(module, "Parser.nope") is None
    assert _resolve_target(module, "Nope.parse") is None


def test_wrap_pytest_test_patches_and_restores_a_method(tmp_path):
    """A method only needs its class patched; the candidate must be live
    during the test and gone afterwards."""
    _, module = _module(tmp_path)
    owner, attr_name, original = _resolve_target(module, "Parser.parse")

    seen = []

    def fake_test():
        seen.append(module.Parser().parse("a  b"))

    verify = _wrap_pytest_test(owner, attr_name, fake_test)
    verify(lambda self, raw: [p for p in raw.split() if p])

    assert seen == [["a", "b"]]
    # Restored, so the original (whitespace-preserving) behaviour is back.
    assert module.Parser.parse is original


def test_wrap_pytest_test_restores_after_a_failing_test(tmp_path):
    _, module = _module(tmp_path)
    owner, attr_name, original = _resolve_target(module, "Parser.parse")

    def exploding_test():
        raise AssertionError("boom")

    verify = _wrap_pytest_test(owner, attr_name, exploding_test)
    with contextlib.suppress(AssertionError):
        verify(lambda self, raw: "patched")

    assert module.Parser.parse is original


def test_wrap_pytest_test_patches_module_level_aliases(tmp_path):
    """Module-level functions get re-bound wherever they were imported,
    not just in their defining module."""
    import sys

    _, module = _module(tmp_path, name="alias_target_mod")
    owner, attr_name, original = _resolve_target(module, "parse")

    importer = type(sys)("importer_mod")
    importer.parse = original
    sys.modules["importer_mod"] = importer
    try:
        seen = []

        def fake_test():
            seen.append(importer.parse("x"))

        verify = _wrap_pytest_test(owner, attr_name, fake_test)
        verify(lambda raw: "patched")

        assert seen == ["patched"]  # the alias was patched too
        assert importer.parse is original  # and restored
    finally:
        del sys.modules["importer_mod"]


DESCRIPTOR_SOURCE = '''
class Calc:
    @staticmethod
    def double(x):
        return x + x

    @classmethod
    def label(cls, x):
        return f"{cls.__name__}:{x}"
'''


def _descriptor_module(tmp_path, name):
    src = tmp_path / f"{name}.py"
    src.write_text(textwrap.dedent(DESCRIPTOR_SOURCE).lstrip(), encoding="utf-8")
    return _load_module_from_path(src)


def test_staticmethod_candidate_is_rewrapped_and_restored(tmp_path):
    """`getattr` unwraps a staticmethod, so setting a bare function back
    would make the class pass `self` forever after."""
    module = _descriptor_module(tmp_path, "static_mod")
    owner, attr_name, _ = _resolve_target(module, "Calc.double")

    seen = []

    def fake_test():
        seen.append(module.Calc().double(5))

    verify = _wrap_pytest_test(owner, attr_name, fake_test)
    verify(lambda x: x * 2)

    assert seen == [10]  # the candidate ran without an implicit self
    assert isinstance(module.Calc.__dict__["double"], staticmethod)
    assert module.Calc().double(5) == 10  # original behaviour, uncorrupted


def test_classmethod_candidate_is_rewrapped_and_restored(tmp_path):
    module = _descriptor_module(tmp_path, "class_mod")
    owner, attr_name, _ = _resolve_target(module, "Calc.label")

    seen = []

    def fake_test():
        seen.append(module.Calc.label(7))

    verify = _wrap_pytest_test(owner, attr_name, fake_test)
    verify(lambda cls, x: f"patched-{cls.__name__}-{x}")

    assert seen == ["patched-Calc-7"]  # cls was bound, not passed as x
    assert isinstance(module.Calc.__dict__["label"], classmethod)
    assert module.Calc.label(7) == "Calc:7"


def test_restored_classmethod_still_binds_the_subclass(tmp_path):
    """Restoring the bound method instead of the descriptor would pin
    `cls` to the base class for every subclass, permanently."""
    module = _descriptor_module(tmp_path, "subclass_mod")
    owner, attr_name, _ = _resolve_target(module, "Calc.label")

    verify = _wrap_pytest_test(owner, attr_name, lambda: None)
    verify(lambda cls, x: "candidate")

    Sub = type("Sub", (module.Calc,), {})
    assert Sub.label(1) == "Sub:1"
