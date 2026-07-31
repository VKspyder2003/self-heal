"""Data models for self-heal."""

from __future__ import annotations

import difflib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

FailureKind = Literal[
    "exception",
    "assertion",
    "validation",
    "verifier",
    "test",
    "unknown",
]


class Failure(BaseModel):
    """A captured failure with enough context to propose a repair."""

    kind: FailureKind
    error_type: str
    message: str
    traceback: str | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)


class RepairAttempt(BaseModel):
    """One attempt in a repair loop."""

    attempt_number: int
    failure: Failure
    proposed_source: str | None = None
    succeeded: bool = False
    error_after_repair: str | None = None


def _safe_repr(value: Any, max_len: int = 2000) -> str:
    """Return a safe string representation of any value.

    Catches exceptions from repr(), truncates long strings, and always
    returns a string.
    """
    try:
        rep = repr(value)
    except Exception:
        return f"<unreprable {type(value).__name__}>"
    if len(rep) > max_len:
        return rep[:max_len] + "...(truncated)"
    return rep


def _proposal_diff(original_source: str | None, proposed_source: str | None) -> str | None:
    """Return a unified diff for a proposal against the original source."""
    if proposed_source is None:
        return None
    if not original_source:
        return proposed_source
    return "\n".join(
        difflib.unified_diff(
            original_source.splitlines(),
            proposed_source.splitlines(),
            fromfile="original",
            tofile="proposed",
            lineterm="",
        )
    )


class RepairResult(BaseModel):
    """The outcome of a repair loop."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    succeeded: bool
    final_value: Any = None
    attempts: list[RepairAttempt] = Field(default_factory=list)
    total_attempts: int = 0
    original_source: str | None = None

    def to_report(self) -> dict[str, Any]:
        """Return a JSON-serializable report dict."""
        return {
            "succeeded": self.succeeded,
            "total_attempts": self.total_attempts,
            "final_value": _safe_repr(self.final_value),
            "attempts": [
                {
                    "attempt_number": a.attempt_number,
                    "failure": {
                        "kind": a.failure.kind,
                        "error_type": a.failure.error_type,
                        "message": a.failure.message,
                        "traceback": a.failure.traceback,
                        "inputs": a.failure.inputs,
                    },
                    "diff": _proposal_diff(self.original_source, a.proposed_source),
                    "succeeded": a.succeeded,
                    "error_after_repair": a.error_after_repair,
                }
                for a in self.attempts
            ],
        }

    def to_json(self, **kwargs) -> str:
        """Return a JSON string of the report."""
        return json.dumps(self.to_report(), **kwargs)
