from __future__ import annotations

from types import ModuleType

from glimpsesans.tasks import classify, ner, redact


def get_compiler(task: str) -> ModuleType:
    if task == "ner":
        return ner
    if task == "classify":
        return classify
    if task == "redact":
        return redact
    raise ValueError(f"Unknown task: {task!r}")
