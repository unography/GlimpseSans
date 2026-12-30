from __future__ import annotations

from types import ModuleType

from glimpsesans.tasks import classify, ner


def get_compiler(task: str) -> ModuleType:
    if task == "ner":
        return ner
    if task == "classify":
        return classify
    raise ValueError(f"Unknown task: {task!r}")
