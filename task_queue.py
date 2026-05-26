from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Task:
    id: str
    fn: Callable[..., Any]
    depends_on: list[str] = field(default_factory=list)
    max_retries: int = 2


def _detect_cycle(tasks: list[Task]) -> None:
    """Raise ValueError if the task graph contains a cycle."""
    graph: dict[str, list[str]] = {t.id: t.depends_on for t in tasks}

    # three states: 0 = unvisited, 1 = in current path, 2 = done
    state: dict[str, int] = {t.id: 0 for t in tasks}

    def dfs(node: str, path: list[str]) -> None:
        state[node] = 1
        for dep in graph.get(node, []):
            if dep not in state:
                raise ValueError(f"Task '{node}' depends on unknown task '{dep}'")
            if state[dep] == 1:
                cycle = " → ".join(path + [dep])
                raise ValueError(f"Cycle detected: {cycle}")
            if state[dep] == 0:
                dfs(dep, path + [dep])
        state[node] = 2

    for task in tasks:
        if state[task.id] == 0:
            dfs(task.id, [task.id])
