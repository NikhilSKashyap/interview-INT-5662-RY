from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Task:
    id: str
    fn: Callable[..., Any]
    depends_on: list[str] = field(default_factory=list)
    max_retries: int = 2


def _detect_cycles(tasks: list[Task]) -> None:
    """Raise ValueError if the task graph contains a cycle."""
    graph: dict[str, list[str]] = {t.id: t.depends_on for t in tasks}
    task_ids = set(graph)

    # Validate that all dependency IDs actually exist
    for task_id, deps in graph.items():
        for dep in deps:
            if dep not in task_ids:
                raise ValueError(f"Task '{task_id}' depends on unknown task '{dep}'")

    # DFS with three-color marking: unvisited / in-stack / done
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {t.id: WHITE for t in tasks}

    def dfs(node: str, path: list[str]) -> None:
        color[node] = GRAY
        for neighbor in graph[node]:
            if color[neighbor] == GRAY:
                cycle = " -> ".join(path + [neighbor])
                raise ValueError(f"Cycle detected: {cycle}")
            if color[neighbor] == WHITE:
                dfs(neighbor, path + [node])
        color[node] = BLACK

    for task_id in graph:
        if color[task_id] == WHITE:
            dfs(task_id, [])
