from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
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


class TaskQueue:
    def __init__(self, timeout_seconds: float = 300):
        self.timeout_seconds = timeout_seconds
        self._log: list[dict] = []

    def submit(self, tasks: list[Task]) -> dict[str, Any]:
        _detect_cycle(tasks)

        task_map = {t.id: t for t in tasks}

        # dependents[A] = [B, C]: B and C depend on A
        dependents: dict[str, list[str]] = {t.id: [] for t in tasks}
        for t in tasks:
            for dep in t.depends_on:
                dependents[dep].append(t.id)

        # Mutable set of unmet deps for each task; shrinks as deps complete
        pending_deps: dict[str, set[str]] = {
            t.id: set(t.depends_on) for t in tasks
        }

        results: dict[str, Any] = {}
        failed: set[str] = set()
        log_entries: dict[str, dict] = {}
        lock = threading.Lock()
        remaining = [len(tasks)]
        done_event = threading.Event()
        stopping = [False]
        executor = ThreadPoolExecutor()

        def _task_done() -> None:
            # Must be called with lock held.
            remaining[0] -= 1
            if remaining[0] == 0:
                done_event.set()

        def _skip_downstream(task_id: str, reason: str) -> None:
            # Must be called with lock held. Recursively marks all dependents as skipped.
            for dep_id in dependents[task_id]:
                if dep_id in log_entries:
                    continue
                log_entries[dep_id] = {
                    "id": dep_id,
                    "status": "skipped",
                    "start": None,
                    "end": None,
                    "attempts": 0,
                    "error": reason,
                }
                failed.add(dep_id)
                _task_done()
                _skip_downstream(dep_id, reason)

        def run_task(task_id: str) -> None:
            task = task_map[task_id]
            start = datetime.now(timezone.utc)
            attempts = 0
            last_error: BaseException | None = None

            for _ in range(task.max_retries + 1):
                attempts += 1
                try:
                    with lock:
                        kwargs = {dep: results[dep] for dep in task.depends_on}
                    result = task.fn(**kwargs)
                    end = datetime.now(timezone.utc)
                    with lock:
                        results[task_id] = result
                        log_entries[task_id] = {
                            "id": task_id,
                            "status": "success",
                            "start": start.isoformat(),
                            "end": end.isoformat(),
                            "attempts": attempts,
                            "error": None,
                        }
                        if not stopping[0]:
                            for dep_id in dependents[task_id]:
                                if dep_id in log_entries:
                                    continue
                                pending_deps[dep_id].discard(task_id)
                                if not pending_deps[dep_id]:
                                    executor.submit(run_task, dep_id)
                        _task_done()
                    return
                except Exception as e:
                    last_error = e

            # All retries exhausted — log failure and skip every downstream task.
            end = datetime.now(timezone.utc)
            with lock:
                log_entries[task_id] = {
                    "id": task_id,
                    "status": "failed",
                    "start": start.isoformat(),
                    "end": end.isoformat(),
                    "attempts": attempts,
                    "error": str(last_error),
                }
                failed.add(task_id)
                _task_done()
                _skip_downstream(task_id, f"Dependency '{task_id}' failed")

        # Seed the executor with every task that has no dependencies.
        for task in tasks:
            if not task.depends_on:
                executor.submit(run_task, task.id)

        timed_out = not done_event.wait(timeout=self.timeout_seconds)

        with lock:
            stopping[0] = True
            if timed_out:
                for task in tasks:
                    if task.id not in log_entries:
                        log_entries[task.id] = {
                            "id": task.id,
                            "status": "timeout",
                            "start": None,
                            "end": None,
                            "attempts": 0,
                            "error": "Global timeout exceeded",
                        }

        executor.shutdown(wait=False, cancel_futures=True)

        self._log = list(log_entries.values())
        return dict(results)

    def get_log(self) -> list[dict]:
        return self._log
