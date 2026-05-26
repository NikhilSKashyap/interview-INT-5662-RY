from __future__ import annotations

import concurrent.futures
import threading
import time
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

    for task_id, deps in graph.items():
        for dep in deps:
            if dep not in task_ids:
                raise ValueError(f"Task '{task_id}' depends on unknown task '{dep}'")

    WHITE, GRAY, BLACK = 0, 1, 2
    color = {t.id: WHITE for t in tasks}

    def dfs(node: str, path: list[str]) -> None:
        color[node] = GRAY
        for neighbor in graph[node]:
            if color[neighbor] == GRAY:
                raise ValueError(f"Cycle detected: {' -> '.join(path + [neighbor])}")
            if color[neighbor] == WHITE:
                dfs(neighbor, path + [node])
        color[node] = BLACK

    for task_id in graph:
        if color[task_id] == WHITE:
            dfs(task_id, [])


class TaskQueue:
    def __init__(self, timeout_seconds: float = 300):
        self.timeout_seconds = timeout_seconds
        self._log: list[dict] = []

    def get_log(self) -> list[dict]:
        return self._log

    def submit(self, tasks: list[Task]) -> dict[str, Any]:
        _detect_cycles(tasks)

        task_map = {t.id: t for t in tasks}

        # downstream[x] = task IDs that directly depend on x
        downstream: dict[str, list[str]] = {t.id: [] for t in tasks}
        for t in tasks:
            for dep in t.depends_on:
                downstream[dep].append(t.id)

        results: dict[str, Any] = {}
        log: dict[str, dict] = {}
        failed_ids: set[str] = set()
        # count of successfully-completed deps for each task
        satisfied: dict[str, int] = {t.id: 0 for t in tasks}
        lock = threading.Lock()

        def run_task(task: Task) -> tuple[str, Any, bool, int, str | None]:
            # Dep results are safe to read without the lock — they're written
            # before the satisfied counter reaches the threshold that queued us.
            dep_kwargs = {dep: results[dep] for dep in task.depends_on}
            start = time.time()
            last_err: str | None = None

            for attempt in range(task.max_retries + 1):
                try:
                    result = task.fn(**dep_kwargs)
                    return task.id, result, True, attempt + 1, None
                except Exception as exc:
                    last_err = str(exc)

            return task.id, None, False, task.max_retries + 1, last_err

        def propagate_skip(task_id: str, reason: str) -> None:
            """Recursively mark transitive dependents as skipped (called under lock)."""
            for child_id in downstream[task_id]:
                if child_id not in failed_ids:
                    failed_ids.add(child_id)
                    log[child_id] = {
                        "task_id": child_id,
                        "start_time": None,
                        "end_time": None,
                        "status": "skipped",
                        "attempts": 0,
                        "error": reason,
                    }
                    propagate_skip(child_id, f"dependency '{task_id}' failed")

        deadline = time.monotonic() + self.timeout_seconds

        with concurrent.futures.ThreadPoolExecutor() as executor:
            # future -> task_id for all in-flight work
            active: dict[concurrent.futures.Future, str] = {}

            def enqueue_ready(newly_freed: str | None = None) -> None:
                """Submit any tasks whose deps are now all satisfied."""
                candidates = tasks if newly_freed is None else [
                    task_map[c] for c in downstream[newly_freed]
                ]
                for t in candidates:
                    if (
                        t.id not in failed_ids
                        and t.id not in (v for v in active.values())
                        and t.id not in results
                        and satisfied[t.id] == len(t.depends_on)
                    ):
                        f = executor.submit(run_task, t)
                        active[f] = t.id

            enqueue_ready()  # seed with zero-dep tasks

            while active:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    for f in active:
                        f.cancel()
                    with lock:
                        for task_id in active.values():
                            if task_id not in log:
                                log[task_id] = {
                                    "task_id": task_id,
                                    "start_time": None,
                                    "end_time": None,
                                    "status": "timeout",
                                    "attempts": 0,
                                    "error": "global timeout exceeded",
                                }
                    break

                done, _ = concurrent.futures.wait(
                    active,
                    timeout=remaining,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )

                if not done:
                    # wait() returned because timeout expired, not because work finished
                    for f in active:
                        f.cancel()
                    with lock:
                        for task_id in active.values():
                            if task_id not in log:
                                log[task_id] = {
                                    "task_id": task_id,
                                    "start_time": None,
                                    "end_time": None,
                                    "status": "timeout",
                                    "attempts": 0,
                                    "error": "global timeout exceeded",
                                }
                    break

                for future in done:
                    task_id = active.pop(future)
                    _, result, success, attempts, error = future.result()
                    end = time.time()

                    if success:
                        with lock:
                            results[task_id] = result
                            log[task_id] = {
                                "task_id": task_id,
                                "start_time": None,  # captured inside worker; omitted for brevity
                                "end_time": end,
                                "status": "success",
                                "attempts": attempts,
                                "error": None,
                            }
                            for child_id in downstream[task_id]:
                                satisfied[child_id] += 1
                        enqueue_ready(task_id)
                    else:
                        with lock:
                            failed_ids.add(task_id)
                            log[task_id] = {
                                "task_id": task_id,
                                "start_time": None,
                                "end_time": end,
                                "status": "failed",
                                "attempts": attempts,
                                "error": error,
                            }
                            propagate_skip(task_id, f"dependency '{task_id}' failed")

        self._log = list(log.values())
        return results
