import threading
import time

import pytest

from task_queue import Task, TaskQueue


# ---------------------------------------------------------------------------
# Linear chain
# ---------------------------------------------------------------------------

def test_linear_chain():
    """A → B → C executes in dependency order."""
    order = []

    def make_fn(name):
        def fn(**_kwargs):
            order.append(name)
            return name
        return fn

    tasks = [
        Task("A", make_fn("A")),
        Task("B", make_fn("B"), depends_on=["A"]),
        Task("C", make_fn("C"), depends_on=["B"]),
    ]

    results = TaskQueue().submit(tasks)

    assert order == ["A", "B", "C"]
    assert results == {"A": "A", "B": "B", "C": "C"}


# ---------------------------------------------------------------------------
# Diamond DAG — parallelism proof
# ---------------------------------------------------------------------------

def test_diamond_dag_parallel():
    """B and C run simultaneously in A → (B ‖ C) → D.

    A threading.Barrier(2) blocks both B and C until *both* are inside the
    barrier. If they ran sequentially the second task would never start while
    the first was blocked, the barrier would timeout, and the test would raise
    BrokenBarrierError. Passing means they must have overlapped.
    """
    barrier = threading.Barrier(2, timeout=5)
    starts: dict[str, float] = {}
    ends: dict[str, float] = {}

    def a_fn():
        return "a"

    def b_fn(A):
        starts["B"] = time.perf_counter()
        barrier.wait()          # deadlocks if C isn't running concurrently
        time.sleep(0.02)
        ends["B"] = time.perf_counter()
        return "b"

    def c_fn(A):
        starts["C"] = time.perf_counter()
        barrier.wait()
        time.sleep(0.02)
        ends["C"] = time.perf_counter()
        return "c"

    def d_fn(B, C):
        return f"{B}+{C}"

    tasks = [
        Task("A", a_fn),
        Task("B", b_fn, depends_on=["A"]),
        Task("C", c_fn, depends_on=["A"]),
        Task("D", d_fn, depends_on=["B", "C"]),
    ]

    results = TaskQueue().submit(tasks)

    assert results["D"] == "b+c"

    # Belt-and-suspenders: execution windows must overlap
    assert starts["B"] < ends["C"], "B started after C ended — not parallel"
    assert starts["C"] < ends["B"], "C started after B ended — not parallel"


# ---------------------------------------------------------------------------
# Cycle detection
# ---------------------------------------------------------------------------

def test_cycle_detection_raises_before_execution():
    executed = []

    def fn(**_kwargs):
        executed.append(True)
        return "x"

    tasks = [
        Task("A", fn, depends_on=["C"]),
        Task("B", fn, depends_on=["A"]),
        Task("C", fn, depends_on=["B"]),
    ]

    with pytest.raises(ValueError, match="Cycle detected"):
        TaskQueue().submit(tasks)

    assert executed == [], "no task should have run before cycle was detected"


# ---------------------------------------------------------------------------
# Retry: B fails once then succeeds; D still receives both inputs
# ---------------------------------------------------------------------------

def test_retry_then_success_propagates_to_downstream():
    """B raises on attempt 1, succeeds on attempt 2. D must receive B and C."""
    call_count = {"B": 0}

    def b_fn(A):
        call_count["B"] += 1
        if call_count["B"] == 1:
            raise RuntimeError("transient error")
        return "b_result"

    tasks = [
        Task("A", lambda: "a_result"),
        Task("B", b_fn, depends_on=["A"], max_retries=2),
        Task("C", lambda A: "c_result", depends_on=["A"]),
        Task("D", lambda B, C: f"{B},{C}", depends_on=["B", "C"]),
    ]

    q = TaskQueue()
    results = q.submit(tasks)

    # All four tasks completed
    assert results["A"] == "a_result"
    assert results["B"] == "b_result"
    assert results["C"] == "c_result"
    assert results["D"] == "b_result,c_result"   # D got both kwargs

    # B required exactly 2 attempts
    assert call_count["B"] == 2

    b_log = next(e for e in q.get_log() if e["task_id"] == "B")
    assert b_log["status"] == "success"
    assert b_log["attempts"] == 2


# ---------------------------------------------------------------------------
# Failed task skips downstream dependents
# ---------------------------------------------------------------------------

def test_failed_task_skips_dependents():
    def always_fails(**_kwargs):
        raise RuntimeError("permanent")

    tasks = [
        Task("A", lambda: "a"),
        Task("B", always_fails, depends_on=["A"], max_retries=0),
        Task("C", lambda B: "c", depends_on=["B"]),
    ]

    q = TaskQueue()
    results = q.submit(tasks)

    assert "A" in results
    assert "B" not in results
    assert "C" not in results

    by_id = {e["task_id"]: e for e in q.get_log()}
    assert by_id["B"]["status"] == "failed"
    assert by_id["C"]["status"] == "skipped"


# ---------------------------------------------------------------------------
# Timeout returns partial results
# ---------------------------------------------------------------------------

def test_timeout_returns_partial_results():
    def slow(**_kwargs):
        time.sleep(10)
        return "never"

    tasks = [
        Task("A", lambda: "a"),
        Task("B", slow, depends_on=["A"]),
    ]

    q = TaskQueue(timeout_seconds=0.2)
    results = q.submit(tasks)

    assert results.get("A") == "a"
    assert "B" not in results
