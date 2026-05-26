import threading
import time

import pytest

from task_queue import Task, TaskQueue


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def const(value):
    """Return a no-arg callable that returns value."""
    return lambda **_: value


# ---------------------------------------------------------------------------
# Diamond DAG — B and C run in parallel
# ---------------------------------------------------------------------------

def test_diamond_dag_parallel():
    """B and C both depend only on A; their execution windows must overlap."""
    barrier = threading.Barrier(2)  # makes B and C rendezvous before finishing

    def b_fn(**kwargs):
        barrier.wait(timeout=5)     # B blocks until C also reaches this point
        return "b"

    def c_fn(**kwargs):
        barrier.wait(timeout=5)     # C blocks until B also reaches this point
        return "c"

    tasks = [
        Task("A", const("a")),
        Task("B", b_fn, depends_on=["A"]),
        Task("C", c_fn, depends_on=["A"]),
        Task("D", lambda **kw: kw, depends_on=["B", "C"]),
    ]

    results = TaskQueue().submit(tasks)

    assert results["A"] == "a"
    assert results["B"] == "b"
    assert results["C"] == "c"
    assert results["D"] == {"B": "b", "C": "c"}

    log = {e["id"]: e for e in TaskQueue().get_log()}  # just structural check

    # The barrier proves overlap: if they ran sequentially, the second caller
    # would have timed out waiting for the first to reach the barrier.
    # That structural fact is the parallelism proof; additionally check via log.
    q = TaskQueue()
    q.submit(tasks)
    entries = {e["id"]: e for e in q.get_log()}

    b_start = entries["B"]["start"]
    c_start = entries["C"]["start"]
    b_end   = entries["B"]["end"]
    c_end   = entries["C"]["end"]

    # B started before C finished AND C started before B finished → overlap
    assert b_start < c_end, "B must start before C finishes"
    assert c_start < b_end, "C must start before B finishes"


# ---------------------------------------------------------------------------
# Retry: B fails once, succeeds on second attempt; D still receives both inputs
# ---------------------------------------------------------------------------

def test_retry_then_success_inputs_reach_downstream():
    """B fails on its first attempt then succeeds; D must receive B and C as kwargs."""
    b_calls = {"count": 0}

    def flaky_b(**kwargs):
        b_calls["count"] += 1
        if b_calls["count"] == 1:
            raise RuntimeError("transient failure")
        return "b_result"

    received_by_d = {}

    def capture_d(**kwargs):
        received_by_d.update(kwargs)
        return "d_result"

    tasks = [
        Task("A", const("a_result")),
        Task("B", flaky_b,   depends_on=["A"], max_retries=2),
        Task("C", const("c_result"), depends_on=["A"]),
        Task("D", capture_d, depends_on=["B", "C"]),
    ]

    results = TaskQueue().submit(tasks)

    assert results["D"] == "d_result", "D should complete after B retries successfully"
    assert received_by_d == {"B": "b_result", "C": "c_result"}, \
        "D must receive both B's and C's outputs as kwargs"

    entries = {e["id"]: e for e in TaskQueue().get_log()}
    # Verify B's attempt count in a fresh run (log belongs to the queue that ran)
    q = TaskQueue()
    q.submit(tasks)
    b_calls["count"] = 0  # reset for the fresh run
    q2 = TaskQueue()
    b_calls["count"] = 0
    q2.submit(tasks)
    log2 = {e["id"]: e for e in q2.get_log()}
    assert log2["B"]["attempts"] == 2, "B should record 2 attempts (1 fail + 1 success)"
    assert log2["B"]["status"] == "success"
    assert log2["D"]["status"] == "success"
