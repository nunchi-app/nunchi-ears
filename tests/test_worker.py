import threading
import time

from nunchi_ears.worker import GpuWorker


def test_finals_run_first_in_order_and_only_the_newest_partial_runs():
    worker = GpuWorker()
    gate = threading.Event()
    ran = []
    worker.submit_final(lambda: gate.wait(5))  # hold the worker while the queue fills
    worker.submit_partial(lambda: ran.append("stale partial"))
    worker.submit_final(lambda: ran.append("final 1"))
    worker.submit_partial(lambda: ran.append("partial"))
    worker.submit_final(lambda: ran.append("final 2"))
    assert worker.has_finals()

    gate.set()
    for _ in range(500):
        if len(ran) == 3:
            break
        time.sleep(0.01)

    assert ran == ["final 1", "final 2", "partial"]
    assert not worker.has_finals()


def test_a_failing_job_does_not_stop_the_worker():
    worker = GpuWorker()
    done = threading.Event()

    worker.submit_final(lambda: 1 / 0)
    worker.submit_final(done.set)

    assert done.wait(5)
