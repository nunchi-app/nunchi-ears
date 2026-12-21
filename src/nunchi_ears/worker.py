"""The single GPU worker (§8.4): finals before partials, stale partials dropped."""

import logging
import threading
from collections import deque

log = logging.getLogger(__name__)


class GpuWorker:
    def __init__(self):
        self._cv = threading.Condition()
        self._finals: deque = deque()
        self._partial = None
        threading.Thread(target=self._run, name="gpu-worker", daemon=True).start()

    def submit_final(self, job):
        with self._cv:
            self._finals.append(job)
            self._cv.notify()

    def submit_partial(self, job):
        """Queue a partial; a newer one replaces any that has not started."""
        with self._cv:
            self._partial = job
            self._cv.notify()

    def has_finals(self) -> bool:
        with self._cv:
            return bool(self._finals)

    def _take(self):
        with self._cv:
            self._cv.wait_for(lambda: self._finals or self._partial)
            if self._finals:
                return self._finals.popleft()
            job, self._partial = self._partial, None
            return job

    def _run(self):
        while True:
            job = self._take()
            try:
                job()
            except Exception:
                log.exception("GPU job failed")
            job = None  # while idle, do not keep the last job's audio alive
