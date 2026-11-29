"""Pairing token storage and the global failed-auth throttle (protocol v1, §7)."""

import os
import secrets
import time
from collections import deque
from pathlib import Path

TOKEN_PATH = Path("~/.config/nunchi-ears/token").expanduser()
TOKEN_BYTES = 16  # 128 bits


def load_or_create_token(path: Path = TOKEN_PATH, rotate: bool = False) -> str:
    """Return the stable token, creating (or rotating) it with mode 0600."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    token = "" if rotate or not path.exists() else path.read_text().strip()
    if not token:
        token = secrets.token_urlsafe(TOKEN_BYTES)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(token + "\n")
    os.chmod(path, 0o600)
    return token


class AuthThrottle:
    """More than `max_failures` in `window` seconds locks auth for `lockout` seconds.

    Global, not per peer: behind the tunnel every peer is 127.0.0.1.
    """

    def __init__(self, max_failures=5, window=60.0, lockout=60.0, clock=time.monotonic):
        self._max = max_failures
        self._window = window
        self._lockout = lockout
        self._clock = clock
        self._failures: deque[float] = deque()
        self._locked_until = 0.0

    def locked(self) -> bool:
        return self._clock() < self._locked_until

    def record_failure(self) -> None:
        now = self._clock()
        self._failures.append(now)
        while self._failures[0] <= now - self._window:
            self._failures.popleft()
        if len(self._failures) > self._max:
            self._locked_until = now + self._lockout
            self._failures.clear()
