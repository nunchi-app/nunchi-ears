"""Optional Cloudflare quick tunnel: the only way in from the phone (design §8 start-up)."""

import logging
import queue
import re
import shutil
import subprocess
import threading
import time

log = logging.getLogger(__name__)

_TUNNEL_URL = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com")
URL_TIMEOUT_S = 30.0
ATTEMPTS = 4
RETRY_DELAYS_S = (2.0, 4.0, 8.0)  # trycloudflare.com intermittently answers 429, so back off and retry.


def find_tunnel_url(line: str) -> str | None:
    match = _TUNNEL_URL.search(line)
    return match.group(0) if match else None


def wait_for_url(lines, timeout: float) -> tuple[str | None, str]:
    """Read lines on a thread until a tunnel URL appears; keep draining afterwards.

    Returns (url, last_line), where last_line is the last non-blank line seen, stripped.
    """
    found: queue.Queue = queue.Queue()
    seen: list[str] = []

    def pump():
        for line in lines:
            if text := line.strip():
                seen.append(text)
                if url := find_tunnel_url(text):
                    found.put((url, text))
        found.put((None, seen[-1] if seen else ""))

    threading.Thread(target=pump, daemon=True).start()
    try:
        return found.get(timeout=timeout)
    except queue.Empty:
        return None, (seen[-1] if seen else "")


def _attempt(exe: str, port: int, timeout: float):
    """Run one `cloudflared tunnel --url`; returns (process, url, last_line)."""
    proc = subprocess.Popen([exe, "tunnel", "--url", f"http://127.0.0.1:{port}"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    url, last_line = wait_for_url(proc.stdout, timeout)
    return proc, url, last_line


def start_tunnel(port: int, which=shutil.which, timeout: float = URL_TIMEOUT_S,
                 attempts: int = ATTEMPTS, delays=RETRY_DELAYS_S, sleep=time.sleep):
    """Start `cloudflared tunnel --url` if installed. Returns (process, https URL) or None."""
    exe = which("cloudflared")
    if exe is None:
        return None
    for i in range(attempts):
        proc, url, last_line = _attempt(exe, port, timeout)
        if url:
            return proc, url
        proc.kill()
        proc.wait()
        log.warning("cloudflared gave no tunnel URL (attempt %d of %d): %s",
                    i + 1, attempts, last_line or "no output")
        if i + 1 < attempts:
            sleep(delays[min(i, len(delays) - 1)])
    return None
