"""Optional Cloudflare quick tunnel: the only way in from the phone (design §8 start-up)."""

import queue
import re
import shutil
import subprocess
import threading

_TUNNEL_URL = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com")
URL_TIMEOUT_S = 30.0


def find_tunnel_url(line: str) -> str | None:
    match = _TUNNEL_URL.search(line)
    return match.group(0) if match else None


def wait_for_url(lines, timeout: float) -> str | None:
    """Read lines on a thread until a tunnel URL appears; keep draining afterwards."""
    found: queue.Queue = queue.Queue()

    def pump():
        for line in lines:
            if url := find_tunnel_url(line):
                found.put(url)
        found.put(None)

    threading.Thread(target=pump, daemon=True).start()
    try:
        return found.get(timeout=timeout)
    except queue.Empty:
        return None


def start_tunnel(port: int, which=shutil.which, timeout: float = URL_TIMEOUT_S):
    """Start `cloudflared tunnel --url` if installed. Returns (process, https URL) or None."""
    exe = which("cloudflared")
    if exe is None:
        return None
    proc = subprocess.Popen([exe, "tunnel", "--url", f"http://127.0.0.1:{port}"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc, wait_for_url(proc.stdout, timeout)
