import stat
import sys

from nunchi_ears.tunnel import find_tunnel_url, start_tunnel, wait_for_url

# Captured format of `cloudflared tunnel --url http://127.0.0.1:8765` (2024.x).
CLOUDFLARED_OUTPUT = """\
2026-11-29T20:01:02Z INF Thank you for trying Cloudflare Tunnel. Doing so, without a Cloudflare account, is a quick way to experiment and try it out. However, be aware that these account-less Tunnels have no uptime guarantee, are subject to the Cloudflare Online Services Terms of Use (https://www.cloudflare.com/website-terms/), and Cloudflare reserves the right to investigate your use of Tunnels for violations of such terms. If you intend to use Tunnels in production you should use a pre-created named tunnel by following: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks
2026-11-29T20:01:02Z INF Requesting new quick Tunnel on trycloudflare.com...
2026-11-29T20:01:03Z INF +--------------------------------------------------------------------------------------------+
2026-11-29T20:01:03Z INF |  Your quick Tunnel has been created! Visit it at (it may take some time to be reachable):  |
2026-11-29T20:01:03Z INF |  https://seasonal-quiet-harbor-lamp.trycloudflare.com                                      |
2026-11-29T20:01:03Z INF +--------------------------------------------------------------------------------------------+
2026-11-29T20:01:03Z INF Cannot determine default configuration path. No file [config.yml config.yaml] in [~/.cloudflared ~/.cloudflare-warp ~/cloudflare-warp /etc/cloudflared /usr/local/etc/cloudflared]
2026-11-29T20:01:03Z INF Version 2024.11.1 (Checksum 0c4ca7d...)
2026-11-29T20:01:04Z INF Registered tunnel connection connIndex=0 connection=8a2f... event=0 ip=198.41.200.13 location=ams01 protocol=quic
"""
URL = "https://seasonal-quiet-harbor-lamp.trycloudflare.com"


def test_finds_the_quick_tunnel_url_and_ignores_other_links():
    found = [url for line in CLOUDFLARED_OUTPUT.splitlines() if (url := find_tunnel_url(line))]

    assert found == [URL]
    assert find_tunnel_url("see https://api.trycloudflare.com/tunnel") is None


def test_wait_for_url_reads_lines_until_the_url():
    assert wait_for_url(iter(CLOUDFLARED_OUTPUT.splitlines(True)), timeout=1) == URL


def test_wait_for_url_gives_up_when_output_ends_without_a_url():
    assert wait_for_url(iter(["ERR failed to request quick Tunnel\n"]), timeout=1) is None


def test_wait_for_url_gives_up_after_the_timeout():
    def never():
        yield "INF starting\n"
        import time
        time.sleep(5)

    assert wait_for_url(never(), timeout=0.2) is None


def test_no_cloudflared_means_no_tunnel():
    assert start_tunnel(8765, which=lambda name: None) is None


def test_runs_cloudflared_and_returns_the_process_and_url(tmp_path):
    output = tmp_path / "out.txt"
    output.write_text(CLOUDFLARED_OUTPUT)
    args = tmp_path / "args.txt"
    fake = tmp_path / "cloudflared"
    fake.write_text(f"#!{sys.executable}\nimport sys, time\nopen({str(args)!r}, 'w').write(' '.join(sys.argv[1:]))\n"
                    f"sys.stderr.write(open({str(output)!r}).read()); sys.stderr.flush(); time.sleep(30)\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)

    proc, url = start_tunnel(8765, which=lambda name: str(fake))
    try:
        assert url == URL
        assert args.read_text() == "tunnel --url http://127.0.0.1:8765"
    finally:
        proc.terminate()
        proc.wait(5)
