#!/usr/bin/env bash
# Build the pinned TinyASR C runtime and fetch/verify its pinned model files.
#
# Everything is written to the fixed private cache ~/.cache/nunchi-ears/tinyasr; nothing is added to the repo.
# This is the only TinyASR step that uses the network. Re-running it verifies existing files and stays offline.
set -euo pipefail
umask 077

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
CACHE="$HOME/.cache/nunchi-ears/tinyasr"
MANIFEST="$ROOT/src/nunchi_ears/tinyasr_pins.json"

if [ ! -f "$MANIFEST" ]; then
    echo "missing pin manifest: $MANIFEST" >&2
    exit 1
fi

mkdir -p "$CACHE"
CACHE_REAL="$(cd "$CACHE" && pwd -P)"
case "$CACHE_REAL/" in
    "$ROOT"/*)
        echo "refusing to put the TinyASR cache inside the repository: $CACHE_REAL" >&2
        exit 1
        ;;
esac
mkdir -p "$CACHE/lib" "$CACHE/models" "$CACHE/downloads" "$CACHE/src"
chmod 700 "$CACHE" "$CACHE/lib" "$CACHE/models" "$CACHE/downloads" "$CACHE/src"

REV="$(python3 - "$MANIFEST" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8"))["upstream"]["revision"])
PY
)"
API_VERSION="$(python3 - "$MANIFEST" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8"))["upstream"]["api_version"])
PY
)"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
    echo "this pinned TinyASR build currently supports arm64 macOS (Darwin) only" >&2
    exit 1
fi

# --- pinned source checkout (sparse: source and headers only; no model blobs in the git clone) ---
SRC="$CACHE/src"
if [ ! -d "$SRC/.git" ]; then
    git -C "$SRC" init -q
fi
git -C "$SRC" remote get-url origin >/dev/null 2>&1 || git -C "$SRC" remote add origin https://github.com/dkaraush/tinyasr.git
git -C "$SRC" remote set-url origin https://github.com/dkaraush/tinyasr.git
if [ "$(git -C "$SRC" rev-parse --verify HEAD 2>/dev/null || true)" != "$REV" ]; then
    git -C "$SRC" sparse-checkout init --cone
    git -C "$SRC" sparse-checkout set include src
    git -C "$SRC" fetch -q --depth 1 --filter=blob:none origin "$REV"
    git -C "$SRC" checkout -q --detach FETCH_HEAD
fi
if [ "$(git -C "$SRC" rev-parse HEAD)" != "$REV" ]; then
    echo "TinyASR source is not at pinned revision $REV" >&2
    exit 1
fi
if [ ! -f "$SRC/include/tinyasr.h" ] || [ ! -f "$SRC/include/tinylid.h" ] || [ ! -f "$SRC/Cargo.toml" ]; then
    echo "TinyASR source checkout is incomplete: $SRC" >&2
    exit 1
fi

# --- offline Rust build and static-to-dylib link ---
CARGO_BIN=""
if command -v cargo >/dev/null 2>&1; then
    CARGO_BIN="$(command -v cargo)"
elif [ -x "$HOME/.rustup/toolchains/stable-aarch64-apple-darwin/bin/cargo" ]; then
    CARGO_BIN="$HOME/.rustup/toolchains/stable-aarch64-apple-darwin/bin/cargo"
else
    echo "cargo not found; install Rust (rustup) first" >&2
    exit 1
fi
TOOLCHAIN_DIR="$(dirname "$CARGO_BIN")"
PATH="$TOOLCHAIN_DIR:$PATH" cargo build --release --offline --features c-api --manifest-path "$SRC/Cargo.toml"
ARCHIVE="$SRC/target/release/libtinyasr.a"
if [ ! -f "$ARCHIVE" ]; then
    echo "missing built static library: $ARCHIVE" >&2
    exit 1
fi
CC_BIN="${CC:-clang}"
if ! command -v "$CC_BIN" >/dev/null 2>&1; then
    CC_BIN="$(command -v cc)"
fi
TMP_LIB="$CACHE/lib/.libtinyasr.dylib.tmp"
"$CC_BIN" -dynamiclib -Wl,-force_load,"$ARCHIVE" -o "$TMP_LIB"
chmod 600 "$TMP_LIB"
mv -f "$TMP_LIB" "$CACHE/lib/libtinyasr.dylib"

TMP_SIDECAR="$CACHE/lib/.libtinyasr.revision.json.tmp"
printf '{"revision":"%s","api_version":%s}\n' "$REV" "$API_VERSION" > "$TMP_SIDECAR"
chmod 600 "$TMP_SIDECAR"
mv -f "$TMP_SIDECAR" "$CACHE/lib/libtinyasr.revision.json"

# --- pinned models: verify before unpacking; atomic install into the private cache ---
python3 - "$MANIFEST" "$CACHE" <<'PY'
import gzip
import hashlib
import json
import os
import pathlib
import stat
import sys
import urllib.request

manifest = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
cache = pathlib.Path(sys.argv[2])
models = cache / "models"
downloads = cache / "downloads"
for directory in (models, downloads):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)

revision = manifest["models"]["revision"]
prefix = f"https://huggingface.co/TelegramMessenger/TinyASR/resolve/{revision}/models/"


def fail(message):
    raise SystemExit(f"tinyasr models: {message}")


def sha_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def valid(path, size, digest):
    try:
        info = path.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        return False
    return info.st_size == size and sha_file(path) == digest


for item in manifest["models"]["files"]:
    name = item["name"]
    packed = item["packed"]
    if not name or "/" in name or name in (".", "..") or not packed or "/" in packed or packed in (".", ".."):
        fail(f"unsafe file name in manifest: {name!r}/{packed!r}")
    expected_url = prefix + packed
    if item["url"] != expected_url or not expected_url.startswith("https://"):
        fail(f"unexpected download URL for {name}")
    unpacked_path = models / name
    packed_path = downloads / packed
    size = int(item["size"])
    packed_size = int(item["packed_size"])

    if valid(unpacked_path, size, item["sha256"]):
        print(f"model ok: {name}")
        continue

    if not valid(packed_path, packed_size, item["packed_sha256"]):
        part = downloads / (packed + ".part")
        request = urllib.request.Request(expected_url, headers={"User-Agent": "nunchi-ears-tinyasr-build"})
        print(f"downloading {packed} ...", flush=True)
        digest = hashlib.sha256()
        total = 0
        with urllib.request.urlopen(request, timeout=120) as response:
            final_url = response.geturl()
            if not final_url.startswith("https://"):
                fail(f"refusing non-HTTPS response for {packed}: {final_url}")
            with open(part, "wb") as handle:
                while chunk := response.read(1 << 20):
                    total += len(chunk)
                    if total > packed_size:
                        fail(f"{packed} download exceeded pinned size {packed_size}")
                    digest.update(chunk)
                    handle.write(chunk)
        if total != packed_size or digest.hexdigest() != item["packed_sha256"]:
            fail(f"{packed} download failed size/digest verification")
        os.chmod(part, 0o600)
        os.replace(part, packed_path)
    if not valid(packed_path, packed_size, item["packed_sha256"]):
        fail(f"{packed} failed compressed verification")

    # Only unpack after the compressed bytes matched their pinned size and SHA-256.
    part = models / (name + ".part")
    digest = hashlib.sha256()
    total = 0
    try:
        with gzip.open(packed_path, "rb") as source, open(part, "wb") as target:
            while chunk := source.read(1 << 20):
                total += len(chunk)
                if total > size:
                    fail(f"{name} expanded beyond pinned size {size}")
                digest.update(chunk)
                target.write(chunk)
    except (OSError, EOFError) as exc:
        fail(f"could not unpack {packed}: {exc}")
    if total != size or digest.hexdigest() != item["sha256"]:
        fail(f"{name} failed unpacked size/digest verification")
    os.chmod(part, 0o600)
    os.replace(part, unpacked_path)
    if not valid(unpacked_path, size, item["sha256"]):
        fail(f"{name} failed final verification")
    print(f"model ready: {name}")
PY

echo "TinyASR ready: $CACHE/lib/libtinyasr.dylib (revision $REV, API $API_VERSION)"
