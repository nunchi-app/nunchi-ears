"""Model files: downloaded on first run to ~/.cache/nunchi-ears (no weights in git)."""

import io
import os
import tarfile
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

WHISPER_REPO = "mlx-community/whisper-large-v3-turbo"  # lives in ~/.cache/huggingface
CACHE = Path(os.environ.get("NUNCHI_EARS_CACHE", "~/.cache/nunchi-ears")).expanduser()
_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"

# name -> (file in CACHE, url, member to extract when the url is a .tar.bz2)
MODELS = {
    "vad": ("silero_vad_v5.onnx", f"{_RELEASES}/asr-models/silero_vad_v5.onnx", None),
    "speaker": (
        "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        f"{_RELEASES}/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        None,
    ),
    "segmentation": (
        "pyannote-segmentation-3-0.onnx",
        f"{_RELEASES}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
        "sherpa-onnx-pyannote-segmentation-3-0/model.onnx",
    ),
}


def whisper_path(repo: str = WHISPER_REPO, download=snapshot_download) -> str:
    """The cached Whisper snapshot; only the first run goes online."""
    try:
        return download(repo, local_files_only=True)
    except LocalEntryNotFoundError:
        print(f"Downloading {repo} (about 1.6 GB) ...", flush=True)
        return download(repo)


def model_path(name: str, cache: Path = CACHE) -> Path:
    return cache / MODELS[name][0]


def ensure_model(name: str, cache: Path = CACHE, models: dict = MODELS) -> Path:
    """Return the local path of a model, downloading it first if needed."""
    filename, url, member = models[name]
    path = cache / filename
    if path.exists():
        return path
    cache.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {filename} ...", flush=True)
    with urllib.request.urlopen(url) as response:
        data = response.read()
    if member:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:bz2") as archive:
            data = archive.extractfile(member).read()
    partial = path.with_suffix(".part")
    partial.write_bytes(data)
    partial.rename(path)  # atomic: a killed download never leaves a broken model
    return path
