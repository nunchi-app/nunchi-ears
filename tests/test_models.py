import io
import tarfile

from huggingface_hub.errors import LocalEntryNotFoundError

from nunchi_ears.models import ensure_model, whisper_path


def test_downloads_plain_files_and_extracts_tar_members_once(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    (source / "vad.onnx").write_bytes(b"vad-bytes")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as archive:
        info = tarfile.TarInfo("pkg/model.onnx")
        info.size = 9
        archive.addfile(info, io.BytesIO(b"seg-bytes"))
    (source / "seg.tar.bz2").write_bytes(buf.getvalue())
    models = {
        "vad": ("vad.onnx", (source / "vad.onnx").as_uri(), None),
        "seg": ("seg.onnx", (source / "seg.tar.bz2").as_uri(), "pkg/model.onnx"),
    }
    cache = tmp_path / "cache"

    vad = ensure_model("vad", cache, models)
    seg = ensure_model("seg", cache, models)
    (source / "vad.onnx").unlink()  # a second call must not download again

    assert vad.read_bytes() == b"vad-bytes"
    assert seg.read_bytes() == b"seg-bytes"
    assert ensure_model("vad", cache, models) == vad
    assert sorted(p.name for p in cache.iterdir()) == ["seg.onnx", "vad.onnx"]


def test_whisper_uses_the_cache_and_downloads_only_when_missing():
    calls = []

    def cached(repo, local_files_only=False):
        calls.append((repo, local_files_only))
        return "/cache/snapshot"

    def missing(repo, local_files_only=False):
        calls.append((repo, local_files_only))
        if local_files_only:
            raise LocalEntryNotFoundError("not cached")
        return "/downloaded/snapshot"

    assert whisper_path("org/model", download=cached) == "/cache/snapshot"
    assert whisper_path("org/model", download=missing) == "/downloaded/snapshot"
    assert calls == [("org/model", True), ("org/model", True), ("org/model", False)]


def test_model_path_and_nested_cache(tmp_path):
    from nunchi_ears.models import model_path

    assert model_path("vad", tmp_path) == tmp_path / "silero_vad_v5.onnx"
    source = tmp_path / "m.onnx"
    source.write_bytes(b"x")
    cache = tmp_path / "deep" / "cache"

    assert ensure_model("m", cache, {"m": ("m.onnx", source.as_uri(), None)}).read_bytes() == b"x"
