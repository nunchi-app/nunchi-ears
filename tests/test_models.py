import io
import tarfile

from nunchi_ears.models import ensure_model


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
