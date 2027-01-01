"""scripts/bench.py and bench_engines.py: the engines against local servers, and the command line."""

import asyncio
import json
import stat
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import numpy as np
import pytest
from websockets.asyncio.server import serve

import bench
import bench_engines as engines
from bench_engines import END, Clip, Deepgram, LineBuilder, Soniox, Token
from nunchi_ears.pipeline import Engine
from test_pipeline import RATE, VOICES, FakeASR, energy_gate, silence, tone, voice_of

SR = 16000
CLIP = Clip(b"\x01\x00" * (SR // 2), SR, ("ko", "en"), ("Yebin", "예빈"))


def write_wav(path, samples, rate=SR, channels=1):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


@asynccontextmanager
async def provider(handle):
    """A local stand-in; `handle(ws)` talks to one client."""
    async with serve(handle, "127.0.0.1", 0) as server:
        yield f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"


# --- the audio -------------------------------------------------------------

def test_read_pcm_cuts_a_stretch(tmp_path):
    write_wav(tmp_path / "a.wav", np.arange(SR * 2) / SR / 4)
    whole, rate = engines.read_pcm(tmp_path / "a.wav")
    part, _ = engines.read_pcm(tmp_path / "a.wav", 0.5, 1.5)
    assert (rate, len(whole), part) == (SR, SR * 4, whole[SR:SR * 3])
    assert engines.read_pcm(tmp_path / "a.wav", 9)[0] == b""


def test_read_pcm_refuses_stereo(tmp_path):
    write_wav(tmp_path / "a.wav", np.zeros(8), channels=2)
    with pytest.raises(SystemExit, match="mono"):
        engines.read_pcm(tmp_path / "a.wav")


def test_frames_keep_every_sample():
    clip = Clip(bytes(range(250)) * 20, 8000, ("ko",))
    assert b"".join(clip.frames()) == clip.pcm
    assert len(clip.frames()[0]) == 1600


# --- lines from tokens -----------------------------------------------------

def test_a_line_closes_at_end_and_at_another_speaker():
    builder = LineBuilder(("ko", "en"))
    for token in [Token(" Not", 1.0, 1.2, "1", "en"), Token(" bad", 1.3, 1.5, None, "en"), Token("무서워", 1.6, 2.0, "2", "ko")]:
        builder.push(token, 2.5)
    builder.push(END, 3.0)
    builder.push(END, 3.1)  # nothing open: no line
    assert builder.lines == [
        {"start": 1.0, "end": 1.5, "speaker": "1", "language": "en", "text": "Not bad", "received": 2.5},
        {"start": 1.6, "end": 2.0, "speaker": "2", "language": "ko", "text": "무서워", "received": 3.0}]


def test_an_unlisted_language_keeps_the_previous_one_and_no_language_is_the_familys():
    builder = LineBuilder(("ko", "en"))
    for token in [Token("a"), END, Token("b", language="en"), END, Token("c", language="ja"), END]:
        builder.push(token, 1.0)
    assert [line["language"] for line in builder.lines] == ["ko", "en", "en"]


# --- Soniox ----------------------------------------------------------------

def soniox(text, start, end, speaker="1", language="ko", final=True):
    return {"text": text, "start_ms": start, "end_ms": end, "is_final": final, "speaker": speaker, "language": language}


def test_soniox_gets_the_phones_config_and_gives_finished_lines():
    seen = {"audio": b""}

    async def handle(ws):
        seen["auth"] = ws.request.headers["Authorization"]
        seen["config"] = json.loads(await ws.recv())
        async for message in ws:
            if message == "":
                break
            seen["audio"] += message
        await ws.send(json.dumps({"tokens": [soniox("무서", 0, 200), soniox("tail", 200, 300, final=False)]}))
        await ws.send(json.dumps({"tokens": [soniox("워", 200, 400), {"text": "<end>", "is_final": True},
                                             {"text": "<fin>", "is_final": True}]}))
        await ws.send(json.dumps({"tokens": [soniox("yes", 450, 500, "2", "en")], "finished": True}))
        await ws.wait_closed()

    async def scenario():
        async with provider(handle) as url:
            return await engines.run_cloud(Soniox(CLIP, "secret", url), CLIP)

    lines, problem = asyncio.run(scenario())
    assert problem is None
    assert seen["auth"] == "Bearer secret" and "secret" not in json.dumps(seen["config"])
    assert seen["audio"] == CLIP.pcm
    assert seen["config"]["language_hints"] == ["ko", "en"] and seen["config"]["sample_rate"] == SR
    assert seen["config"]["context"] == {"terms": ["Yebin", "예빈"]}
    assert [(x["start"], x["end"], x["speaker"], x["language"], x["text"]) for x in lines] == [
        (0.0, 0.4, "1", "ko", "무서워"), (0.45, 0.5, "2", "en", "yes")]
    assert all(x["received"] >= CLIP.duration for x in lines)  # fed in real time


def test_a_provider_error_keeps_the_lines_so_far():
    async def handle(ws):
        await ws.recv()
        await ws.send(json.dumps({"tokens": [soniox("네", 0, 100)]}))
        await ws.send(json.dumps({"error_type": "organization_balance_exhausted", "error_message": "no credit"}))
        await ws.wait_closed()

    async def scenario():
        async with provider(handle) as url:
            return await engines.run_cloud(Soniox(CLIP, "k", url), CLIP)

    lines, problem = asyncio.run(scenario())
    assert problem == "organization_balance_exhausted: no credit"
    assert [x["text"] for x in lines] == ["네"]


def test_a_stream_cut_before_the_end_is_a_problem():
    async def handle(ws):
        await ws.recv()
        await ws.close(1011, "restart")

    async def scenario():
        async with provider(handle) as url:
            return await engines.run_cloud(Soniox(CLIP, "k", url), CLIP)

    lines, problem = asyncio.run(scenario())
    assert lines == [] and problem.startswith("closed: ") and "restart" in problem


def test_a_silent_provider_times_out(monkeypatch):
    monkeypatch.setattr(engines, "FINISH_S", 0.1)

    async def scenario():
        async with provider(lambda ws: ws.wait_closed()) as url:
            return await engines.run_cloud(Soniox(CLIP, "k", url), CLIP)

    assert asyncio.run(scenario())[1] == "no end of stream within 0.1 s after the audio"


def test_a_refused_key_and_an_unreachable_server_say_so():
    async def scenario():
        async with serve(lambda ws: None, "127.0.0.1", 0,
                         process_request=lambda connection, request: connection.respond(401, "no")) as server:
            port = server.sockets[0].getsockname()[1]
            refused = await engines.run_cloud(Soniox(CLIP, "k", f"ws://127.0.0.1:{port}"), CLIP)
        gone = await engines.run_cloud(Soniox(CLIP, "k", f"ws://127.0.0.1:{port}"), CLIP)
        return refused, gone

    refused, gone = asyncio.run(scenario())
    assert refused == ([], "the server refused the connection: HTTP 401")
    assert gone[1].startswith("no connection: ")


# --- Deepgram --------------------------------------------------------------

def results(*words, final=True):
    items = [{"word": w.lower().strip("."), "punctuated_word": w, "start": s, "end": e, "speaker": who, "language": lang}
             for w, s, e, who, lang in words]
    return {"type": "Results", "is_final": final, "channel": {"alternatives": [{"words": items}]}}


def test_deepgram_gets_the_phones_options_and_gives_finished_lines():
    seen = {}

    async def handle(ws):
        seen["path"], seen["auth"] = ws.request.path, ws.request.headers["Authorization"]
        async for message in ws:
            if isinstance(message, str):
                seen["last"] = json.loads(message)
                break
        for message in [results(("Not", 0.0, 0.1, 0, "en-US"), final=False),
                        results(("Not", 0.0, 0.1, 0, "en-US"), ("bad.", 0.1, 0.2, 0, "en-US")),
                        {"type": "UtteranceEnd", "last_word_end": 0.2},
                        {"type": "UtteranceEnd", "last_word_end": -1},
                        {"type": "UtteranceEnd", "last_word_end": 0.4},  # before its words are final
                        results(("무서워", 0.3, 0.4, 1, "ko"), ("진짜", 0.45, 0.5, 1, "ko")),
                        {"type": "SpeechStarted"}, {"type": "Metadata"}]:
            await ws.send(json.dumps(message))
        await ws.wait_closed()

    async def scenario():
        async with provider(handle) as url:
            return await engines.run_cloud(Deepgram(CLIP, "secret", url), CLIP)

    lines, problem = asyncio.run(scenario())
    options = parse_qsl(urlsplit(seen["path"]).query)
    assert problem is None
    assert seen["auth"] == "Token secret" and seen["last"] == {"type": "CloseStream"}
    assert [v for k, v in options if k == "language_hint"] == ["ko", "en"]
    assert [v for k, v in options if k == "keyterm"] == ["Yebin", "예빈"]
    assert {"diarize": "true", "utterance_end_ms": "1000", "mip_opt_out": "true"}.items() <= dict(options).items()
    assert [(x["start"], x["end"], x["speaker"], x["language"], x["text"]) for x in lines] == [
        (0.0, 0.2, "1", "en", "Not bad."), (0.3, 0.4, "2", "ko", "무서워"), (0.45, 0.5, "2", "ko", "진짜")]


def test_deepgram_keyterms_keep_the_phones_limits():
    assert len(Deepgram._keyterms(["a"] * 30)) == 20
    assert Deepgram._keyterms(["a" * 200, "b" * 101, "c"]) == ["a" * 200]


def test_a_deepgram_error_is_a_problem():
    with pytest.raises(engines.ProviderError, match="bad model"):
        Deepgram(CLIP, "k").read({"type": "Error", "description": "bad model"})


# --- nunchi-ears -----------------------------------------------------------

def test_ears_runs_the_shipped_pipeline():
    engine = Engine(FakeASR(), energy_gate, lambda audio: VOICES[voice_of(audio)][0])
    audio = np.concatenate([silence(0.5), tone(2.5, 200), silence(1), tone(2.5, 440)])  # a new speaker needs 2 s
    clip = Clip((audio * 32767).astype("<i2").tobytes(), RATE, ("ko", "en"))
    lines, problem = asyncio.run(engines.run_ears(clip, paced=False, engine=engine))
    assert problem is None
    assert [(x["language"], x["text"], x["speaker"], x["received"]) for x in lines] == [
        ("ko", VOICES[200][2], "1", None), ("en", VOICES[440][2], "2", None)]
    assert lines[0]["start"] == pytest.approx(0.5, abs=0.1)
    assert lines[1]["end"] == pytest.approx(6.5, abs=0.1)


def test_ears_in_real_time_measures_the_delay():
    engine = Engine(FakeASR(), energy_gate, lambda audio: VOICES[voice_of(audio)][0])
    clip = Clip((np.concatenate([tone(1, 200), silence(0.8)]) * 32767).astype("<i2").tobytes(), RATE, ("ko", "en"))
    [line], _ = asyncio.run(engines.run_ears(clip, engine=engine))
    assert 0.5 < line["received"] - line["end"] < 1.0  # the segmenter waits 0.6 s of silence


# --- the command line ------------------------------------------------------

HELLO = {"t": 0.0, "type": "hello", "languages": ["ko", "en", "tr"], "max_speakers": 2, "terms": ["Yebin"]}


@pytest.fixture
def dinner(tmp_path):
    write_wav(tmp_path / "dinner.wav", np.full(SR * 4, 0.1))
    (tmp_path / "dinner.jsonl").write_text(json.dumps(HELLO) + "\n")
    return tmp_path


def fake_ears(monkeypatch, calls, problem=None):
    async def run_ears(clip, paced=True):
        calls.append((clip, paced))
        return [{"start": 0.5, "end": 1.0, "speaker": "1", "language": "ko", "text": " 네\t", "received": 1.25 if paced else None}], problem

    monkeypatch.setattr(engines, "run_ears", run_ears)


def test_run_uses_the_recordings_settings_and_wav_times(dinner, monkeypatch, capsys):
    calls = []
    fake_ears(monkeypatch, calls)
    out = dinner / "ears.json"
    bench.main(["run", str(dinner / "dinner.wav"), "--engine", "ears", "--from", "0:01", "--to", "3", "--out", str(out)])
    [(clip, paced)] = calls
    assert (clip.languages, clip.terms, clip.max_speakers, clip.duration, paced) == (("ko", "en", "tr"), ("Yebin",), 2, 2.0, True)
    result = json.loads(out.read_text())
    assert (result["from"], result["to"], result["problem"]) == (1.0, 3.0, None)
    assert (result["lines"][0]["start"], result["lines"][0]["end"], result["lines"][0]["received"]) == (1.5, 2.0, 2.25)
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    assert "wrote 1 lines" in capsys.readouterr().out


def test_run_options_override_the_recording(dinner, monkeypatch):
    calls = []
    fake_ears(monkeypatch, calls)
    bench.main(["run", str(dinner / "dinner.wav"), "--engine", "ears", "--languages", "ko,en", "--terms", "",
                "--max-speakers", "4", "--fast", "--out", str(dinner / "x.json")])
    [(clip, paced)] = calls
    assert (clip.languages, clip.terms, clip.max_speakers, paced) == (("ko", "en"), (), 4, False)
    assert json.loads((dinner / "x.json").read_text())["lines"][0]["received"] is None


def test_a_broken_run_is_saved_and_fails(dinner, monkeypatch):
    fake_ears(monkeypatch, [], problem="closed")
    with pytest.raises(SystemExit, match="ears stopped early: closed"):
        bench.main(["run", str(dinner / "dinner.wav"), "--engine", "ears", "--out", str(dinner / "x.json")])
    assert json.loads((dinner / "x.json").read_text())["problem"] == "closed"


@pytest.mark.parametrize("engine,variable", [("soniox", "SONIOX_API_KEY"), ("deepgram", "DEEPGRAM_API_KEY")])
def test_no_voice_leaves_the_mac_without_agreement_and_a_key(dinner, monkeypatch, engine, variable):
    monkeypatch.setattr(engines, "run_cloud", lambda *args: pytest.fail("audio was sent"))
    command = ["run", str(dinner / "dinner.wav"), "--engine", engine, "--out", str(dinner / "x.json")]
    monkeypatch.setenv(variable, "k")
    with pytest.raises(SystemExit, match="Ask everyone recorded first"):
        bench.main(command)
    monkeypatch.delenv(variable)
    with pytest.raises(SystemExit, match=f"set {variable}"):
        bench.main([*command, "--everyone-agreed"])
    assert not (dinner / "x.json").exists()


def test_an_agreed_cloud_run_streams_the_clip(dinner, monkeypatch):
    async def run_cloud(service, clip):
        assert isinstance(service, Soniox) and service.headers == {"Authorization": "Bearer k"}
        return [], None

    monkeypatch.setattr(engines, "run_cloud", run_cloud)
    monkeypatch.setenv("SONIOX_API_KEY", "k")
    bench.main(["run", str(dinner / "dinner.wav"), "--engine", "soniox", "--everyone-agreed", "--out", str(dinner / "x.json")])
    assert "k" not in json.loads((dinner / "x.json").read_text()).values()


@pytest.mark.parametrize("extra,said", [
    (["--out", "dinner.wav"], "exists"), (["--out", "no/such/x.json"], "no directory"),
    (["--out", "x.json", "--from", "9"], "no audio"), (["--out", "x.json", "--fast"], None)])
def test_run_refuses_before_any_work(dinner, monkeypatch, extra, said):
    monkeypatch.chdir(dinner)
    engine = "soniox" if said is None else "ears"
    with pytest.raises(SystemExit, match=said):
        bench.main(["run", "dinner.wav", "--engine", engine, *extra])


def test_run_without_settings_asks_for_the_languages(dinner, monkeypatch):
    (dinner / "dinner.jsonl").unlink()
    with pytest.raises(SystemExit, match="add --languages"):
        bench.main(["run", str(dinner / "dinner.wav"), "--engine", "ears", "--out", str(dinner / "x.json")])


def test_labels_then_score(dinner, monkeypatch, capsys):
    monkeypatch.chdir(dinner)
    fake_ears(monkeypatch, [])
    bench.main(["run", "dinner.wav", "--engine", "ears", "--out", "ears.json"])
    bench.main(["labels", "ears.json", "--out", "labels.tsv"])
    assert Path("labels.tsv").read_text() == "start\tend\tspeaker\tsaid\tmust_have\tlanguage\n0.5\t1.0\t1\t네\t\tko\n"
    with pytest.raises(SystemExit, match="exists"):
        bench.main(["labels", "ears.json", "--out", "labels.tsv"])
    capsys.readouterr()
    bench.main(["score", "labels.tsv", "ears.json", "--show"])
    shown = capsys.readouterr().out
    assert "ears" in shown and "0.0 %" in shown and "0:00.5  said: 네" in shown


def test_score_needs_labelled_rows_and_distinct_names(dinner, monkeypatch):
    monkeypatch.chdir(dinner)
    Path("labels.tsv").write_text("start\tend\tsaid\n1\t2\t\n")
    with pytest.raises(SystemExit, match="no labelled rows"):
        bench.main(["score", "labels.tsv", "a.json"])
    Path("labels.tsv").write_text("start\tend\tsaid\n1\t2\t네\n")
    Path("sub").mkdir()
    for path in ("a.json", "sub/a.json"):
        Path(path).write_text('{"lines": []}')
    with pytest.raises(SystemExit, match="same name"):
        bench.main(["score", "labels.tsv", "a.json", "sub/a.json"])


def test_review_prints_the_held_out_check(dinner, capsys):
    bench.main(["review", str(dinner / "dinner.jsonl")])
    assert capsys.readouterr().out == "no lines\n"


def test_fast_is_for_ears_only():
    with pytest.raises(SystemExit):
        bench.parse_args(["run", "a.wav", "--engine", "deepgram", "--out", "x", "--fast"])



# --- A1: score with metadata and review -----------------------------------

def _new_run(lines, **over):
    run = {"engine": "tinyasr", "wav": "clip.wav", "from": 0.0, "to": 10.0,
           "languages": ["ko", "tr", "en"], "terms": ["Yebin"], "max_speakers": 2,
           "problem": None, "clip_sha256": "a" * 64, "paced": True, "mode": "streaming",
           "lines": lines}
    run.update(over)
    return run


def test_score_with_review_and_matching_metadata(tmp_path, monkeypatch, capsys):
    import hashlib
    monkeypatch.chdir(tmp_path)
    Path("labels.tsv").write_text("start\tend\tsaid\tlanguage\n1\t1.5\t네\tko\n", encoding="utf-8")
    Path("tiny.json").write_text(json.dumps(_new_run([
        {"start": 1, "end": 1.5, "speaker": "1", "language": "ko", "text": "네",
         "received": 2.0, "first_partial": 1.1}]), ensure_ascii=False), encoding="utf-8")
    label_sha = hashlib.sha256(Path("labels.tsv").read_bytes()).hexdigest()
    run_sha = hashlib.sha256(Path("tiny.json").read_bytes()).hexdigest()
    Path("review.tsv").write_text(
        f"labels_sha256\trun_sha256\trow\tlines\tmeaning\n{label_sha}\t{run_sha}\t1\t1\tyes\n",
        encoding="utf-8")
    bench.main(["score", "labels.tsv", "tiny.json", "--review", "review.tsv"])
    out = capsys.readouterr().out
    assert "provisional" in out and "CER" in out and "p50" in out
    assert "pass" not in out.lower()


def test_score_rejects_stale_review_and_mismatched_runs(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.chdir(tmp_path)
    Path("labels.tsv").write_text("start\tend\tsaid\tlanguage\n1\t1.5\t네\tko\n", encoding="utf-8")
    Path("a.json").write_text(json.dumps(_new_run([
        {"start": 1, "end": 1.5, "speaker": "1", "language": "ko", "text": "네", "received": 2.0}])))
    Path("b.json").write_text(json.dumps(_new_run([
        {"start": 1, "end": 1.5, "speaker": "1", "language": "ko", "text": "네", "received": 2.0}],
        clip_sha256="b" * 64)))
    with pytest.raises(SystemExit, match="mismatch"):
        bench.main(["score", "labels.tsv", "a.json", "b.json"])
    Path("b.json").write_bytes(Path("a.json").read_bytes())
    label_sha = hashlib.sha256(Path("labels.tsv").read_bytes()).hexdigest()
    Path("review.tsv").write_text(
        f"labels_sha256\trun_sha256\trow\tlines\tmeaning\n{label_sha}\t{'0'*64}\t1\t1\tyes\n",
        encoding="utf-8")
    with pytest.raises(SystemExit, match="stale"):
        bench.main(["score", "labels.tsv", "a.json", "--review", "review.tsv"])


def test_score_legacy_run_is_readable_and_provisional(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    Path("labels.tsv").write_text("start\tend\tsaid\n1\t1.5\t네\n", encoding="utf-8")
    Path("old.json").write_text(json.dumps({"lines": [
        {"start": 1, "end": 1.5, "speaker": "1", "language": "ko", "text": "네", "received": 2.0}]}))
    bench.main(["score", "labels.tsv", "old.json"])
    out = capsys.readouterr().out
    assert "provisional" in out and "unavailable" in out and "pass" not in out.lower()


# --- A3: TinyASR engine integration and metadata ---------------------------

class FakeTinySession:
    def __init__(self, engine, language):
        self.engine = engine
        self.language = language
        self.context = None
        self.pushed = []
        self.finished = False
        self.closed = False

    def set_context(self, title=None, description=None, caption=None, score=0.0):
        assert not self.pushed, "context must precede audio"
        self.context = title

    def push(self, audio):
        self.pushed.append(audio.copy())
        self.engine.events_log.append(("push", self.language, len(audio)))
        if self.engine.fail_on_push:
            from nunchi_ears.tinyasr import TinyASRError
            raise TinyASRError(self.engine.fail_on_push)
        return self.engine.on_push(self.language, len(audio), len(self.pushed))

    def finish(self):
        self.finished = True
        self.engine.events_log.append(("finish", self.language))
        return self.engine.on_finish(self.language)

    def close(self):
        self.closed = True
        self.engine.events_log.append(("close", self.language))


class FakeTinyASR:
    def __init__(self, languages=("ko", "tr", "en"), detect_seq=None, on_push=None, on_finish=None,
                 fail_on_push=None):
        self.languages = tuple(languages)
        self.detect_seq = list(detect_seq or [])
        self.detect_calls = []
        self.sessions = []
        self.events_log = []
        self.closed = False
        self.fail_on_push = fail_on_push
        self.on_push = on_push or (lambda lang, n, count: [])
        self.on_finish = on_finish or (lambda lang: [])
        self.provenance = {"revision": "fake-rev", "models_revision": "fake-models", "api_version": 10}

    def detect(self, audio, candidates):
        from nunchi_ears.tinyasr import Detection
        self.detect_calls.append((len(audio), tuple(candidates)))
        if not self.detect_seq:
            return Detection(candidates[0], 0.9)
        item = self.detect_seq.pop(0)
        return None if item is None else Detection(item[0], item[1])

    def session(self, language):
        session = FakeTinySession(self, language)
        self.sessions.append(session)
        return session

    def close(self):
        self.closed = True


def test_run_ears_captures_first_partial_only_when_paced():
    engine = Engine(FakeASR(), energy_gate, lambda audio: VOICES[voice_of(audio)][0])
    clip = Clip((np.concatenate([tone(1.6, 200), silence(0.8)]) * 32767).astype("<i2").tobytes(), RATE, ("ko", "en"))
    [paced_line], _ = asyncio.run(engines.run_ears(clip, paced=True, engine=engine))
    assert paced_line["received"] is not None
    assert "first_partial" in paced_line and 0.5 < paced_line["first_partial"] < paced_line["received"]

    engine2 = Engine(FakeASR(), energy_gate, lambda audio: VOICES[voice_of(audio)][0])
    [unpaced_line], _ = asyncio.run(engines.run_ears(clip, paced=False, engine=engine2))
    assert unpaced_line["received"] is None
    assert "first_partial" not in unpaced_line


def test_run_tinyasr_single_language_bypasses_detect_and_sets_context():
    from nunchi_ears.tinyasr import Commit, Partial, Word

    def on_push(lang, n, count):
        if count == 2:
            return [Partial(open=(Word("안", 0.0, 0.1),), tail=(Word("녕", 0.1, 0.2, join=True),))]
        return []

    def on_finish(lang):
        return [Commit(words=(Word("안", 0.0, 0.1), Word("녕", 0.1, 0.2, join=True)))]

    fake = FakeTinyASR(languages=("ko",), on_push=on_push, on_finish=on_finish)
    clip = Clip((np.concatenate([tone(0.8, 200), silence(0.8)]) * 32767).astype("<i2").tobytes(),
                RATE, ("ko",), ("Yebin", "예빈"))
    info = {}
    lines, problem = asyncio.run(engines.run_tinyasr(clip, paced=True, engine=fake, make_gate=energy_gate,
                                                     info=info))
    assert problem is None
    assert fake.detect_calls == []
    assert len(fake.sessions) == 1
    assert fake.sessions[0].context == "Yebin 예빈"
    assert fake.sessions[0].closed and not fake.closed  # caller-owned fake stays open
    assert info["provenance"]["revision"] == "fake-rev"
    assert len(lines) == 1
    assert (lines[0]["language"], lines[0]["text"], lines[0]["speaker"]) == ("ko", "안녕", None)
    assert lines[0]["received"] is not None and lines[0]["first_partial"] is not None


def test_run_tinyasr_switches_session_replays_and_resets_first_partial():
    from nunchi_ears.tinyasr import Commit, Eou, Partial, Replace, Word

    def on_push(lang, n, count):
        if count == 1:
            return [Commit(words=(Word("stale", 0.0, 0.1),)),
                    Partial(open=(Word(f"{lang}-draft", 0.0, 0.2),), tail=())]
        return [Partial(open=(Word(f"{lang}-draft", 0.0, 0.2),), tail=())]

    def on_finish(lang):
        return [Eou(at=1.0, p=0.9), Replace(words=(Word("Hello", 0.0, 0.3),)),
                Commit(words=(Word("world", 0.3, 0.6),))]

    # Checkpoints at 0.4, 1.0, 2.0, 5.0 and end: switch ko -> en at 1.0 s.
    fake = FakeTinyASR(detect_seq=[("ko", 0.7), ("en", 0.9), ("en", 0.95)], on_push=on_push, on_finish=on_finish)
    clip = Clip((np.concatenate([tone(1.2, 200), silence(0.8)]) * 32767).astype("<i2").tobytes(),
                RATE, ("ko", "tr", "en"))
    lines, problem = asyncio.run(engines.run_tinyasr(clip, paced=False, engine=fake, make_gate=energy_gate))
    assert problem is None
    assert [s.language for s in fake.sessions] == ["ko", "en"]
    assert all(s.closed for s in fake.sessions)
    # The replayed session received the full buffered audio up to the switch point plus subsequent samples.
    assert sum(len(chunk) for chunk in fake.sessions[1].pushed) >= int(1.2 * SR)
    assert len(lines) == 1
    assert (lines[0]["language"], lines[0]["text"], lines[0]["received"]) == ("en", "Hello world", None)
    assert "first_partial" not in lines[0]


def test_run_tinyasr_resets_first_partial_on_paced_switch():
    from nunchi_ears.tinyasr import Commit, Partial, Word
    marks = []

    def on_push(lang, n, count):
        marks.append(lang)
        return [Partial(open=(Word(f"{lang}1", 0.0, 0.1),), tail=())]

    def on_finish(lang):
        return [Commit(words=(Word("Yes", 0.0, 0.2),))]

    fake = FakeTinyASR(detect_seq=[("ko", 0.6), ("en", 0.9), ("en", 0.95)], on_push=on_push, on_finish=on_finish)
    clip = Clip((np.concatenate([tone(1.2, 200), silence(0.8)]) * 32767).astype("<i2").tobytes(),
                RATE, ("ko", "en"))
    [line], problem = asyncio.run(engines.run_tinyasr(clip, paced=True, engine=fake, make_gate=energy_gate))
    assert problem is None and line["language"] == "en"
    assert "ko" in marks and "en" in marks
    assert line["first_partial"] >= 1.0  # reset when switching from ko to en at ~1.0 s


def test_run_tinyasr_drops_unresolved_turn_without_inheriting_prior_language():
    from nunchi_ears.tinyasr import Commit, Word

    def on_finish(lang):
        return [Commit(words=(Word("네", 0.0, 0.2),))]

    # First turn resolves to ko; second turn always returns None from detect().
    fake = FakeTinyASR(detect_seq=[("ko", 0.8), ("ko", 0.9), None, None], on_finish=on_finish)
    audio = np.concatenate([tone(0.6, 200), silence(0.9), tone(0.6, 440), silence(0.9)])
    clip = Clip((audio * 32767).astype("<i2").tobytes(), RATE, ("ko", "en"))
    lines, problem = asyncio.run(engines.run_tinyasr(clip, paced=False, engine=fake, make_gate=energy_gate))
    assert problem is None
    assert len(lines) == 1 and lines[0]["language"] == "ko"
    assert len(fake.sessions) == 1


def test_run_tinyasr_resamples_48k_and_preserves_lines_on_native_error():
    from nunchi_ears.tinyasr import Commit, Word

    def on_finish(lang):
        return [Commit(words=(Word("ok", 0.0, 0.2),))]

    sr48 = 48000
    t = np.arange(int(sr48 * 0.6)) / sr48
    wave48 = 0.25 * np.sin(2 * np.pi * 200 * t).astype(np.float32)
    sil48 = np.zeros(int(sr48 * 0.9), np.float32)
    clip = Clip((np.concatenate([wave48, sil48]) * 32767).astype("<i2").tobytes(), sr48, ("en",))
    fake = FakeTinyASR(languages=("en",), on_finish=on_finish)
    [line], problem = asyncio.run(engines.run_tinyasr(clip, paced=False, engine=fake, make_gate=energy_gate))
    assert problem is None and line["text"] == "ok"
    assert line["end"] == pytest.approx(0.6, abs=0.15)
    # Verify resampled sample count fed to TinyASR is ~16 kHz duration (~1.2 s including lookback/pad).
    total_samples = sum(len(chunk) for chunk in fake.sessions[0].pushed)
    assert int(0.8 * SR) <= total_samples <= int(1.6 * SR)

    # Error mid-stream after first finished turn preserves turn 1 and closes session.
    calls = {"n": 0}

    def fail_second(lang, n, count):
        calls["n"] += 1
        if calls["n"] > 30:
            from nunchi_ears.tinyasr import TinyASRError
            raise TinyASRError("boom")
        return []

    audio16 = np.concatenate([tone(0.6, 200), silence(0.9), tone(0.6, 440), silence(0.9)])
    clip16 = Clip((audio16 * 32767).astype("<i2").tobytes(), RATE, ("en",))
    broken = FakeTinyASR(languages=("en",), on_push=fail_second, on_finish=on_finish)
    lines, problem = asyncio.run(engines.run_tinyasr(clip16, paced=False, engine=broken, make_gate=energy_gate))
    assert problem == "boom"
    assert len(lines) == 1 and lines[0]["text"] == "ok"
    assert all(s.closed for s in broken.sessions)


def test_cli_run_tinyasr_metadata_offsets_no_keys_and_errors(dinner, monkeypatch, capsys):
    seen = {}

    async def fake_tiny(clip, paced=True, info=None):
        seen["clip"], seen["paced"] = clip, paced
        if info is not None:
            info["startup_seconds"] = 0.42
            info["provenance"] = {"revision": "abc"}
        return [{"start": 0.5, "end": 1.2, "speaker": None, "language": "ko", "text": "네",
                 "received": 1.8 if paced else None, "first_partial": 0.7 if paced else None}], None

    monkeypatch.setattr(engines, "run_tinyasr", fake_tiny)
    monkeypatch.setattr(engines, "run_cloud", lambda *a: pytest.fail("cloud must not be called"))
    monkeypatch.delenv("SONIOX_API_KEY", raising=False)
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    out = dinner / "tiny.json"
    bench.main(["run", str(dinner / "dinner.wav"), "--engine", "tinyasr", "--from", "1.0", "--to", "3.0",
                "--languages", "ko,tr,en", "--out", str(out)])
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["engine"] == "tinyasr" and data["mode"] == "streaming" and data["paced"] is True
    assert len(data["clip_sha256"]) == 64
    assert data["from"] == 1.0 and data["to"] == 3.0 and data["sample_rate"] == SR
    assert data["languages"] == ["ko", "tr", "en"] and data["terms"] == ["Yebin"]
    assert data["startup_seconds"] == 0.42 and data["provenance"] == {"revision": "abc"}
    assert "hardware" in data
    line0 = data["lines"][0]
    assert (line0["start"], line0["end"], line0["received"], line0["first_partial"]) == (1.5, 2.2, 2.8, 1.7)
    with pytest.raises(SystemExit, match="exists"):
        bench.main(["run", str(dinner / "dinner.wav"), "--engine", "tinyasr", "--out", str(out)])
    with pytest.raises(SystemExit):
        bench.parse_args(["run", "a.wav", "--engine", "tinyasr", "--out", "x", "--fast"])


def test_cli_run_tinyasr_saves_partial_lines_on_problem(dinner, monkeypatch):
    async def broken_tiny(clip, paced=True, info=None):
        return [{"start": 0.1, "end": 0.5, "speaker": None, "language": "en", "text": "yes", "received": 1.0}], "crashed"

    monkeypatch.setattr(engines, "run_tinyasr", broken_tiny)
    out = dinner / "broken.json"
    with pytest.raises(SystemExit, match="tinyasr stopped early: crashed"):
        bench.main(["run", str(dinner / "dinner.wav"), "--engine", "tinyasr", "--out", str(out)])
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["problem"] == "crashed" and len(saved["lines"]) == 1


def _tinyasr_cache_ready() -> bool:
    from nunchi_ears import tinyasr
    return ((tinyasr.CACHE / "lib" / "libtinyasr.dylib").is_file()
            and (tinyasr.CACHE / "lib" / "libtinyasr.revision.json").is_file()
            and all((tinyasr.CACHE / "models" / item["name"]).is_file()
                    for item in tinyasr.PINS["models"]["files"]))


@pytest.mark.slow
def test_cli_run_tinyasr_real_models_smoke(tmp_path):
    import shutil
    import subprocess

    if not _tinyasr_cache_ready() or not (shutil.which("say") and shutil.which("ffmpeg")):
        pytest.skip("TinyASR cache or macOS say/ffmpeg not available")
    aiff = tmp_path / "en.aiff"
    wav = tmp_path / "en.wav"
    subprocess.run(["say", "-v", "Samantha", "-o", str(aiff), "Hello, how are you today?"], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(aiff), "-ar", "16000", "-ac", "1",
                    "-f", "wav", str(wav)], check=True)
    with wave.open(str(wav), "rb") as handle:
        pcm = handle.readframes(handle.getnframes())
    write_wav(wav, np.concatenate([np.frombuffer(pcm, "<i2").astype(np.float32) / 32768.0, np.zeros(SR, np.float32)]))
    out = tmp_path / "tiny.json"
    bench.main(["run", str(wav), "--engine", "tinyasr", "--languages", "ko,tr,en", "--out", str(out)])
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["problem"] is None and data["mode"] == "streaming" and data["paced"] is True
    assert data["startup_seconds"] >= 0 and data["provenance"]["api_version"] == 10
    assert data["lines"] and any("hello" in item["text"].lower() for item in data["lines"])
