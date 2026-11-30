"""Opt-in local recording: the raw audio as WAV and the server's messages as JSONL."""

import json
import os
import wave
from datetime import datetime
from pathlib import Path


class Recorder:
    """One session's two files, written synchronously in the event loop."""

    def __init__(self, wav_file, jsonl_file, sample_rate: int):
        self.sample_rate = sample_rate
        self.samples = 0
        self._closed = False
        self._wav_file = wav_file
        self._wav = wave.open(wav_file, "wb")
        self._wav.setnchannels(1)
        self._wav.setsampwidth(2)
        self._wav.setframerate(sample_rate)
        self._jsonl = jsonl_file

    @classmethod
    def open(cls, directory: Path, session: str, sample_rate: int) -> "Recorder":
        directory = Path(directory)
        fresh = not directory.exists()
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if fresh:
            directory.chmod(0o700)
        base = f"{datetime.now():%Y-%m-%d_%H%M%S}-{session}"
        stem, suffix = base, 1
        while (directory / f"{stem}.wav").exists() or (directory / f"{stem}.jsonl").exists():
            suffix += 1
            stem = f"{base}-{suffix}"
        wav_path = directory / f"{stem}.wav"
        jsonl_path = directory / f"{stem}.jsonl"
        wav_fd = os.open(wav_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            jsonl_fd = os.open(jsonl_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except OSError:
            os.close(wav_fd)
            os.unlink(wav_path)
            raise
        return cls(os.fdopen(wav_fd, "wb"), os.fdopen(jsonl_fd, "w", encoding="utf-8"), sample_rate)

    def audio(self, pcm: bytes):
        """Write the Int16 little-endian frames exactly as received."""
        if self._closed:
            return
        self._wav.writeframesraw(pcm)
        self.samples += len(pcm) // 2

    def message(self, msg: dict):
        if self._closed:
            return
        line = json.dumps({"t": round(self.samples / self.sample_rate, 3), **msg}, ensure_ascii=False)
        self._jsonl.write(line + "\n")
        self._jsonl.flush()

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._wav.close()
        finally:
            self._wav_file.close()
            self._jsonl.close()
