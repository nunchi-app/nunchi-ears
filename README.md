# nunchi-ears

Local live speech recognition for the [Nunchi](https://nunchi-app.github.io/nunchi/) translator's
Listen mode. It runs natively on an Apple Silicon Mac (Whisper on the GPU through MLX), listens to the
dinner table through the phone's microphone, and sends live captions and final utterances, labelled by
speaker, to the PWA over a WebSocket. Audio never leaves the Mac and, unless you pass `--record`, is never
written to disk.

## Run it

Requirements: an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/), and for a phone to reach the Mac,
[cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)
(`brew install cloudflared`).

```sh
uv tool install git+https://github.com/nunchi-app/nunchi-ears   # or, in a clone: uv run nunchi-ears
nunchi-ears
```

The first run downloads the models (about 1.7 GB, see below) and creates the pairing token. Every run
then prints:

- the URL: `wss://….trycloudflare.com` when cloudflared is installed (a new one each run), otherwise
  `ws://127.0.0.1:8765`, which the PWA cannot use (it accepts only `wss:`);
- the token (stable across runs);
- the pairing link `https://nunchi-app.github.io/nunchi/#ears=<wss-url>&token=<token>` and a QR code of it.

Scan the QR code with the phone: the PWA opens Settings prefilled; nothing changes until you press Save.

| Option | Effect |
|---|---|
| `--port N` | Local port (default 8765). The server always binds 127.0.0.1; the tunnel is the only way in. |
| `--allow-origin ORIGIN` | Also accept this browser Origin (repeatable). Defaults: `https://nunchi-app.github.io`, `http://localhost:5173`, `http://localhost:4173`. |
| `--rotate-token` | Replace the token in `~/.config/nunchi-ears/token` (mode 0600). Old pairings stop working. |
| `--record [DIR]` | Also record the session to DIR (default `~/nunchi-recordings`). Off by default. |
| `--forget-voices` | Delete every remembered voice and exit. |

Stop with Ctrl+C (the tunnel stops with it).

## Recording (opt-in)

Recording is off by default. Add `--record` to keep what the phone hears:

```sh
nunchi-ears --record                          # writes to ~/nunchi-recordings
nunchi-ears --record /Volumes/disk/dinner     # or to a directory you choose
```

Each session gets two files named `YYYY-MM-DD_HHMMSS-<session>.wav` and `.jsonl`: the WAV is the raw
16-bit mono audio the phone sent, and the JSONL is one line per caption event, each with `t`, the offset
in seconds from the start. Its first line is the session's settings from the phone: the languages, the
number of people at the table and the word list. Every decoded line also gets a `line` entry, which is never
sent to the phone: where it is in the audio, its speaker, the decode times, whether it was flagged as mixed
and split, and each piece's text with the reason if it was dropped. Files are created mode 0600 inside a
directory mode 0700.

While recording is on, the PWA shows a recording mark on both halves of the conversation. Nothing is
uploaded: the audio and the log stay on this Mac. Delete the files (or the whole directory) to remove the
recording. Recording a table means recording other people: ask everyone at the table before you start.

### Review a recording and compare engines

In a clone of this repository, `scripts/bench.py` reads those files. It runs on the Mac and sends nothing
anywhere, except a cloud run you ask for. Recordings hold other people's voices: `soniox` and `deepgram` refuse
to run without `--everyone-agreed`.

```sh
cd ~/nunchi-recordings
alias bench="uv run --project ~/nunchi-ears python ~/nunchi-ears/scripts/bench.py"

bench review 2026-12-24_*.jsonl          # flagged and dropped lines, delays; one file per connection of the phone

bench run dinner.wav --engine ears --from 10:00 --to 15:00 --out ears.json
bench labels ears.json --out labels.tsv  # then correct this table by ear
bench run dinner.wav --engine tinyasr --from 10:00 --to 15:00 --languages ko,tr,en --out tiny.json
SONIOX_API_KEY=... bench run dinner.wav --engine soniox --from 10:00 --to 15:00 --out soniox.json --everyone-agreed
bench score labels.tsv ears.json tiny.json --show
```

- **`run`** plays the audio in real time, so it takes as long as the stretch you pick. Languages, word list and
  table size come from the recording. `soniox` needs `SONIOX_API_KEY`, `deepgram` needs `DEEPGRAM_API_KEY`; both get
  the options the phone would send, but not the scene text, which a recording does not hold. `ears` does not use
  remembered voices; `--fast` runs it as fast as the Mac can, without delays. `tinyasr` runs locally with no API key
  or cloud consent; prepare the pinned library and models once with `scripts/build_tinyasr.sh`.
- **`labels`** writes the lines of a run as a tab-separated table: `start`, `end`, `speaker`, `said`, `must_have`
  and the appended `language` column (guest language first when you score). Old five-column tables still read, with
  language evidence unavailable. Fix `said` and `speaker`, add rows for speech the engine missed, delete rows with no
  speech, and fill `language` (use `ko,en` or `mixed` for mixed turns). Write `[? maybe this]` for words you are not
  sure of, and list the words that matter under `must_have`, separated by commas. Label a whole stretch of talk, not
  single lines.
- **`score`** keeps the stretch-level mixed error rate (Hangul by syllable, other words whole), `must_have` recall and
  false insertions (extra heard words) plus unmatched outputs. For held-out runs it also reports per-turn language
  accuracy, guest-versus-owner side routing, wrong-side share against the first run (the Whisper baseline), short
  answers, per-language Korean CER and Turkish/English WER with deletions, misses, split/merged lines, mixed turns and
  genuinely overlapping reference turns separately. Timing uses first partial minus labelled onset and final receipt
  minus labelled end (p50/p95, eligible/miss/manual counts); unpaced or legacy runs have no timing. `dinner.jsonl` is
  what the phone showed that evening. Each engine label counts as the person it covers most, as if you had named it in
  the app.

New `run` files carry flat metadata: `clip_sha256`, `from`, `to`, `languages` (order matters, guest first), `terms`,
`paced` (bool) and `mode` (`streaming`), and each line may add `first_partial` and a manual-rescue flag. `score`
rejects incomplete runs, stopped-early runs, mismatched metadata between runs (clip fingerprint, bounds, languages,
terms, pacing or mode) and labels whose language is not in the run languages. Legacy run files stay readable but
only provisional, with timing unavailable.

**Reviewing a held-out score.** Short answers (under one second) and ambiguous overlaps (ties or one line spanning
several turns) need a listener's review before the scores are conclusive. `score LABELS RUNS... --review FILE` reads
a private tab-separated file keyed by the SHA-256 digests of the label and run files and the original label row
number (data rows from 1, excluding the header even after sorting):

```tsv
labels_sha256	run_sha256	row	lines	meaning
<sha256 of labels.tsv>	<sha256 of run file>	1	1,2	yes
```

`lines` lists the run's output lines (from 1 in file order) assigned to that reference row; an empty cell means a
miss. `meaning` is the bilingual listener's yes/no verdict on whether the meaning survived on the intended side.
Duplicates, stale digests, out-of-range rows or lines, a line owned by two rows (including a merged line claimed on
both sides), non-overlapping assignments and invalid verdicts are rejected. A reversed meaning fails even when the
language matches. Manual rescues are never counted as automatic success or timing. Without review, or when the sample
is smaller than the proposed 100 turns and 30 short answers per language, scores remain provisional; even a complete
sample only reports the proposed thresholds and never prints an automatic pass. The proposed thresholds (all
unmeasured) are per-language language accuracy above 97 %, short-answer success above 95 %, wrong-side share no
higher than the reference run, and no unexplained error increase.

**Pinned TinyASR setup (Phase A comparison).** On Apple Silicon, `scripts/build_tinyasr.sh` builds the pinned
upstream TinyASR C runtime (`src/nunchi_ears/tinyasr_pins.json`) and fetches/verifies `silero_vad.onnx`,
`tinylid.bin`, `ko.tzf`, `tr-az.tzf` and `en-ru-uk.tzf` into the private cache `~/.cache/nunchi-ears/tinyasr`
(outside the repository). Re-running the script verifies the cached files offline. No model weights or compiled
binaries belong in Git, and the normal Whisper path never loads TinyASR.

For a held-out comparison, keep audio, labels, review files and run outputs in a private directory outside both
repositories. Create the held-out `labels.tsv` from audio alone before viewing either engine's output, run both
engines on the same clip with identical bounds, language order (guest first), terms and real-time pacing, then score
with `--review`. Use `labels` only for calibration.

Any other engine can be scored too: write its lines in the format of a `run` file.

## Voice memory (opt-in, per person)

Nothing is remembered unless the owner ticks it for a named person after asking them. Only voice
fingerprints (numbers) are kept, never audio: the speaker embeddings and language votes go to
`~/.config/nunchi-ears/voices.json` (mode 0600) on this Mac and are never uploaded. A remembered voice
is recognised in later sessions under its name.

Forget one voice from the app, or every remembered voice with:

```sh
nunchi-ears --forget-voices
```

While a server is running, `--forget-voices` refuses until you stop it. The banner says how many voices
are remembered.

## Models

Downloaded on first run; no weights are in this repository.

| Model | Use | Size | Location |
|---|---|---|---|
| `mlx-community/whisper-large-v3-turbo` | recognition | 1.6 GB | `~/.cache/huggingface` |
| Silero VAD v5 (sherpa-onnx release) | voice activity | 2 MB | `~/.cache/nunchi-ears` |
| 3D-Speaker CAM++ zh+en advanced (sherpa-onnx release) | speaker embeddings | 28 MB | `~/.cache/nunchi-ears` |
| pyannote segmentation 3.0, sherpa-onnx's ungated copy | turn split | 6 MB | `~/.cache/nunchi-ears` |

Set `NUNCHI_EARS_CACHE` to keep the ONNX models elsewhere. After the first run the server makes no
network requests apart from the tunnel.

## Protocol v1

Client → server: `{"type":"hello","token":"…","sampleRate":16000,"languages":["ko","en"],"maxSpeakers":5,"terms":["Yebin","예빈"]}`
within 5 s, then binary frames of Int16 little-endian mono PCM at `sampleRate` (8000–192000; the PWA
sends 16000; at most 64 KB each), `{"type":"ping","t":…}` at least every 45 s, and `{"type":"bye"}` to
finish. Voice memory adds `{"type":"remember","speaker":"2","name":"Baba"}`,
`{"type":"rename","speaker":"v3","name":"Baba"}` and `{"type":"forget","speaker":"v3"}`.

Server → client: `ready` (with the process's `session`; `recording: true` under `--record`; `voices`, the
remembered voices as `{id, name}`, when voice memory is on), `segment` (with `name` for a remembered
voice), `drop`, `pong`, `speakers` (`{"merge":{"2":"v3"}}`: a label now goes by another), `voices` (the
new list, or `error`: `off`, `too_short`, `full`, `save`), and `error` (`auth`, `replaced`,
`bad_request`, `internal`) followed by a close. Details as in the design (§7), plus these clarifications:

- **Guest and owner languages.** `languages` carries the family's language and the owner's. The family's
  language is the first entry (the PWA sends it first); every other entry is an owner language. Only
  the owner cluster gets `role: "owner"`.
- **Ids** are unique for the life of the server process (the `session`), not per connection. A long
  utterance split at a speaker change, or a broken line split into language pieces, keeps its live
  caption's id for the first part; later parts get new ids, so ids are not always in increasing order.
- **Partials and finals** share an id. A final that is filtered out after a partial was shown sends
  `{"type":"drop","id":…}`.
- **Close codes**: 1008 after `auth` or `bad_request`, 1011 after `internal`, 1000 after `replaced`,
  `bye`, or a ping timeout, 1009 for a frame over 64 KB. A failed decode on the GPU worker is logged and
  skipped; it does not end the connection.
- `bye` closes the open utterance and sends its final before the socket closes.
- A failed hello (wrong token, bad fields, binary first) never replaces the connected client.
- **Terms** are the PWA's word list (Settings → Words and names). Entries that are not strings of 1–60
  characters without control characters are dropped and logged; at most 50 are kept. Older PWAs send
  none.
- **Voice memory messages** run in order with finals. A bad `speaker` or `name` (1–24 characters) is
  logged and ignored, never a `bad_request`. `remember` needs at least 10 s of the speaker's speech or
  5 exemplars (`too_short`); at most 20 voices are kept (`full`). Remembering a label that sounds like
  an already remembered voice folds it into that voice. A forgotten voice keeps a new session label
  for the rest of the session.

## Two-phone relay (`/room`)

For Nunchi's two-phone mode, where a guest follows the conversation on their own phone (for now only by reading).
The same port and tunnel serve a second path, `/room`, that passes messages between the owner's phone (the host)
and up to 8 guest phones. It has nothing to do with listening, and Listen keeps its own connection.

**The relay cannot read the messages.** The phones seal them with a key that is in the QR code on the owner's phone
and never reaches this server. Messages are not logged or stored, also not with `--record`.

First frame, within 5 s; `room` is 22 base64url characters chosen by the host:

- host: `{"type":"host","token":"…","room":"…"}` → `{"type":"room","guests":[1,2]}`
- guest: `{"type":"guest","room":"…"}` → `{"type":"room","host":true}`

Then:

- **Binary frames** are sealed messages, at most 64 KB. The host puts one byte in front, a guest's number or 0 for
  everyone; the relay removes it. A guest's message reaches the host with the guest's number in front.
- **Text frames** are for the relay: `ping` → `pong` (some frame at least every 45 s), and `{"type":"end"}` from the
  host. The host hears `{"type":"guest","id":1,"online":true}`, the guests hear `{"type":"host","online":false}`.
- **Errors**, then a close: `auth`, `no_room`, `ended`, `full`, `replaced`, `bad_request`.

There is one room at a time. The host can come back with the same `room` and the guests stay; a different `room` ends
the old one, and an ended room never opens again while the server runs. A phone with more than 1 MB waiting is cut off
and can join again. Only the host needs the token, and a wrong `room` never counts towards the login lock, so a
forgotten guest page cannot lock the owner out.

## Pipeline (design §8)

1. soxr resamples to 16 kHz; each utterance is peak-normalised to −3 dBFS.
2. Silero v5 (512-sample windows, start 0.5 / stop 0.35) feeds a segmenter: utterances start after 0.25 s
   of speech, end after 0.6 s of silence, are cut at 8 s, and keep 0.3 s of audio before and after.
3. Utterances of 2 s or more go through sherpa-onnx offline diarization and are cut halfway between turns
   of different speakers (pieces under 0.5 s are not cut off).
4. One GPU worker runs everything: finals before partials, a newer partial replaces a queued one.
   Partials start at 1.0 s of speech, at most every max(0.6 s, 2 × the last partial's cost), never while a
   final is queued and not after 150 ms of silence; a partial's speaker is matched once per utterance,
   join only; a partial still in its encoder pass when a final arrives skips its decode. A speculative
   final starts at 300 ms of silence and is emitted at the 0.6 s cut if speech has not resumed. Split utterances are emitted piece by piece.
5. Whisper large-v3-turbo with **one encoder pass** per piece, on a **trimmed window**: the audio plus
   1 s, at least 8 s (instead of Whisper's 30 s; mlx-whisper is pinned to 0.4.3 and patched to take the
   shorter features). A final with under 1.5 s of speech gets at least 16 s: on 8 s, short Korean lines
   lost their first syllable (서울 for 무서울); partials keep 8 s. The encoder output is reused for the restricted language detection (softmax over
   the allowed language tokens at the start-of-transcript step) and for every decode. A short window
   makes Whisper repeat the sentence, so decodes are capped at 15 tokens per second of speech + 10, cut at
   the first exact repeat and collapsed when looping; a final of 1 s or more still at the cap is redone on
   the full 30 s window. Temperatures 0.0, then 0.4 for a looping or unsure decode; no conditioning on
   earlier text. Whisper gets no prompt: on a real conversation the hello's terms as a prompt turned
   English lines into Korean or into the listed words, so the terms only widen the script check below.
   Both candidate languages are decoded when the top probability
   is under 0.8 or the speech is under 1 s, and the better average log-probability wins. `ko` needs 60 %
   Hangul letters or half its words Korean (Korean with English loanwords); other languages may hold
   Hangul only for listed terms (plus up to two syllables of particle: 예빈아) beside a Latin word. After 3
   confident utterances (≥ 0.9, ≥ 2 s) a speaker's language history is mixed in at 0.15. Partials lock
   the language detected on the first partial.
   A line that switches language comes out broken in one language, so a final with 2 s of speech or more
   is flagged when its first decode is empty, capped, unsure, or has under 2 spoken units (Hangul
   syllables, Latin vowel groups, digit groups) per second of speech. A flagged line is cut in the middle
   of its two longest VAD pauses of 0.15 s or more (pieces of at least 1 s of audio), each piece is decoded
   on its own trimmed window (8 s, even when short, to bound the cost) in its own language and never retried, and each surviving piece becomes its
   own final segment (the first keeps the line's id, all share its speaker); a line flagged only for too
   little text stays whole unless a piece changes language, and diarizer turn pieces are never cut.
6. The hallucination guard drops: no-speech > 0.6 with log-probability < −1.0; a blocklisted phrase
   (시청, 구독, 좋아요, 자막, 영상, 뉴스…입니다, "thanks for watching", "subtitles by") when log-probability
   < −0.7 or speech < 1.5 s; more than 10 Hangul syllables or 6 Latin words per second of speech;
   repetition loops (a 1–4 token run repeated 3+ times, when collapsing removes over half the tokens);
   and speech under 1 s unless no-speech < 0.4 and it either lasts at least 0.4 s or decodes with
   log-probability ≥ −0.5 (so 네, 감사합니다 and a quick "Yes." survive).
7. Speakers: CAM++ embeddings from 1 s of speech or more. Lines of 0.5–1 s only join a known voice, at
   ≥ 0.65; they never start or teach a speaker. Shorter or unmatched short lines inherit the previous
   speaker across a gap under 0.5 s, which in practice means after an 8 s cut, never across a turn-split
   cut; otherwise `null`. Join at ≥ 0.55 (≥ 0.65 for a remembered voice, so a new guest is not taken for
   a remembered relative; remembered voices never learn); a new speaker needs < 0.45, ≥ 2 s (≥ 1 s when
   `maxSpeakers` is 2) and fewer than `maxSpeakers` at the table; between 0.45 and 0.55, the best match
   without learning; under 0.45 when no new speaker can be made, `null` (unknown), never the least unlike
   person. Learning needs a single-speaker piece of ≥ 1.5 s winning by ≥ 0.1; 30 exemplars per speaker,
   scored by the mean of the top 5. Speakers are
   never merged automatically: one mixed segment would join two people for the rest of the dinner (seen
   in a live run). If one person gets two labels, name both the same in the app. The owner is the cluster
   whose confident utterances are mostly in the owner's languages (`role`; the PWA routes by language).

Session clusters live as long as the server process (one dinner), so labels survive reconnects.
Remembered voices also survive restarts (see [Voice memory](#voice-memory-opt-in-per-person)).

## Development

```sh
uv sync
uv run pytest                                   # fast suite, fake models
uv run pytest -m slow -s tests/test_e2e.py      # real models: a synthesized dinner streamed in real time
```

The end-to-end test needs macOS `say` and `ffmpeg`. It prints per-utterance latency (end of speech to
final segment), p50/p95, and peak memory. `--log-cli-level=DEBUG` shows every decode and timing.

## License

Apache-2.0, see [LICENSE](LICENSE). The models keep their own licenses and are downloaded, not
redistributed.
