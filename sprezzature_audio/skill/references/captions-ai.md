# Captions / transcripts: `sprezzature-audio-captions`

Generate WebVTT (Web Video Text Tracks, the subtitle file a web page's video player reads) captions, SRT (SubRip Text, an older subtitle file most desktop players open) subtitles, or plain transcripts from any audio or video file through **[vocal-helper](https://github.com/warith-harchaoui/vocal-helper)**, the project author's whisper.cpp over-layer. It wraps **[pywhispercpp](https://github.com/absadiki/pywhispercpp)** (the whisper.cpp binding) and owns the model defaults, the word-timestamp wiring, the `min_segment_ms` hallucination guard, and the vocabulary-biasing `initial_prompt` lever (a domain-aligned prompt cut the WER (word error rate, the share of words a transcript gets wrong) by 15 to 25 percentage points in the author's sweep over the AMI (Augmented Multi-party Interaction, a public corpus of recorded meetings) corpus). The captions tier drives its `WhisperStage` on the whole file as a single segment: no VAD (voice activity detection, the step that cuts out the silences), no diarization (that lives in the `diarize` tier). The default model is **`large-v3-turbo`**: small enough to run on a laptop and accurate enough for production captions.

The script handles both video (caption track for a `<video>`) and audio-only files (transcript for a podcast or interview).

## Why it matters

WCAG (Web Content Accessibility Guidelines, the international rules a web page must follow to be usable by people with disabilities) success criterion 1.2.2 (Captions, Prerecorded) is a Level A requirement and is almost universally skipped on small-team and indie sites. The same setup as the rest of the skill's helpers (local-only, no API (application programming interface, here a paid online service the audio would be sent to), no cost per minute) makes shipping captions cheap.

## Install

One `pip install` plus a pre-download of the GGML (Georgi Gerganov Machine Learning, the compact format whisper.cpp loads, one file per model) weights:

```bash
pip install sprezzature-audio
sprezzature-audio-install
```

`vocal-helper` (and through it `pywhispercpp`, pre-compiled wheels for macOS /
Linux / Windows) is a base dependency of `sprezzature-audio`, so the installer
mostly fetches weights:

| Step | Behavior |
|---|---|
| Probe `import vocal_helper` | Skips the install if already importable, which after `pip install sprezzature-audio` it is. |
| Install via pip | Only when missing: `pip install --upgrade 'vocal-helper>=0.6.0'` from PyPI in the active interpreter. |
| Pre-download the GGML model | Via `pywhispercpp.utils.download_model` into `~/.cache/sprezzature-skill/whisper/` (`$SPREZZATURE_CACHE_DIR/whisper/` when set). |

`--model` accepts every pywhispercpp alias: `tiny[.en]`, `base[.en]`, `small[.en]`, `medium[.en]`, `large-v1`, `large-v2`, `large-v3`, `large-v3-turbo` (default). Smaller models are faster but noticeably less accurate on accents / overlapping speech.

## Generate

```bash
# Captions for a video → talk.vtt next to the file
sprezzature-audio-captions talk.mp4

# Plain transcript for an audio-only file
sprezzature-audio-captions podcast.mp3 --format text

# Specific language + SRT
sprezzature-audio-captions interview.wav --lang fr --format srt

# Smaller model for a quick draft
sprezzature-audio-captions call.m4a --model small
```

The same tool is `sprezzature-audio captions …` through the front door.

`--out PATH` overrides the default sibling-file destination. `--no-cache` bypasses the on-disk cache for a single run.

## Audio extraction

whisper.cpp needs 16 kHz mono WAV (Waveform Audio File Format, the uncompressed sound file). The script tries, in order:

1. **`video-helper`** (<https://github.com/warith-harchaoui/video-helper>) for video sources.
2. **`audio-helper`** (<https://github.com/warith-harchaoui/audio-helper>) for audio sources.
3. **`ffmpeg`** subprocess as a fallback.

Both helpers are base dependencies of `sprezzature-audio` (`audio-helper>=2.6.1`,
`video-helper>=1.7.0`), so the Python-native path is the one taken. It uses
`audio_helper.sound_converter` and `video_helper.extract_audio_track` (16 kHz
mono WAV).

If neither helper nor `ffmpeg` is available, the script exits with a list of install hints.

## Cache

A `wallet-helper` ledger, so two runs asking for the same file at the same time transcribe it once:

- Location: `~/.cache/sprezzature-skill/captions/` (under `$SPREZZATURE_CACHE_DIR` when set).
- Key: SHA-256 (Secure Hash Algorithm, 256 bits: a fingerprint that changes when any byte does) of the extracted-audio bytes + model + lang + format + prompt, truncated to 32 hex characters.
- Bypass: `--no-cache` for one run, `SPREZZATURE_NO_CACHE=1` globally.
- Clear: delete the directory.

The cache stores the final WebVTT / SRT / text body; re-runs of the same input are near-instant.

## Vocabulary biasing

Whisper's accuracy on proper nouns and jargon drops sharply without domain context. The script accepts four shapes; the first non-empty source wins:

| Flag | Meaning |
|---|---|
| `--prompt "<text>"` | Verbatim `initial_prompt` for whisper.cpp. Highest precedence. |
| `--vocab path/to/glossary.txt` | Glossary file, one term per line, `#` starts a comment. |
| `--vocab-from path` | File or directory. Directory → walked as a project root (top-level README / SKILL.md / manifests + `.md` files under `docs/`, `references/`, `src/`, …). |
| `--auto-project` | Walk upward from the source to discover the project root, then mine the whole tree. |

Beyond those flags, the resolver looks for a **sibling subtitle file** (`<stem>.vtt` / `.srt` / `.txt`); for re-captioning runs, the prior transcript is the strongest signal. Then it looks for a sibling README / `index.html`. Pass nothing to use those defaults.

The composed `initial_prompt` is in natural prose, not a comma list; Whisper was trained on continuous text, so `"The following terms may appear in the audio: Tailwind, Montserrat, OKLCH."` outperforms `"Tailwind, Montserrat, OKLCH"`. The opener is selected from a per-language template.

## Integration in the page

For `<video>`, always emit `<track kind="captions">`. Add the other kinds when they apply.

```html
<video controls preload="metadata">
  <source src="/talk.mp4" type="video/mp4">

  <!-- Speech + sound effects in the source language. Required. -->
  <track kind="captions" src="/talk.vtt" srclang="en" label="English" default>

  <!-- Translation of dialogue. -->
  <track kind="subtitles" src="/talk.fr.vtt" srclang="fr" label="Français">

  <!-- Narration of visuals for blind users.
       Out of scope for whisper — separate workflow. -->
  <track kind="descriptions" src="/talk.descriptions.vtt" srclang="en" label="Audio descriptions">

  <!-- Navigation markers. Emit when the source has chapters. -->
  <track kind="chapters" src="/talk.chapters.vtt" srclang="en" label="Chapters">
</video>
```

For `<audio>`, captions don't render in the player, so pair the file with an expandable transcript:

```html
<audio controls preload="metadata">
  <source src="/podcast.mp3" type="audio/mpeg">
</audio>
<details>
  <summary>Transcript</summary>
  <article id="transcript">…paste transcript here…</article>
</details>
```

The four `<track>` kinds:

| `kind` | Use | Source |
|---|---|---|
| `captions` | Speech + sound effects | `sprezzature-audio-captions` (this tool) |
| `subtitles` | Dialogue translation | `sprezzature-audio-translate <stem>.vtt` translates the native `.vtt` into the surrounding-text language with a text model on an OpenAI-compatible server, then emits the second `<track>`. See "Translated second track" below. |
| `descriptions` | Visual narration for blind users | Out of scope for an audio model: frame extraction + the suite's local vision model (`mistral-5-nano`). Documented as a future helper. |
| `chapters` | Navigation markers | Heuristic on long segment pauses; documented as a future helper. |

## Translated second track

`sprezzature-audio-translate` turns one caption file into **two tracks**: the
native-language `captions` (what `sprezzature-audio-captions` produced) plus a
translated `subtitles` track in the language of the **surrounding text**, the
same signal `sprezzature-accessibility` uses to pick the alt-text language. The translation
runs on the already-produced `.vtt`/`.srt`, so it never touches audio and is
decoupled from the caption backend.

```bash
# Target language auto-detected from the page that embeds the media
sprezzature-audio-translate talk.vtt --in article.html --media talk.mp4

# …or state it explicitly
sprezzature-audio-translate talk.vtt --lang fr --media talk.mp4
```

How it stays faithful and correctly timed:

- **Language.** `--lang` wins; otherwise the target language is detected from
  the `--in` document body (or `--context`). It **skips** when that language is
  already the audio's language: no redundant track.
- **Batched translation.** Cues are translated in windows of several at a time
  (default 8) in one model call, so a sentence split across cue boundaries
  translates as one thought. The reply is numbered; each translated line is
  re-attached to its **original cue's timestamps** 1:1. On a count mismatch the
  window is retried one cue at a time (which cannot misalign); an unrecoverable
  mismatch aborts loudly rather than shift subtitles.
- **Any OpenAI-compatible server.** The call goes through best-engine-ai-helper
  to the server named by `--url` (default `BEST_LLM_BASE_URL`). That server only
  has to answer `/v1/models` and `/v1/chat/completions`, as llama.cpp's
  `llama-server`, vLLM, LM Studio, Ollama and the cloud providers all do. The LLM
  (large language model, the kind of AI model that reads and writes text) is
  `BEST_LLM_TEXT`, unless the server holds a single model, which then answers.
- **Draft.** Machine translation from a local model: verify before shipping.

It prints the ready-to-paste two-`<track>` snippet (native `captions` +
translated `subtitles`) so you can wire both at once.

The social-preview tags that pair with these surfaces are `sprezzature-publish`'s, in its `references/meta-tags.md`.

## Failure modes

| Symptom | Likely cause | Fix |
|---|---|---|
| `No module named vocal_helper` (or `pywhispercpp`) | install skipped or broken | `sprezzature-audio-install`. |
| `Model … not found` on first transcribe | Pre-download skipped; whisper.cpp falls back to its own download but may fail offline | Run `sprezzature-audio-install --model <alias>` to pre-fetch, or set `SPREZZATURE_WHISPER_MODEL=/path/to/ggml-model.bin`. |
| `Neither audio-helper / video-helper nor ffmpeg is available` | No extractor on the host | Reinstall `sprezzature-audio` (it brings both helpers) or install `ffmpeg`. |
| Output is empty | Source has no audio track | Re-check the source; for video, confirm `ffprobe` finds an audio stream. |
| Bad accents or hallucinated text | Model too small for difficult audio | Use `large-v3-turbo` (default) or `large-v3`. |
| French in, English out | Language auto-detection misfired | Pass `--lang fr` explicitly. |

## Standards

- WCAG success criterion 1.2.2: Captions (Prerecorded), Level A.
- WCAG success criterion 1.2.5: Audio Description (Prerecorded), Level AA (double-A, the middle of the three conformance levels). (Captions alone do not satisfy this; audio descriptions need a separate workflow.)
- whisper.cpp licensing: MIT (Massachusetts Institute of Technology) licence, a short permissive one. Bundled GGML model files keep their original licenses (also MIT for the official OpenAI releases).

## Checklist

- [ ] Captions exist for every prerecorded video.
- [ ] Transcript exists for every prerecorded audio.
- [ ] `<track kind="captions" srclang="…" label="…">` matches the language.
- [ ] `--lang` set explicitly when the source's language is known.
- [ ] Reviewer pass before publishing; whisper makes occasional substitutions that the cache happily reuses.
