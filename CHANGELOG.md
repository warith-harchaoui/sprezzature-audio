# Changelog: sprezzature-audio

## [Unreleased]

### Changed

- The scripts find and run ffmpeg, the engine probes and the benchmarked
  command through os-helper. `os_helper.unzip_folder` unpacks the OpenVoice
  archive and refuses any member bound for a path outside the cache folder.
- On an Apple silicon Mac running an x86_64 Python under Rosetta, the thread
  count is the performance cores again, where it counted every logical CPU.
  The floor rises to `os-helper>=5.1.0`.

## [1.14.0] — 2026-12-29

### Changed (breaking)

The command-line contract of the suite (lot 7, decided on 2026-12-28) now
holds for every command here. stdout carries the result alone. JSON is one
envelope, `{"ok": true, "data": <result>, "error": null}`, asked for with
`--json`.

- `sprezzature-audio-audit --format json` → `--json`. The report moves into
  `data`, so `.findings_total` becomes `.data.findings_total`. `ok` stays
  `true` when the audit finds faults; the exit code still says 1.
  `--format json` now fails with a message that names `--json`.
- `sprezzature-audio-audit` on a missing or empty track: one
  `Error: <type>: <message>` line on stderr, exit 2 as before, with a failed
  envelope on stdout under `--json`.
- `sprezzature-audio-diarize --format json`, which wrote the JSON turn list
  alone, is gone. `--format` keeps `both` and `rttm`. `--json` prints the turns
  on stdout in the envelope, `data` holding `turns`, `speakers` and `written`.
  A missing source is one `Error:` line, exit 1.
- `sprezzature-audio-benchmark --json` prints the envelope; the scores sit in
  `data`.
- Progress goes to stderr. The `→ Wrote …` and `→ N cue(s)…` lines move
  there in `captions`, `diarize`, `identify`, `pipeline`, `name` and
  `translate`. The speaker summaries of `identify` and `name` go there too. The three
  `install` commands write all their lines there, pip's output included. The
  closing hint of `voice` follows them. stdout keeps the voice list, the
  two-track snippet of `translate` and the reports.
- A failure from outside the code (a file, the network, the input) prints one
  `Error:` line and exits 1 in all these commands. Ctrl-C exits 130. Any other
  exception keeps its traceback, since it is a bug.
- `sprezzature-audio-skill` without `--install` writes its hint to stderr.

The one-line JSON report of `sprezzature-audio-narrate-*` keeps its shape:
`sprezzature-publish` reads it from the last line of stdout.

### Added

- The envelope is `os_helper.envelope`, which the whole suite shares since
  os-helper 4.4.0, now the floor. The copy `sprezzature_audio/_envelope.py`
  is gone. `sprezzature_audio/_contract.py` runs a command that is not a group
  under the same rules through the public `envelope.fail`. `FormatChoice` in
  `scripts/_click.py`, the canonical copy of the suite, refuses `--format json`.
  `tests/test_cli_contract.py` guards the contract. One of its tests imports
  the command line and checks that `requests` and `yaml` stay unloaded.
- Floors only, never a ceiling (suite rule, 2026-12-29). The caps are gone from
  `pyproject.toml` and `requirements-dev.txt`, `requires-python <3.14` among
  them. `mcp<2.0` stays, measured that day: fastapi-mcp 0.4.0 crashes on
  mcp 2.4.1, which also pulls cryptography 51, with no wheel for macOS x86_64.
  `tests/test_floors_only.py` replaces `tests/test_a_capped_extra_says_so.py`
  and refuses any other ceiling.

## [1.13.0] — 2026-12-19

### Fixed

- **`translate` and `name` ask for `mistral-5-nano` when nobody named a model.** They fell back on best-engine-ai-helper's own default, an Ollama model chosen for any user of that package: on a server holding several models, they asked for one the suite does not use. Both now resolve through `scripts/_llm.py`, as accessibility's drafter does: `OLLAMA_MODEL`, then `BEST_LLM_TEXT` (environment, then saved selection), then `mistral-5-nano`. `tests/test_the_suite_model_is_named.py`.
- The capped-extra table reads best-engine-ai-helper 1.14.1, the new floor. A `_lang.py` sync test that skipped on every run is gone; the hub's `sync_helpers.py` keeps the copies identical.

### Changed

- **Mistral 5 Nano is the suite's one local model** (`mistral-5-nano`), decided by Warith HARCHAOUI on
  2026-12-19; `qwen3-vl:8b` is no longer named anywhere in the code. Requires
  `best-engine-ai-helper>=1.14.1`, the first release on PyPI with its `server` module.
- **`translate` and `name` need only an OpenAI-compatible server.** They used to check Ollama's own `/api/tags` before calling its `/api/generate`, which shut out llama.cpp, vLLM or LM Studio. They now check `GET /v1/models` then call `/v1/chat/completions` through best-engine-ai-helper's `server` module. `--url` defaults to `BEST_LLM_BASE_URL`, which still falls back on `OLLAMA_URL`. The model is `BEST_LLM_TEXT`, unless the server holds a single model, which then answers the call. Ollama keeps working, since it answers the same routes.
- `name` takes `--llm`; `--ollama` stays as its former spelling. `make_llm_translator` replaces `make_ollama_translator`, which remains as an alias.

## [1.12.0] — 2026-12-10

### Added

- Every command line ends its `--help` on one line, after a blank one: `⭐️ on GitHub: https://github.com/warith-harchaoui/sprezzature-audio`. A test checks it for each console script. README.md and LISEZMOI.md carry one invitation to star the repository, right after the paragraph that says what the tool does.
- **`POST /v1/captions/audit`, MCP tool `audit_captions`.** The readability audit was in the library and on the command line and on neither the HTTP nor the MCP surface. The route takes the command's five thresholds with the same defaults and answers its JSON report.
- `parse(text, ordered=False)` keeps a track's own cue order; `plain(text)` returns the words a viewer sees, markup removed and character references spelled out.

### Fixed

- **A cue's text no longer breaks the WebVTT around it.** A blank line inside a cue ended it, and every reader, this package's included, dropped what followed; `-->` in a payload read as a timing line; a bare `<` or `&` opened markup that was not there. The writer folds blank lines, replaces `-->` with an arrow, escapes `&` and `<` that are text while keeping WebVTT tags, and keeps identifiers and voice names on one line. SubRip spells character references out.
- **The caption audit judges what the viewer sees.** It read a sorted copy, so cues out of order passed as readable although `cue-reversed` announced them; it now reads the file's order. It counted `<i>` and `<c.yellow>` as characters, which inflated reading speed and line width. A threshold of zero or below is refused.
- **Speaker names survive conversion.** `parse_caption_cues` dropped the speaker the reader had found, so `convert_captions` turned a speaker-labelled WebVTT into SubRip or text without names, and `sprezzature-audio-name` paired voice tags with cues by position, shifting every name after an untagged cue.
- **The merge no longer crashes on odd input.** A label such as "²" (`isdigit` but not `int`), a turn missing a key, a malformed JSON file: each now gets a message naming the file and exit 1, or a 422 on the HTTP surface. A `--speakers` file that does not exist is an error instead of being skipped in silence.
- **WER and DER refuse what they cannot measure.** An empty reference used to score WER 2.0 or DER 75.0; it now raises `ValueError` (HTTP 400). Reversed, negative or non-finite segments, and segments past a day, are refused before any frame is allocated: `"end": 1e308` used to take the HTTP worker down. WebVTT markup is no longer scored as words.
- **DER finds its label mapping in polynomial time.** The brute force enumerated `(R + H)! / R!` mappings and rescored every frame for each, half a billion for eight speakers a side; the Hungarian method gives the same optimum, and an hour with eight speakers a side scores in a tenth of a second. Two unmatched hypothesis speakers talking at once now count as two false alarms, not one. The eight-speaker ceiling is gone; a hypothesis speaker who matches nobody maps to `null`.
- **`sprezzature-audio-benchmark` answers a wrong file in one line**, exit 2, instead of a traceback: a missing path, an RTTM file with no `SPEAKER` line, a file that is not UTF-8.
- **The HTTP surface bounds its work.** Merge turns have a schema, documents hold at most ten million characters, and a WER table past a hundred million cells gets a 413.
- `--batch-size` of `translate` must be at least 1; zero raised from inside the loop and a negative size wrote an empty track. A narration `--segments` file that is not JSON is named in the error.

## [1.11.2] — 2026-11-21

### Added

- **Files made with a model say so, in their metadata and nowhere visible.** A narration's audio file carries the sentence « généré avec l'aide de l'IA de sprezzature par deraison.ai » and « generated with the help of sprezzature AI by deraison.ai » (WAV: `LIST`/`INFO` `ICMT`; MP3, OGG, FLAC, Opus, M4A: the comment tag plus `ai_generated_fr`, `ai_generated_en` and the IPTC term `digital_source_type=trainedAlgorithmicMedia`, through `ffmpeg -c copy`, no re-encoding). Transcripts, translations, speaker-labelled captions and narration cues in WebVTT carry it as a `NOTE` block before the first cue, never in a cue. SubRip and plain text have no header and are left untouched. Nothing is audible, nothing is displayed. New `scripts/_provenance.py` and a test that parses the produced WebVTT and checks no cue holds the mention.

## [1.11.1] — 2026-11-19

### Changed

- The licence line reads `Copyright (c) 2026, Warith Harchaoui` in LICENSE, README.md and LISEZMOI.md; the licence is unchanged, BSD 3-Clause.

- The project name is written `sprezzature`, all lowercase, even at the start of a sentence, in every displayed string and document (API title, MCP server description, comments, examples). Code identifiers such as `SprezzatureCommand` and `SPREZZATURE_*` do not change.
- **Helper dependencies capped at their next major.** `best-engine-ai-helper<2`, and where they were open `vocal-helper<6`, `video-helper<3`, `audio-helper<3`: AI Helpers moved several majors in two weeks (vocal-helper 3 → 5), and an open bound let a future major land unannounced. Checked against the current releases on 2026-11-16: the suite passes.
## [1.11.0] — 2026-11-12

### Added

- **The skill ships with the package.** `SKILL.md`, its reference pages and its trigger catalogue lived only in the sprezzature hub; they are now in `sprezzature_audio/skill/` and inside the wheel, so `pip install sprezzature-audio` carries all five surfaces: the library, the command line (click), the HTTP (HyperText Transfer Protocol, the request-and-reply exchange a browser uses to fetch every page) API (application programming interface, the requests one program sends another) with its Dockerfile and `docker-compose.yml`, the MCP (Model Context Protocol, the protocol through which AI agents call tools in English) server through fastapi-mcp, and the skill. `sprezzature-audio-skill` (also `sprezzature-audio skill`) reports whether the copy an agent reads is in step; `--install` copies it into `~/.claude/skills/sprezzature-audio` (`--agent opencode` for `~/.opencode/skills`), moving a copy that differs to `skills-superseded/` first; `--path` prints the folder. `sprezzature_audio.skill_path()` returns it from Python.

### Docs

- README.md, LISEZMOI.md, TRIGGERS.md and the skill said the skill was kept in the sprezzature hub, and the skill still opened on a note that the scripts had "moved out of this monorepo". Both now describe the skill inside the package and the command that installs it; README.md and LISEZMOI.md name the five surfaces, and EXAMPLES.md shows `sprezzature-audio tools`, the HTTP and MCP server, and the skill command.
- LANDSCAPE.md and PAYSAGE.md still said `sprezzature-audio-audit` "needs nothing but the standard library", the claim 1.10.4 removed from the help, README.md and LISEZMOI.md. It imports click; what it does not need is a model or a network.
- CONTRIBUTING.md said the pre-push hook "runs the same steps as CI (continuous integration, the checks GitHub runs on every push)" and listed mypy among CI's steps. CI runs `ruff check` and `pytest` on Python 3.12, plus a job that installs and imports the package on 3.10; mypy runs in the hook only. A new command now also takes a row in the skill.
- README.md and LISEZMOI.md list the flags the three narration commands share, `--lexicon` and `--check` among them, and `install-diarize --no-download`. The skill's output contract names every field of the narration report, and its dead pointer to `tests/fixtures/audio/README.md` is gone.
- Acronyms are defined at their first use in LANDSCAPE.md, PAYSAGE.md, TRIGGERS.md, CODING.md, CONTRIBUTING.md, EXAMPLES.md and the skill's reference pages.

## [1.10.4] — 2026-11-08

### Fixed

- **The MCP handshake announced a sentence as the server's version.** fastapi-mcp 0.4 calls `Server(self.name, self.description)`, and the second positional parameter of `Server` is the version. `serverInfo.version` is now the package version and the description goes to `instructions`.
- **`sprezzature-audio-narrate-*` on a missing `--segments` file** printed a `FileNotFoundError` traceback. It now says `No such file: <path>` and exits 1, like the other tools.

`tests/test_the_small_surfaces_tell_the_truth.py` holds both; each test fails on the previous code.

### Docs

- `sprezzature-audio audit` was described as "Standard library only" in its front-door help, the README and LISEZMOI. It imports click; what it does not need is a model or a network, and that is what they now say.
- The front-door help of `narrate` and the package docstring still called Kokoro "the default voice", with OpenVoice and Chatterbox "behind their own extras". There are no extras, and the engine is the router's call.
- LANDSCAPE and PAYSAGE: `sprezzature-figures` has 168 chart kinds, not 167.
- Comments in `scripts/name_from_transcript.py` and `scripts/translate_captions.py` described the backend as read from the environment, and the first one best-engine-ai-helper as an optional extra.

## [1.10.3] — 2026-11-05

### Docs

- README and LISEZMOI: Kokoro's 54 built-in voices speak eight languages, not
  nine; the how-it-works figure says so too.
- README, LISEZMOI and TRIGGERS.md no longer call Kokoro "the default". `narrate` is Kokoro's front-door name; which engine reads a document is `speaker-helper`'s router's answer (`backend="auto"`, chatterbox offline in 0.15.2), and TRIGGERS.md told the agent to run Kokoro unless the user named another engine, which is the caller choosing. It now says to ask the router (`speaker-helper --language <lang> route --condition offline`).
- `install-diarize` was described as running `pip install nemo_toolkit[asr]`. It checks that NeMo imports and installs it only when it does not, which after a base install is never (README, LISEZMOI, EXAMPLES.md).
- The figure said translation reads "the same environment variables every model call in the suite reads". `translate` and `name` hand best-engine-ai-helper the backend, the server (`--url`, default `OLLAMA_URL`) and the model explicitly; only `SPREZZATURE_LLM_TIMEOUT` comes from the environment. Both figures redrawn.

## [1.10.2] — 2026-11-05

### Changed

- The front door `sprezzature-audio` (and `make-audio`) answers `-V` as well as `--version`, like every per-tool command already did; it was a usage error. `tests/test_the_front_door_answers_both_version_flags.py` holds both flags against the installed version.

### Docs

- The docstring of `scripts/identify_from_titanet.py` said the TitaNet checkpoint could be overridden with a `NEMO_TITANET_MODEL` environment variable. Nothing reads it; the claim is removed and `--model` remains the one override.

## [1.10.1] — 2026-11-05

### Fixed

- **`translate` and `name` call the server they check.** Both probed `--url` (default `OLLAMA_URL`) and then called `best_engine_ai_helper.llm.chat` with no endpoint, so the call went to best-engine-ai-helper's own setting, localhost by default. In the compose stack the probe passed against the `ollama` service and the translation failed against localhost. `make_ollama_translator(url=...)` and the name guesser now pass `engine={"backend": "ollama", "base_url": url, ...}`. `tests/test_the_llm_call_goes_where_the_probe_went.py` checks the URL reaches `chat`, with a stub and no server; it fails on the previous code.

### Changed

- **`best-engine-ai-helper>=1.11.0`**, up from 0.4.0. `chat(engine=...)` exists from 1.1.0, and 1.0.0 to 1.10.0 all cap `os-helper` below 3 or 4, which this package's `os-helper>=4` excludes; 1.11.0 is the first release that has both. Read off the PyPI index, and the floor table in `tests/test_a_capped_extra_says_so.py` follows.
- **Compose keeps the voices.** A second named volume, `voice-cache`, is mounted on the container's `~/.cache`, where the narration weights land (they do not follow `SPREZZATURE_CACHE_DIR`). Until now every `docker compose down` threw them away.

### Removed

- `scripts/requirements-narrate-kokoro.txt` and `scripts/requirements-narrate-chatterbox.txt`. Nothing referenced them since both engines moved into the base install, and their comments described code that is gone. The OpenVoice file stays, because a wheel cannot carry its git URL; its stale note about best-engine-ai-helper is corrected.

### Docs

- **Commands that a wheel does not have.** `sprezzature-audio-voice` printed `python3 narrate_post.py` (a script of another package) as the next step, and `pip install -r requirements-narrate-<engine>.txt` when an engine could not sample; the installers and the NeMo error printed `python scripts/...` paths. They now print the console scripts, and `sprezzature-audio-voice --help` shows them too. `sprezzature-audio-install-voice --help` now describes what it does for Kokoro.
- **Caches.** Narration weights do not follow `SPREZZATURE_CACHE_DIR`; the README and LISEZMOI no longer say they do, and describe the compose volume below.
- **`scripts/_lang.py`** said `langdetect` was optional and declared only in `requirements-*.txt` files. It is a base dependency of every package that ships the file; the guarded import is for a copy run on its own.
- **Smaller corrections.** Audio extraction goes through `video-helper` first, then `audio-helper`, then `ffmpeg`; the narration report's extra keys are listed; CONTRIBUTING and CODING give CI's exact commands (`ruff check`, `mypy` twice, `pytest -q`, `requirements-dev.txt`) and no longer advise `ruff format .`; LANDSCAPE and PAYSAGE no longer list best-engine-ai-helper as a brick of the suite, and PAYSAGE uses French spacing before `:` `;` `?` `!`; comments in `pyproject.toml`, `mypy.ini`, `requirements-dev.txt` and the pre-push hook no longer describe extras or a numpy-free CI.

## v1.10.0 (2026-11-04): click everywhere, and a front door that passes --help on

### Changed

- **No argparse left in the command lines.** The last eight parsers are click now, through `scripts/_click.py`: `sprezzature-audio-audit`, `-benchmark`, `-voice`, `-install`, `-install-diarize`, `-install-voice`, the three `-narrate-*` commands (their shared parser in `scripts/_speaker.py`) and `sprezzature-audio-mcp`. Option names, defaults, choices and exit codes are unchanged; usage errors still exit 2. Every `main` takes an optional `argv`. The help reads the click way (`Usage:`, `-h`, `-V`), and `sprezzature-audio-mcp` gained `-V`. `scripts/_argparse.py` stays, unused here, because it is the canonical copy the hub syncs to the other bricks.
- **`sprezzature-audio TOOL --help` shows the tool's own flags.** The sub-commands of the front door no longer have a help option of their own, so `--help` after a tool name reaches the tool; `-- --help` is no longer needed. Same under `make-audio`.
- **The Docker image serves `/mcp` too.** Its command is `sprezzature-audio-mcp --host 0.0.0.0 --port 8000` instead of plain uvicorn: the same FastAPI app with the MCP endpoint mounted on it, so one container answers `/v1/...` and `/mcp` on one port. `docker-compose.yml` states the same command.
- **Landscape: the light-install rating is one star, not five.** Since 1.9.0 the base install carries torch, through NeMo and Chatterbox, so `sprezzature-audio` rates like them on "Light install without torch". Corrected in LANDSCAPE, PAYSAGE and both CSVs; both maps regenerated with `standpoint` (39.2 % and 15.5 % of the variance, 54.7 % together), and the loadings quoted in the prose follow.
- **Tests.** `test_every_command_is_click.py` runs every console script with `--help` and asserts a click usage line under its own name, asserts no module imports argparse, and checks the front door passes `--help` through. It replaces the `prog=` scan in `test_console_scripts_exist.py`, which had become all skips.

### Docs

README, LISEZMOI, TRIGGERS and EXAMPLES rewritten against the code as it stands, and the smaller docs corrected where they described the extras that 1.9.0 removed.

- **Every tool is documented.** The README listed seven speech tools and five narration ones as "six scripts"; it now lists all fifteen, with the console script and the front-door sub-command of each, plus `sprezzature-audio tools` and `sprezzature-audio-mcp`. LISEZMOI had lost the audit and narration tables entirely; it now has the same sections and facts as the README.
- **Narration examples that could not run.** `make-audio narrate post.md --out post.mp3` does not exist: the narration commands take `--segments` (a JSON list of blocks) and `--out-dir`, and write `narration.wav` and `narration.vtt`. The examples now say so.
- **A library name that does not exist.** `audio.synthesise(...)` was shown; there is no such attribute. The model-backed names are `transcribe`, `diarize`, `translate_cues`, `narrate` and the others in `_LAZY`, now shown with their real signatures. `word_error_rate` takes word lists, not strings, and the example now calls `normalise_words` first.
- **`make-audio captions --help`** was said to show the tool's flags, and did not: the front door answered `--help` itself. It now passes it to the tool (see Changed below).
- **`NEMO_DIAR_MODEL`** was listed as an environment variable. Nothing reads it; the checkpoint is chosen with `--model`. Removed from the README, LISEZMOI, LANDSCAPE, PAYSAGE and the `diarize_from_nemo` docstring. `OLLAMA_URL`, `SPREZZATURE_AUDIO_HOST` and `SPREZZATURE_AUDIO_PORT`, which the code does read, were missing and are now listed.
- **`sprezzature-audio-name`** was described (in its front-door help) as asking a local model. It matches introduction and vocative patterns, and calls a local model only with `--ollama`. Its default output name for `meeting.speakers.vtt` is `meeting.speakers.speakers.json`, so the examples now pass `--out`.
- **The voice engine.** The docs now say that this package does not choose it and neither should the caller: `speaker-helper`'s router decides, `sprezzature-publish` asks it, and Kokoro is the default.
- **Install.** One `pip install`, `[dev]` as the only extra, ffmpeg alongside espeak-ng, the Chatterbox weights (about 1 GB) and the OpenVoice requirements file that a wheel cannot carry. The Kokoro download is two files, about 354 MB.
- **Surfaces.** The README and LISEZMOI now document the HTTP routes with their `operation_id`, the MCP endpoint at `/mcp`, Docker and compose, and the skill. TRIGGERS now routes on the domain's vocabulary rather than on phrasings, lists every tool and the six MCP tools, and has one table of what to call on every surface.
- **The MCP module docstring** described colour tools (`check_contrast`, `simulate_color_blindness`, `get_palette`) copied from another brick. It now names the six tools this server publishes.
- **CODING, CONTRIBUTING, LANDSCAPE, PAYSAGE** no longer describe optional extras, a torch-free caption tier, or a base install of `click` and `langdetect`.

## v1.9.0 (2026-11-01): one `pip install`, and the extras are gone

### Changed — the whole packaging

**`pip install sprezzature-audio` now installs everything this package does.**
Captioning, diarization, speaker ID, translation, narration, the HTTP surface
and the MCP surface. Eleven extras became **two**, and neither is a feature:
`[dev]` is the test toolchain, and `[narrate]` is a deprecated empty alias.

The state it replaces is worth writing down, because it is why this happened.
The base install was **two** dependencies — `click` and `langdetect` — so
`pip install sprezzature-audio` gave four packages and could not narrate,
transcribe, diarize or translate. Choosing the right extra was a thing a
reader had to know *before* the package could do its job. And `[all]` did not
include narration, so "install everything" installed a package that could not
do the thing it exists to do.

Measured before and after: base 4 packages → **195**, resolving torch 2.15.0,
numpy 2.5.4, onnxruntime 1.31.1, nemo-toolkit 3.0.0.

### Two consequences, stated rather than discovered

- **`requires-python` is now `>=3.10,<3.14`.** `vocal-helper`,
  `audio-helper`, `video-helper` and `speaker-helper` all declare `<3.14` at
  the floors this manifest names — read off the PyPI simple index, not off any
  installed copy. While they sat behind extras the base resolved on 3.14 and a
  reader who never asked for a voice was not refused the interpreter. One
  `pip install` means the ceiling is the package's own, so the package
  declares it instead of handing out
  `ERROR: Could not find a version that satisfies the requirement`.

- **torch comes with it**, through `speaker-helper[chatterbox]`. The router
  answers chatterbox for `offline` and kokoro for `online_realtime`, and it
  has **no notion of what is installed** — measured: `speaker_helper.router`
  contains no `check_install`, no `find_spec`, no `importlib`. Shipping only
  the light engine would have left the default offline path naming an engine
  that is not there.

  A guard removed in this release claimed the opposite, from a real incident:
  installing `chatterbox-tts` once downgraded torch 2.8 to 2.6 and broke an
  unrelated package. That risk was checked rather than assumed, and it does
  not apply: `speaker-helper[chatterbox]` declares `torch>=2.0.0`, **a
  floor**, and does not depend on `chatterbox-tts` at all — which declares
  `torch==2.6.0`, an exact pin. Two packages with similar names and opposite
  dependency shapes. The guard was replaced by one that asserts the property
  that keeps the base safe: nothing this manifest names may pin or cap torch.

### Removed

- `[captions]`, `[diarize]`, `[translate]`, `[api]`, `[mcp]`,
  `[narrate-chatterbox]`, `[narrate-openvoice]`, `[narrate-kokoro]`, `[all]`.
  `[narrate-kokoro]` was a pure alias of `[narrate]` with no content of its
  own. `[narrate-openvoice]`'s own comment claimed it *had* to stay an extra
  because OpenVoice ships from GitHub with no wheel — true of the weights,
  false of the line, which only ever named `speaker-helper[openvoice]`, an
  ordinary PyPI extra. The git URL lives in
  `scripts/requirements-narrate-openvoice.txt`, which
  `sprezzature-audio-install-voice` reads.

- `[narrate]` survives, **empty and deprecated**. `sprezzature-publish` and
  `sprezzature-video` both ask for `sprezzature-audio[narrate]`, and the index
  still serves 1.5.0, where `[narrate]` is the real thing and the base has no
  voice. Removing the name would make pip print `does not provide the extra`
  and **exit 0** — measured, not assumed — so those two would quietly install
  without a voice. Delete it once 1.9.0 is on PyPI and both siblings name
  `sprezzature-audio>=1.9.0` plain.

### Fixed — six places that encoded the extras and would have lied

Every one of these was found by a guard, which is the point of having them:

- `_speaker.py`'s `INSTALL_HINT` named `[narrate-chatterbox]` and
  `[narrate-openvoice]`, both now gone.
  `tests/test_the_kokoro_voice.py` checks every `sprezzature-audio[...]`
  string in that file against the manifest's real extras.
- `__init__.py`'s `_LAZY` table carried `(module, extra)` and the extra was
  used to build the install line. It is `name -> module` now, and the
  ImportError says "broken install" instead of sending a reader after an extra
  that does not exist. **The laziness is kept and is now the only thing
  keeping the promise**: torch and nemo are installed on every machine that
  has this package, so nothing but a test can notice an eager import creeping
  into `import sprezzature_audio`.
- `_tools.py`'s `TOOLS` table named an extra per tool; all eight are `""`,
  which the message function already handled.
- `api.py` and `mcp.py` told the reader to install `[api]` / `[api,mcp]`.
- `install_narrate.py` carried four stale extra names and the sentence "it
  comes with any of the narration extras".
- `benchmark_stt.py` named `[captions]`.
- The `Dockerfile` comment credited `[narrate-kokoro]` for declaring
  `espeakng-loader`.

### Changed — two guards whose premise dissolved

- **`test_a_capped_extra_says_so.py` reads the base too.** It scanned
  `EXTRAS` only, so the instant the floors moved, eight parametrised cases
  went red saying "no extra names this any more" — true, and exactly the wrong
  conclusion. The base is now read under a `_BASE` sentinel, and the ceiling
  rule splits in two: an **extra** announces its ceiling in the comment above
  it (the original rule), and the **base** announces it in `requires-python`,
  where pip tells the reader before anything downloads. A second test catches
  the opposite rot — a ceiling declared that the graph no longer needs, which
  refuses an interpreter that would work and which nothing else would notice
  because nothing fails. Both sabotage-checked: dropping the ceiling fails
  with "a ceiling to declare", widening it to `<3.20` fails with "cannot be
  installed on 3.14, 3.15".

- **`test_the_library_surface.py`** checked that each lazy name pointed at a
  real *extra*; it now checks it points at a real *module*, which is what can
  be wrong. Its blocked-distribution list was "top-level distributions that
  only an extra installs" and is now "the heavy half of this package's own
  graph" — the same check, load bearing for a new reason.

## v1.8.0 (2026-11-01): kyutai leaves, and two floors stop describing versions nobody installs

### Removed

- **The `kyutai` narration engine, entirely.** Gone: the `[narrate-kyutai]`
  extra, the `sprezzature-audio-narrate-kyutai` console script,
  `scripts/narrate_kyutai.py`, and its entries in `_speaker.py`'s
  `BACKEND_FOR` and `INSTALL_HINT`. If you installed the extra or called the
  script, both are gone in this release — the remaining engines are `kokoro`,
  `chatterbox` and `openvoice`.

  The licence was never the reason, whatever `LANDSCAPE.md` used to imply. The
  reason is that nothing selected it. For the voices, this package goes
  through `speaker-helper`, and `speaker-helper`'s router answers **chatterbox
  offline** (Turbo for English, Multilingual elsewhere) and **kokoro
  streaming**. A fourth engine behind an extra is a surface that exists, costs
  a wrapper, a script, an extra and four lines of mapping to keep coherent,
  and is never the router's answer.

  `LANDSCAPE.md` and `PAYSAGE.md` keep their Kyutai row: it is a survey of the
  field, and dropping a real engine from a survey because this package no
  longer wraps it would make the survey lie. The sentence claiming the extra
  exists was corrected instead.

### Changed

- **`speaker-helper>=0.11.0` becomes `>=0.14.1,<1`, in all three narration
  extras.** The old floor imported fine, resolved fine, and *routed
  differently* — which is the hard kind of wrong. `route()` and `RouteRequest`
  have been there since 0.8.0, so nothing about the API forced a move;
  `OFFLINE_RATIFIED_ENGINE` arrives in **0.12.0**, and below it the ratified
  choice of chatterbox for offline French is not pinned at all. An install
  satisfying `>=0.11.0` could narrate French in another voice while every
  import succeeded and every test passed.

  Read off the published wheels, version by version — 0.8.0, 0.11.0, 0.12.0,
  0.13.0, 0.14.0, 0.14.1 — not off the editable installed here, whose
  `dist-info` says 0.13.0 while its source says 0.14.1.

  The floor is 0.14.1 and not 0.12.0 because 0.14.1 is the version actually
  *measured*: asked for both languages offline it answers chatterbox. 0.12 and
  0.13 carry the table and were not run.

- **`audio-helper>=1.6.0` becomes `>=2.6.1,<3`**, in `[captions]`,
  `[diarize]`, and the two `requirements-*.txt` that mirror them. The index
  serves 2.6.1; the floor named a version a major behind that nobody has
  installed for months. The three names this package actually calls —
  `get_audio_duration`, `sound_converter`, `load_audio` — were checked in the
  wheels of both 1.6.0 and 2.6.1 and are exported by both, so the old floor
  was not *broken*; it was unverified, which is the state this repository has
  a whole test file to refuse.

  Both get a ceiling at the next major, for the reason `mypy>=1.11,<3` has
  one: a floor with no ceiling hands somebody else's release day a vote on
  whether this installs. `speaker-helper` is capped `<1` rather than `<0.15`
  because a 0.x minor may break as freely as a major and the suite's
  convention is the next major.

### Fixed

- **`MEASURED_AT_THEIR_FLOOR` had the new reading and kept the stale one.**
  Raising `audio-helper` added the 2.6.1 entry and left 1.6.0 behind, so the
  table recorded a `requires-python` for a version no extra names.
  `test_a_measured_floor_is_still_the_floor_the_manifest_names` caught it on
  the first run and printed the method to redo the reading. Its docstring used
  exactly this case as a hypothetical; it is now the record of what happened.

## v1.7.0 (2026-10-31): the container the caller asks for

### Added

- **`--audio-format` and `--bitrate` on every narration wrapper.** The
  narration used to be written as `narration.wav` and nothing else, so a
  caller who needed an MP3 re-encoded it afterwards with its own ffmpeg
  command line. Sixteen narrations on the deraison site did exactly that,
  which is how this surfaced: a shell script in another repository was
  carrying `-codec:a libmp3lame -b:a 64k -ar 24000 -ac 1`, knowledge that has
  no business living there.

  The encoding is not this package's craft either. `--audio-format mp3` now
  asks `speaker-helper` for the container, which asks `audio-helper` for the
  codec, and each layer holds the part it owns. `--bitrate` is forwarded only
  when given, so the default for speech stays in one place: speaker-helper.

  The default is unchanged, `wav`, and a WAV target never goes near an
  encoder.

### Notes

- A lossy `--audio-format` needs `speaker-helper 0.14.0` or later, where a
  result learned `write_audio`. The extra floors stay at 0.11.0 on purpose: a
  floor is a promise about what installs, and raising it would refuse the
  install to everybody who only ever asks for a WAV. The lossy path checks
  for the method at call time and names the version it wants, rather than
  writing a WAV under an MP3 name, which plays and so says nothing.

## v1.6.0 (2026-10-26): speaker-helper 0.11 — a lexicon, and a French voice

### Added

- **A pronunciation lexicon reaches the narration**, as `--lexicon` on each
  wrapper and `settings.lexicon` underneath. Technical prose is full of words
  no engine can work out — WebVTT, RTTM, OKLCH, GMTED2010, Qwen3-VL — and each
  engine guesses differently, so the same page read by two of them does not
  say the same words. State a word once, in IPA or as a respelling, and every
  synthesis honours it: kokoro splices the IPA verbatim at the phonemisation
  step it already runs, the other engines get the respelling tier.

- **`sprezzature-audio-narrate-kyutai`**, behind the new `narrate-kyutai`
  extra. Kyutai's `tts-1.6b-en_fr` is the one engine here chosen *for French*
  — a Paris lab's model that renders French natively, where kokoro, openvoice
  and chatterbox all reach French through an English-first pipeline. On a Mac
  `speaker-helper` serves it through Kyutai's own MLX build, which is what
  makes it usable at all: RTF 0.84 against 7.8 on torch-CPU.

  It is an extra and not the default, and the bar this package already states
  is why: Apache-2.0 in code *and* weights, which is what kokoro has and what
  ruled out F5-TTS and XTTS-v2. Kyutai's code is MIT and its weights are
  CC-BY-4.0 — permissive, and not the same promise. Ask for the better French
  voice by name; nobody gets a different licence by surprise.

### Changed

- **The `speaker-helper` floors move from `>=0.8.0` to `>=0.11.0`.** 0.8.0 was
  the release that first carried `Speaker.narrate`; 0.11.0 is the one that
  carries the lexicon this package now passes through. The gap matters more
  than a floor usually does: against 0.10 the `lexicon` key is *accepted and
  ignored*, so an under-pinned install does not fail — it mispronounces every
  acronym, silently.

- **The language default is no longer restated here.** `_speaker.py` sent
  `language = lang or "fr"`, which copied `speaker-helper`'s own default into
  a second place. The field is only a fallback — `narrate(language=None)`
  detects — and a fallback belongs to whoever owns the voice. It is sent only
  when a caller asks for one.

- **The floor test compares versions instead of matching a string.** It
  asserted `">=0.8.0" in packages`, so a correct bump turned it red; it now
  parses the floor and requires it to be at least the release whose API this
  adapter calls, and says in its failure what breaks below that.

## v1.5.0 (2026-10-21): the voice moved out, and the thread format stayed

### Changed

- **Narration synthesis now comes from `speaker-helper`.** This package
  carried its own copy of the voice: espeak-ng resolution, the Kokoro
  session, the OpenVoice checkpoints, the Chatterbox dials, and in each of
  the three wrappers its own copy of the loop that lays segments out and
  records where they fall. Three copies of one loop is how one oversight
  becomes three, and it already had: `pause_before_ms` was computed
  everywhere and applied nowhere.

  Everything that was paid for travels with it: the phoneme-free block that
  becomes a silence keeping its rank, `say` distinct from `text`, requested
  pauses, timestamps truncated and never rounded, and the invariant that
  refuses a timeline disagreeing with its own file. They are tested there
  against an engine that needs no model, so they are better covered than
  here, where exercising them took 340 MB.

  The extras keep their names and the commands keep theirs, so nothing a
  caller typed changes. `narrate` now resolves to
  `speaker-helper[kokoro,detect]>=0.8.0`, which is on PyPI.

  What stays is what genuinely belongs here: the thread format
  (`--segments`, `--out-dir`), the one-line JSON report `sprezzature-publish`
  reads back, and the measure that says how flat a voice is before a long
  document is handed to it. One thousand and seventy lines of wrappers
  become three hundred and five.

### Fixed

- **Two engine tiers told a reader to install from their old repository.**
  The prose outlived the move.
- **The lazy `__getattr__` was unannotated**, so mypy checked nothing
  reached through it.
- **The canonical `_click` copy named the missing module, not the extra to
  install.** A reader was told what Python could not find rather than what
  to type.
- **`tomllib` is in the standard library only from 3.11**, and the tests
  claimed 3.10.
- **`httpx>=0.27` declared** where the install actually looks: starlette
  1.9.0 needs it for its `TestClient`.

### Documentation

- The library section was missing from `LISEZMOI.md`, which the charter's
  parity rule does not allow.

## v1.4.0 (2026-10-18): the package you can import, and the door you can find

The engine was always here. Reaching it was the problem.

`import sprezzature_audio` handed back a version string, an author and an
email — the surface `SURFACES.md` calls the easiest of the five to fake,
because `pip install` works, `import` works, and the caller still has nothing
to call. The code lived in `sprezzature_audio_scripts`, a package named for
how it was built rather than for what it does. And on the command line there
were fifteen `sprezzature-audio-*` commands and no way to learn that without
reading the README.

### Added

- **A library surface.** `sprezzature_audio` now exports the engine. What is
  importable with no extras at all is everything that needs no model: the
  shared WebVTT reader and writer (`parse`, `write_vtt`, `write_srt`, `Cue`),
  the caption audit (`audit_cues`, `Finding`), speaker attribution over an
  existing transcript (`attribute_speakers` and the three renderers), the
  word- and diarization-error rates, what accelerator this host will use, and
  which language a document is written in. That is deliberately the same set
  the HTTP API serves, and for the same reason: it is fast and pure.
- **The model-backed half, served lazily** (PEP 562): transcription,
  diarization, identification, translation and narration resolve on first
  use, each naming *its own* extra when the dependency is missing. Being told
  to install the captions extra when you asked for `synthesise` is worse than
  no message at all.
- **Two front doors**, over one table: `make-audio` (argparse) and
  `sprezzature-audio` (click). Both list the fifteen tools with a line each
  saying when to reach for them, and dispatch to the same engine. The table
  is the dispatcher *and* the help text, so a tool cannot be listed and
  unreachable, or reachable and undocumented.
- **`sprezzature-audio-benchmark`** — the measuring tool had a `main()` and
  no line in `[project.scripts]`, so it ran from a clone and from nowhere
  else. Its own docstring argues against exactly that: "a measurement tool
  that is hard to install does not get used, and one nobody runs is worse
  than none, because it lets 'it feels faster' stand unchallenged."
- **A `docker-compose.yml`**, as every brick with a Dockerfile now owes. Three
  services: the API, a `diarize` profile that is the same build with NeMo
  added, and the model server behind a `translate` profile. The image also
  gained `ffmpeg` and `espeak-ng`, the two halves pip cannot supply.

### Fixed

- **Six commands told the reader to type something that does not exist.**
  `sprezzature-audio-narrate-kokoro --help` printed `usage: narrate_kokoro`;
  `benchmark_stt.py`, `pick_voice`, `install_narrate` and the two other
  narration engines did the same. All six are module names. The guard that
  was supposed to catch this matched `prog="sprezzature-*"`, so it caught a
  command named *wrongly* and was blind to one named after nothing at all —
  now widened, and verified to fail on a sabotage.
- **Five install hints named a file a wheel does not contain.** "kokoro-onnx
  not installed; pip install -r requirements-narrate-kokoro.txt" is sound
  advice in a clone and useless to the one person who most needs it: someone
  who ran `pip install sprezzature-audio`. Each now names the extra first and
  the requirements file second, and a test holds every runtime hint to it.
- **The default Docker command printed `--help` and exited** — a container
  that looks like it works and does nothing. It serves the API now.

### Changed

- The package description and the module docstring said nothing about
  narration, which has been half of this brick since 1.3.0.
- Three narration engines described themselves as wrappers "for
  narrate_post.py", a script that moved to `sprezzature-publish` when the
  bricks left the monorepo.

## v1.3.0 (2026-10-18): a voice that reads, rather than one that impersonates

The two engines that arrived in 1.2.0 are voice-*cloning* engines, and
cloning is not what "this article should have a voice" asks for. Both want a
reference recording, both pull a multi-gigabyte torch stack, and Chatterbox
cannot even load its checkpoint without `resemble-perth` — a watermarker
nothing declared. For reading a page aloud, that is a great deal of
machinery between the text and the sound, and none of it addresses the one
thing that mattered: the result did not sound good.

### Added

- **Kokoro** — `sprezzature-audio-narrate-kokoro`, now the default engine.
  82 M parameters through ONNX Runtime, **no torch at all**, Apache-2.0 in
  code *and* weights (the bar that ruled out F5-TTS and XTTS-v2, whose
  weights are non-commercial). 54 voices across nine languages, about 340 MB
  fetched by `sprezzature-audio-install-voice --engine kokoro`. On a laptop
  CPU it synthesises at roughly a fifth of real time.
- **The voice follows the language of the text.** Nobody passes a flag:
  `_lang` (langdetect) reads the segments and the voice that speaks that
  language is chosen. This is not a convenience — the detected language is
  what the phonemiser works from, so French read as English is not French in
  an American accent, it is an American spelling the words out. When the
  language has no Kokoro voice, the result says `language_fallback: true`
  rather than passing the substitute off as a choice.
- **A record of what was ignored.** Kokoro has no emotion dial, and the
  segments carry `emotion` and `intensity` because Chatterbox does. The
  engine applies `pace`, reports the rest under `ignored_hints`, and
  reports nothing when nothing was asked for. `--voice-sample` is refused
  outright, naming the two engines that honour it.

### Changed

- **`[narrate]` is now the light extra** — it resolves to `[narrate-kokoro]`,
  and the cloning engines moved to `[narrate-openvoice]` and
  `[narrate-chatterbox]`. Installing `chatterbox-tts` into a working
  environment once downgraded torch 2.8 to 2.6 and broke an unrelated package
  that depended on it; asking for an article to be read aloud should not be
  able to do that.
- **`[all]` now includes `[narrate]`.** It was excluded when narration meant
  torch. That exclusion was about weight, not about scope.
- `[narrate-chatterbox]` declares `resemble-perth`, which Chatterbox loads
  its checkpoint through and does not declare itself. Without it
  `from_pretrained` dies on `TypeError: 'NoneType' object is not callable`,
  which names nothing that would lead anyone to the cause.

### Choosing a voice by measurement

`sprezzature-audio-voice --sample --measure` now ranks the sampled voices by
**how far their pitch moves**, in semitones between the 5th and 95th
percentile. Semitones and not hertz, because pitch is heard as a ratio: a
hundred and twenty hertz of movement is enormous on a voice centred at a
hundred hertz and unremarkable on one centred at two hundred and twenty, and
in hertz the two look the same.

This came out of asking whether the intonation could be improved, and the
answer turned out to be a measurement rather than a setting. Two things it
found:

- **The default was one of the flattest voices.** `af_heart` moves 9.8
  semitones on a test paragraph; `am_puck` moves 18.0 and `af_kore` 14.2.
  `af_heart` is the voice the model card grades A — but A rewards
  naturalness, not expressiveness, and they are not the same axis.
- **Synthesising a whole paragraph at once does nothing for intonation.**
  The hypothesis was that prosody would carry across sentences instead of
  resetting at each one. It does not: the pitch range is unchanged to within
  a tenth of a semitone. Kokoro conditions prosody on a style vector per
  utterance, and more context does not widen it. Recorded here so the
  experiment is not run twice.

The measure ranks movement, not quality — a wide voice can be wide and
unpleasant. It exists to turn fifty-four candidates into a shortlist worth
listening to, which is the part a person has to do.

### Note on espeak-ng

Kokoro turns text into phonemes with espeak-ng, and the copy bundled in the
`espeakng-loader` wheel does not find its own data on macOS: it was built on
a CI runner and resolves to that machine's home directory. The failure is not
catchable — espeak reports it from C and calls `exit(1)`, so there is no
traceback, only a path belonging to somebody else's computer. The engine
therefore prefers a system install and falls back to the wheel, and
`sprezzature-audio-install-voice` says so at install time rather than letting
it surface mid-narration. `brew install espeak-ng`, or
`apt install espeak-ng`.

## v1.2.0 (2026-10-18): the other direction, and one WebVTT

This package transcribed sound into text. It now also turns text back into
sound, because those are the same modality in opposite directions and one
package should own both: captions make sound readable, narration makes text
audible, and each lands as a timed track beside an audio file.

### Added

- **The voices**, arriving from `sprezzature-publish`:
  `sprezzature-audio-narrate-openvoice` and `-chatterbox` (OpenVoice v2 clones
  a voice from a short sample; Chatterbox renders from a voice library and
  takes emotion hints), `sprezzature-audio-voice` to choose one by listening,
  and `sprezzature-audio-install-voice` for the checkpoints. Behind a
  `[narrate]` extra, deliberately **outside `[all]`**: `all` means "every way
  to turn a recording into text", and torch is gigabytes for the opposite
  journey.
- **`sprezzature-audio-audit`** — the audit half this brick never had. Eight
  static rules over a caption track: overlapping or reversed cues, empty
  cues, reading speed, minimum and maximum duration, line width, line count.
  Defaults follow the Netflix Timed Text Style Guide and the two-line
  convention BBC and Netflix share — each one a flag, because a children's
  programme and a dense technical talk do not share a reading speed.
- **`scripts/_vtt.py`** — one WebVTT, read and written in one place, and
  exported for the siblings through `sync_helpers.py`.

### Changed

- **Four WebVTT writers became one.** Three lived here
  (`captions_from_whisper`, `caption_diarize`, `translate_captions`) and a
  fourth in `sprezzature-publish`'s narration engine. The differences were
  kept rather than flattened: `voices=False` for a translated track (W3C
  reserves `<v Name>` for the same-language `captions` track), cue
  identifiers for narration, and line structure preserved on read because the
  audit counts lines and the merger does not.
- **Milliseconds are truncated, never rounded.** The narration path had
  worked this out — "a cue must never claim to start before the sample that
  starts it" — and the caption path had not. Consolidating meant choosing the
  behaviour with a reason, not the one written first.
- **A `conftest.py`, at last.** This package had none: every test file
  inserted its own path, and nothing neutralised the content-safety scan.
  With the voices here that was a real gap — measured elsewhere in the suite
  at 19.1 s instead of 1.1 s, and a 270 MB download on any machine where
  `transformers` is installed for another reason.

## v1.1.1 (2026-10-02): the half of the dependency guard nobody runs

### Fixed

- **`mcp.py` defined `main` twice, and the two took different arguments.** One
  definition sits in the `except ImportError` branch reached when the `[mcp]`
  extra is absent, the other in the `else` branch that serves the real
  endpoint. A single console script reaches both, so to a caller they are one
  function. They were not: the fallback took nothing while the real one took
  `argv`, so `main(["--host", "127.0.0.1"])` answered on a machine with the
  extra and raised `TypeError` on a machine without it. The broken half is the
  one a reader who skipped the extra meets first.
- **Both installers advertised commands nothing installs.** The same class of
  defect this package fixed for `caption_diarize.py` in 1.1.0, in two more
  places.
- **`harchaoui.org` is gone, and every reference pointed at it.** The host now
  answers 503; the links go to `deraison.ai` and `sprezzature.ai`, including
  the `project.urls` homepage PyPI prints on the package page.
- **The quick start showed a command a PyPI reader cannot run.** `python
  scripts/...` is a path that exists in a clone and not in a wheel.

### Added

- **A type gate**, `mypy.ini` plus one CI step. The monorepo carried one while
  the skills lived there; at the split ruff came with the package and mypy did
  not, so no standalone package checked its own annotations. Run by hand, it
  found the `main` defect above in six packages at once. The step runs once, on
  3.12: this is a gate, not a test matrix.
- **Two tests for the same ground.** `test_mcp_fallback_signature.py` reads the
  source as a syntax tree, so it needs neither mypy nor an install.
  `test_console_scripts_exist.py` could previously report green while testing
  nothing when its scan found no candidates, which a new case rules out.
- **A versioned `.githooks/pre-push`** running the same lint, type and test
  steps as the workflow, in the same order, so a red state cannot reach the
  remote.

## v1.1.0 (2026-09-14): five surfaces, and the headline an MCP host shows

### Fixed

- `translate_captions.py` and `name_from_transcript.py` imported `best_engine_ai_helper.llm.chat` at module level, even though `best-engine-ai-helper` is only declared in the `translate` extra, not a base dependency. `pip install sprezzature-audio` with no extras broke both scripts' `--help` with a `ModuleNotFoundError`, before argument parsing even ran. The import now happens inside the function that needs it, matching the deferred-import policy every other script in this project already follows for NeMo, pywhispercpp, and numpy.
- `diarize_from_nemo.py`, `_normalise_predictions`: `nemo_toolkit` 2.4.0's `SortformerEncLabelModel.diarize` can return a third output shape (a compact `"0.000 5.840 speaker_0"` string form, distinct from both the RTTM-line and nested-tuple shapes already handled) that fell through every branch and was silently dropped. Running the diarization step against a real two-speaker recording on `nemo_toolkit` 2.4.0 produced this shape and printed "0 turn(s), 0 speaker(s)" on real speech, with no error. Added a third branch that parses it; verified against the same real output, now correctly producing 4 turns / 2 speakers matching the known ground truth.
- `caption_diarize.py`: its own Click command was hardcoded as `"sprezzature-audio-caption-diarize"`, a name nothing installs; `pyproject.toml` registers this script as `sprezzature-audio-pipeline`. Every other script's hardcoded name already matched its console-script entry; this one didn't, so its `--help` usage line and every epilog example command were unrunnable (`command not found`). Fixed to match, and added a regression test (`test_click_command_name_matches_its_installed_console_script`) parametrized over all six console scripts so this class of drift cannot recur silently.
- README.md's and LISEZMOI.md's "Quick start" sections showed `python scripts/caption_diarize.py meeting.mp4`, implying the combined pipeline takes a media file directly. It does not: `--captions` and `--diarization` are both required options pointing at files the two upstream steps must already have produced. Running the example as written fails immediately with `Error: Missing option '--captions'`. Fixed to show the real three-command sequence, matching what EXAMPLES.md's own "Full pipeline" section already correctly showed.

- **The API could not reach its own scripts from the wheel.** It imported them
  by bare name, which works in a checkout — `scripts/` is on `sys.path` — and
  raises `ModuleNotFoundError` once installed, where the same modules live
  under `sprezzature_audio_scripts`. Both layouts work now.
- **`…-mcp --help` started the server instead of answering.** Argument parsing
  happens before anything binds, `--host` / `--port` are options, and the
  default host moved from `0.0.0.0` to `127.0.0.1`.
- **The `BSD Software License` classifier does not exist.** PyPI would have
  refused the upload outright.

### Changed

- `translate_captions.py` and `name_from_transcript.py` now call `best_engine_ai_helper.llm.chat()` instead of the earlier `sprezzature_local` client. The LLM endpoint and model are still configured via the `SPREZZATURE_LLM_*` environment variables; only the package that implements the call changed.
- The `scripts/` package installs under the `sprezzature_audio_scripts` distribution name, so it no longer collides with the `scripts` package of sibling `sprezzature-*` repositories on `pip install`. The console-script names (`sprezzature-audio-captions`, `sprezzature-audio-diarize`, and so on) are unchanged.

### Added

- **An HTTP API and an MCP server.** `pip install 'sprezzature-audio'`
  mounts the caption / diarize / identify / translate scripts as routes;
  `[mcp]` derives the MCP tools from them. With a benchmark command and a
  device report, so the machine you are on is a fact rather than a guess.
- **Every MCP tool carries a written summary.** FastAPI derives a missing
  `summary` from the function name, so the headline an MCP host displayed was
  "Wer", "Der" and "Convert" — most of what an agent reads when choosing
  between tools from several servers. Written by hand now, with a description
  that says when to call the tool and what it does *not* do, and two tests
  that fail the build if either regresses.
- **`TRIGGERS.md` routes on the four questions this package answers**, in
  order: what was said, who spoke when, who is who, what language. A phrase
  list cannot generalise; the four questions are closed. The surface rule it
  carries: **audio in → CLI, text in → MCP.**

- `tests/test_scripts.py`: grew from 7 to 76 tests across two prior passes plus this one, covering every previously-untested pure function in `caption_diarize.py`, `diarize_from_nemo.py`, `name_from_transcript.py`, `translate_captions.py`, `identify_from_titanet.py`, `_vocab.py`, `_argparse.py`, and `_click.py`, plus regression tests for the two functional bugs above (the NeMo third output shape, the `caption_diarize.py` prog-name mismatch).

## v1.0.0 (2026-07-29)

Initial standalone release, extracted from the `sprezzature` monorepo.

### Scripts included

- `captions_from_whisper.py`: WebVTT / SRT / plain transcript via local Whisper (vocal-helper backend).
- `diarize_from_nemo.py`: RTTM + JSON turns via NeMo Sortformer.
- `identify_from_titanet.py`: Speaker identity verification via NeMo TitaNet.
- `caption_diarize.py`: Combined captioning + diarization pipeline.
- `name_from_transcript.py`: Speaker name inference (regex pass + optional LLM pass).
- `translate_captions.py`: VTT/SRT translation via a local LLM.
- `install_captions.py`: Pre-download Whisper GGML weights.
- `install_diarize.py`: Pre-download NeMo Sortformer and TitaNet checkpoints.
- `_argparse.py`, `_click.py`, `_lang.py`, `_vocab.py`: Shared helpers.
