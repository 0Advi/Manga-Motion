# MangaMotion

[![CI](https://github.com/0Advi/Manga-Motion/actions/workflows/ci.yml/badge.svg)](https://github.com/0Advi/Manga-Motion/actions/workflows/ci.yml)

MangaMotion turns a manga chapter (a folder of pages or a CBZ) into a short anime-style episode:
colored, widescreen, voiced in English, scored and subtitled. It uses only free, open-weight models
and is built to run on free GPUs (Colab T4 and Kaggle 2×T4).

It reads a page the way a person does (panels, reading order, bubbles, who is speaking), then a
director model plans each shot and a **budget-aware shot router** picks the cheapest technique that
still looks good: 2.5D parallax for most shots, AI image-to-video for key moments, in-betweening where
two panels show one action.

> **Status: Phases 1 and 2 built, waiting for their first GPU run.** Every stage is wired to a real model
> behind the data contracts: panel and bubble detection, Japanese OCR, character detection and grouping,
> speaker linking, a cast review where you name the characters once (Gate 1), translation and shot
> planning with Qwen3.5-9B, text removal, depth parallax, a designed English voice per character with an
> AudioSeal watermark on every line, loudness and the voiced, subtitled MP4. CI runs the whole graph on
> CPU with stand-in models; the notebooks in `notebooks/` run it with the real ones on Colab or Kaggle.
> `models.lock` is pinned on the first notebook run (see below).

## Ground rules

- **Research profile by default.** The best-quality models include some that are research-only, so
  renders are non-commercial and carry a "Research use only" burn-in. `--profile clean` uses only
  permissively licensed models.
- **Ethical voices.** Every voice is designed from a text description or comes from a licensed preset.
  Cloning a real person's voice is only possible behind a signed consent record (enforced in the
  `VoiceAsset` contract). No real voice actors are cloned and no anime audio is scraped.
- **Demo material** is original manga or manga that is free to reuse.

## Supply chain

ML repos load weights that can run code. This one treats that as the main threat:

| Control | Where |
|---|---|
| Only safetensors, GGUF and ONNX weights; pickle formats refused | `mangamotion lock check`, CI |
| Every weight pinned to `repo@commit` with a sha256, verified before load | `models.lock`, `backends/base.py` |
| License tag per model; profile allowlists; gate at load time and at render time | `core/licenses.py` |
| License matrix generated from the lock and diffed in CI | `LICENSES.md` |
| Secrets, risky dependencies and unsafe model files scanned on every PR | [Chokepoint](https://github.com/0Advi/chokepoint) |
| Dependency audit and CycloneDX SBOM | `pip-audit`, syft in CI |
| Models pinned by a command, not by hand: commit, file hashes and the license the Hub reports | `mangamotion lock resolve` |
| Downloads by exact commit, hashed while streaming, refused on mismatch | `core/hub.py` |
| Pickle-only checkpoints (AudioSeal) converted by a restricted unpickler that never runs their code | `core/convert.py` |
| Loaders read only verified local files: `local_files_only`, `use_safetensors`, no remote code | `backends/` |
| Every voice line watermarked with its voice's registry payload, and read back before it ships | `voice/synth.py` |
| No weights or caches in git | `.gitignore` |

## Run it on a GPU

Open `notebooks/mangamotion_colab.ipynb` (one T4) or `notebooks/mangamotion_kaggle.ipynb` (T4 x2) and run
the cells. They install the `gpu` extra, pin the models, download and verify them, check each model on a
tiny input (`mangamotion doctor`), walk you through Gate 1, then turn the demo chapter into `episode.mp4`.

The repo's `models.lock` is empty until the first pin. `mangamotion lock resolve` reads
`models.candidates.toml`, asks Hugging Face for the commit each model is at now, records every file's
sha256, refuses pickle and code files and checks each license against the one expected. Commit the
resulting `models.lock` and `LICENSES.md`: from then on CI checks them and every download must match.

The demo chapter (`mangamotion demo`) is drawn in code, with a story and lines written for this repo, so
it is free to reuse. Its three characters (Aoi, Ren and Mio) are simple shapes, which the stand-in
models in CI tell apart but the real anime detector may not; Gate 1 then lets you add them by hand.

### Gate 1: name the cast once

```bash
mangamotion cast init demo/chapter      # detect, group and link; writes cast.toml and cast_sheet.html
mangamotion cast review demo/chapter    # optional review app (pip install -e ".[ui]"), 127.0.0.1 only
mangamotion cast check demo/chapter/cast.toml
mangamotion run demo/chapter --video episode.mp4
```

`cast.toml` starts as a draft: one character per appearance group, with a placeholder name and voice,
and a `[[line]]` for every bubble whose speaker the linker was unsure of. Rename the characters, merge
groups that are the same person, ignore groups that are not characters, describe each voice as a sound
("warm, low, tired"; a real person or actor is refused), fix the unsure lines and set `reviewed = true`.
Until then `run` stops at Gate 1 (`--cast-review auto` goes on with the draft). The file's hash is in the
cache key of everything after Gate 1, so renaming a character re-runs the script and voices and nothing
upstream. `mangamotion eval speakers CHAPTER --labels labels.toml` scores speaker accuracy before and
after Gate 1 against hand labels (`--template` writes the labels file to correct).

How a bubble finds its speaker: characters are boxed by an anime person detector, their heads by a head
detector, and their crops are grouped by CCIP appearance features (two boxes in one panel are never the
same character). Each bubble's tail is found from the pixels (the interior is flood-filled and the point
furthest outside its best-fit ellipse is the tip), and the bubble goes to the character whose head lies
along the tail; without a tail, to the nearest head. Every link has a confidence; low ones are checked by
the language model from the dialogue alone and listed for review. Without the character models (they are
optional), Gate 1 starts from an empty cast and you set speakers by hand; lines with no known speaker fall
back to two alternating designed voices.

| Stage | Model (role) | Runs on |
|---|---|---|
| Panels | own gutter detector (`ingest/panels.py`) | CPU |
| Bubbles and text | ogkalu comic-text-and-bubble-detector (`text_detector`) | T4 |
| Japanese OCR | manga-ocr charspot v2 (`ocr`) | T4 or CPU |
| Characters | deepghs anime person and head detection, ONNX (`character_detector`, `head_detector`, optional) | T4 or CPU |
| Character groups | CCIP features and metric, ONNX; average linkage at the model's threshold (`character_embedder`, optional) | T4 or CPU |
| Speakers | bubble tails from pixels + nearest head, Qwen3.5-9B breaks ties (`llm`) | CPU + T4 |
| Translation and shot plan | Qwen3.5-9B Q4 GGUF via llama.cpp, JSON-schema constrained (`llm`) | T4 |
| Text removal | bubble fill on CPU, LaMa ONNX for the rest (`inpaint`, optional) | CPU or T4 |
| Depth parallax | Depth-Anything-V2-Small (`depth`), SAM 2.1 for the near layer (`segment`, optional) | T4 |
| Voices | one designed voice per character: Qwen3-TTS VoiceDesign, then the Base model clones it (`voice_design`, `voice_clone`) | T4 |
| Watermark | AudioSeal 16-bit, payload = the voice's registry id (`watermark`) | T4 or CPU |
| Mix, subtitles, render | BS.1770 loudness to -14 LUFS, ASS from the TTS timings, FFmpeg | CPU |

## Try it on CPU

```bash
python -m pip install -e ".[dev]"                  # the animatic also needs ffmpeg on PATH
mangamotion run tests/fixtures/chapter --dry      # walks the fixture chapter through the stub stages
mangamotion run tests/fixtures/chapter --dry      # second run: every stage comes from the cache
mangamotion run tests/fixtures/chapter --dry --preview --video animatic.mp4   # render a CPU animatic
mangamotion demo demo/chapter                     # draw the original demo chapter
mangamotion lock check                            # validate models.lock
mangamotion voices check                          # validate voices/registry.toml
mangamotion licenses                              # regenerate LICENSES.md
mangamotion schema                                # export the contracts as JSON Schema
python -m pytest -q
```

Kill a run at any point and start it again: finished stages are served from the content-addressed
cache (`.mmcache/`), so a Colab session that dies at hour 11 picks up where it stopped on Kaggle.

## Layout

```
src/mangamotion/
  core/       contracts (Pydantic), cache, models.lock, license gate, provenance, config, schema export
  pipeline/   stub and model stage graphs, the model hub (one model on the GPU at a time), doctor, runner
  ingest/     import (folder or CBZ), layout, reading order, OCR
  cast/       characters, clustering, bubble tails, speaker linking, the cast file (Gate 1), contact sheet
  script/     translation and dialogue script
  art/        inpainting, character sheets, color, outpaint, upscale
  direct/     director, ShotPlan, shot router, critic
  motion/     parallax, image-to-video, in-betweening, interpolation
  voice/      voice registry, consent, TTS, watermark, lip sync
  audio/      music, SFX, ambience, mix
  edit/       subtitles, timeline, render, provenance credits
  backends/   engine protocols and the transformers, llama.cpp, ONNX and TTS adapters
  ui/         the Gate 1 review app (Gradio, optional)
  eval/       speaker accuracy against hand labels
  plugins/
config/default.toml   research profile, English dub, Colab + Kaggle
models.candidates.toml  which models to pin, with the license each is expected to carry
models.lock           pinned weights (written by `mangamotion lock resolve`, reviewed, committed)
notebooks/            Colab and Kaggle notebooks for the GPU stages
schemas/              JSON Schema for every contract
```

## Roadmap

| Phase | Goal |
|---|---|
| 0 | Skeleton, contracts, cache, lock, license gate, CI **(done)** |
| 1 | End-to-end motion comic: one command from chapter to MP4 with subtitles and designed voices **(built; first GPU run pending)** |
| 2 | Cast, speaker linking and the review UI **(built; first GPU run pending; consent slot and Magi plugin still to come)** |
| 3 | Color and widescreen |
| 4 | AI motion and the budget-aware shot router |
| 5 | Sound design and 2D lip sync |
| 6 | Evaluation table, demo Space and a one-click Kaggle notebook |

## License

Code: MIT. Models keep their own licenses; see `LICENSES.md`.
