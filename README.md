# MangaMotion

[![CI](https://github.com/0Advi/Manga-Motion/actions/workflows/ci.yml/badge.svg)](https://github.com/0Advi/Manga-Motion/actions/workflows/ci.yml)

MangaMotion turns a manga chapter (a folder of pages or a CBZ) into a short anime-style episode:
colored, widescreen, voiced in English, scored and subtitled. It uses only free, open-weight models
and is built to run on free GPUs (Colab T4 and Kaggle 2×T4).

It reads a page the way a person does (panels, reading order, bubbles, who is speaking), then a
director model plans each shot and a **budget-aware shot router** picks the cheapest technique that
still looks good: 2.5D parallax for most shots, AI image-to-video for key moments, in-betweening where
two panels show one action.

> **Status: Phase 0 done, Phase 1 under way.** The skeleton, data contracts, resumable cache, model lock,
> license gate, CLI and CI are in place, plus the parts of Phase 1 that need no GPU: reading order,
> the voice registry, subtitles, credits, camera moves and a CPU animatic renderer. Model stages are
> still stubs.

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
| No weights or caches in git | `.gitignore` |

## Try it

```bash
python -m pip install -e ".[dev]"                  # the animatic also needs ffmpeg on PATH
mangamotion run tests/fixtures/chapter --dry      # walks the fixture chapter through the stub stages
mangamotion run tests/fixtures/chapter --dry      # second run: every stage comes from the cache
mangamotion run tests/fixtures/chapter --dry --preview --video animatic.mp4   # render a CPU animatic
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
  pipeline/   stage graph (stubs in Phase 0) and the resumable runner
  ingest/     import (folder or CBZ), layout, reading order, OCR
  cast/       characters, clustering, speaker linking
  script/     translation and dialogue script
  art/        inpainting, character sheets, color, outpaint, upscale
  direct/     director, ShotPlan, shot router, critic
  motion/     parallax, image-to-video, in-betweening, interpolation
  voice/      voice registry, consent, TTS, watermark, lip sync
  audio/      music, SFX, ambience, mix
  edit/       subtitles, timeline, render, provenance credits
  backends/   backend interface with lock and license checks
  ui/ eval/ plugins/
config/default.toml   research profile, English dub, Colab + Kaggle
models.lock           pinned weights (empty until Phase 1)
schemas/              JSON Schema for every contract
```

## Roadmap

| Phase | Goal |
|---|---|
| 0 | Skeleton, contracts, cache, lock, license gate, CI **(done)** |
| 1 | End-to-end motion comic: one command from chapter to MP4 with subtitles and designed voices **(CPU parts done)** |
| 2 | Cast, speaker linking and the review UI |
| 3 | Color and widescreen |
| 4 | AI motion and the budget-aware shot router |
| 5 | Sound design and 2D lip sync |
| 6 | Evaluation table, demo Space and a one-click Kaggle notebook |

## License

Code: MIT. Models keep their own licenses; see `LICENSES.md`.
