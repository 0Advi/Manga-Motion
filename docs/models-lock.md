# `models.lock`

Every weight file the pipeline may load is listed here, pinned to a commit and a sha256.
Backends never download a model that is not in the lock, and never open a file whose hash
does not match it.

```toml
version = 1

[[model]]
id = "ocr-ja"                         # the name stages ask for
repo = "owner/name"                   # Hugging Face repo
revision = "0123456789abcdef0123456789abcdef01234567"   # a commit, never "main"
license = "Apache-2.0"                # as the publisher states it
license_tag = "P"                     # P, OR, C, NC, GPL-proc, AGPL-proc
profiles = ["clean", "research"]      # profiles allowed to load it
stages = ["ingest.ocr"]
source = "https://huggingface.co/owner/name"   # where the license was read

[[model.files]]
path = "model.safetensors"
sha256 = "<64 lowercase hex>"

[[model.files]]
path = "config.json"
sha256 = "<64 lowercase hex>"
```

A publisher that only ships a pickle checkpoint gets a converted entry. The pickle is downloaded and
checked against `from_sha256`, converted in a child process by a restricted unpickler that resolves only
the torch functions that rebuild tensors (everything else becomes an inert placeholder, so no checkpoint
code runs), and the safetensors result is checked against `sha256`. Only the converted file is ever loaded.

```toml
[[model.files]]
path = "generator_base.safetensors"
sha256 = "<64 lowercase hex>"          # the converted file
from_path = "generator_base.pth"
from_sha256 = "<64 lowercase hex>"     # the upstream file
convert = "torch-state-dict"
```

## Pinning: `mangamotion lock resolve`

Nobody writes hashes by hand. `models.candidates.toml` lists what to pin: the repo, the files to include
or exclude, the license the publisher states, the identifier the Hub should report for it, the tag and
the profiles. `mangamotion lock resolve` (on a machine that can reach huggingface.co, such as the
notebooks) then:

- asks the Hub for the commit each repo's `ref` points to now,
- takes each file's sha256 from the Hub's LFS record, or downloads and hashes small files kept in git,
- refuses a matching file that is a pickle or not a weight, config or tokenizer file,
- stops if the license the Hub reports is not the one expected, so a relicensed model is read before use,
- converts pickle-only checkpoints as above and records both hashes,
- writes `models.lock` only if the whole result passes `lock check`.

Review the diff and commit it. `--only <id>` re-pins one model and keeps the rest.
`mangamotion models fetch` then downloads exactly what is pinned, by commit, and verifies every hash.

`mangamotion lock check` fails when:

- a file is a pickle format (`.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl`, `.pickle`, `.joblib`, `.npy`, `.npz`, `.h5`),
  because loading one can run code; only safetensors, GGUF and ONNX weights are allowed,
- a file type is neither a weight format nor a small config or tokenizer file (no `.py`, so no remote code),
- the revision is a branch or tag instead of a 40-character commit,
- a hash is missing or malformed, or a path leaves the repo,
- a model is listed under a profile its license tag does not allow, such as an `NC` model under `clean`,
- a converted entry has no upstream hash, an unknown converter, or a target that is not safetensors,
- an id is used twice or a field is unknown.

## License tags and profiles

| Tag | Meaning | clean | clean+community | research |
|---|---|---|---|---|
| `P` | Apache, MIT, BSD | yes | yes | yes |
| `OR` | OpenRAIL family | yes | yes | yes |
| `C` | community or revenue-capped | | yes | yes |
| `NC` | non-commercial or research only | | | yes |
| `GPL-proc` / `AGPL-proc` | copyleft, run only as a separate process | yes | yes | yes |

This project defaults to `research` for the best quality. Every render made under it carries a
"Research use only - non-commercial" burn-in and a manifest flag, and the render-time gate stops an
artifact made under `research` from reaching a `clean` render through the cache.
