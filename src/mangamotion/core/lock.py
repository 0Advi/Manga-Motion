"""``models.lock``: every weight file the pipeline may download, pinned and tagged.

Format (TOML)::

    version = 1

    [[model]]
    id = "manga-ocr"                    # what stages ask for
    repo = "owner/name"                 # Hugging Face repo
    revision = "<40-hex commit>"        # never a branch or tag
    license = "Apache-2.0"              # the license as written by the publisher
    license_tag = "P"                   # P, OR, C, NC, GPL-proc, AGPL-proc
    profiles = ["clean", "research"]    # profiles allowed to load it
    stages = ["ingest.ocr"]
    source = "https://..."              # where the license was read (optional)

    [[model.files]]
    path = "model.safetensors"
    sha256 = "<64-hex>"

    # A publisher that only ships a pickle checkpoint (AudioSeal does) gets a converted file:
    [[model.files]]
    path = "generator_base.safetensors"      # what the backend loads
    sha256 = "<64-hex>"                      # hash of the converted file
    from_path = "generator_base.pth"         # what is downloaded, never loaded as pickle
    from_sha256 = "<64-hex>"                 # hash of the upstream file
    convert = "torch-state-dict"             # restricted unpickler, tensors only

The checker refuses pickle-format weights outright (they run code when loaded),
unpinned revisions, missing hashes, and any model listed under a profile that its
license tag does not allow, such as a non-commercial model under ``clean``.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from mangamotion.core.licenses import LicenseTag, Profile, allows

LOCK_VERSION = 1

# Formats that store tensors without executing code when loaded.
WEIGHT_SUFFIXES = frozenset({".safetensors", ".gguf", ".onnx"})
# Small non-weight files that ship next to weights (configs, tokenizers).
AUX_SUFFIXES = frozenset({".json", ".txt", ".model", ".tiktoken", ".yaml", ".yml", ".md", ".jinja"})
# Pickle-based (or code-carrying) formats: loading one can run arbitrary code.
PICKLE_SUFFIXES = frozenset({".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".joblib", ".npy", ".npz", ".h5"})

_REVISION = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


# How a pickle-only upstream checkpoint becomes a safetensors file. The converter never
# imports or calls anything from the checkpoint; see core/convert.py.
CONVERTERS = frozenset({"torch-state-dict"})


@dataclass(frozen=True)
class LockedFile:
    path: str
    sha256: str
    from_path: str | None = None
    from_sha256: str | None = None
    convert: str | None = None

    @property
    def download_path(self) -> str:
        return self.from_path or self.path


@dataclass(frozen=True)
class LockedModel:
    id: str
    repo: str
    revision: str
    license: str
    license_tag: LicenseTag
    profiles: tuple[Profile, ...]
    stages: tuple[str, ...]
    files: tuple[LockedFile, ...]
    source: str | None = None

    @property
    def ref(self) -> str:
        return f"{self.repo}@{self.revision}"


@dataclass
class LockReport:
    models: list[LockedModel] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def _suffix(path: str) -> str:
    return PurePosixPath(path).suffix.lower()


def _check_file(where: str, raw: Any, problems: list[str]) -> LockedFile | None:
    if not isinstance(raw, dict):
        problems.append(f"{where}: each [[model.files]] entry must be a table")
        return None
    path, sha = raw.get("path"), raw.get("sha256")
    if not isinstance(path, str) or not path:
        problems.append(f"{where}: file entry needs a path")
        return None
    for extra in sorted(set(raw) - {"path", "sha256", "from_path", "from_sha256", "convert"}):
        problems.append(f"{where}: {path}: unknown file field {extra!r}")
    if not _safe_path(path):
        problems.append(f"{where}: file path {path!r} must be relative and stay inside the repo")
    from_path, from_sha, convert = raw.get("from_path"), raw.get("from_sha256"), raw.get("convert")
    if from_path is not None or from_sha is not None or convert is not None:
        return _check_converted(where, path, sha, from_path, from_sha, convert, problems)
    suffix = _suffix(path)
    if suffix in PICKLE_SUFFIXES:
        problems.append(
            f"{where}: {path} is a pickle-format weight ({suffix}) that can run code when loaded; use safetensors, GGUF or ONNX"
        )
    elif suffix not in WEIGHT_SUFFIXES | AUX_SUFFIXES:
        problems.append(f"{where}: {path} has a file type ({suffix or 'none'}) the lock does not allow")
    if not isinstance(sha, str) or not _SHA256.match(sha):
        problems.append(f"{where}: {path} needs a lowercase sha256")
        sha = ""
    return LockedFile(path, sha)


def _safe_path(path: str) -> bool:
    pure = PurePosixPath(path)
    return not (pure.is_absolute() or ".." in pure.parts or "\\" in path)


def _check_converted(
    where: str, path: str, sha: Any, from_path: Any, from_sha: Any, convert: Any, problems: list[str]
) -> LockedFile:
    """A converted file: the upstream pickle is downloaded and hashed, only the safetensors output is loaded."""
    if convert not in CONVERTERS:
        problems.append(f"{where}: {path}: convert must be one of {', '.join(sorted(CONVERTERS))}")
    if _suffix(path) != ".safetensors":
        problems.append(f"{where}: {path}: a converted file must be .safetensors")
    if not isinstance(from_path, str) or not from_path or not _safe_path(from_path):
        problems.append(f"{where}: {path}: from_path must be a relative path inside the repo")
        from_path = None
    elif _suffix(from_path) not in {".pt", ".pth", ".ckpt", ".bin"}:
        problems.append(f"{where}: {path}: from_path must be a torch checkpoint (.pt .pth .ckpt .bin)")
    for label, value in (("sha256", sha), ("from_sha256", from_sha)):
        if not isinstance(value, str) or not _SHA256.match(value):
            problems.append(f"{where}: {path} needs a lowercase {label}")
    return LockedFile(
        path,
        sha if isinstance(sha, str) else "",
        from_path=from_path,
        from_sha256=from_sha if isinstance(from_sha, str) else "",
        convert=convert if isinstance(convert, str) else None,
    )


def _check_model(index: int, raw: Any, problems: list[str]) -> LockedModel | None:
    where = f"model #{index + 1}"
    if not isinstance(raw, dict):
        problems.append(f"{where}: must be a table")
        return None
    model_id = raw.get("id")
    if isinstance(model_id, str) and _ID.match(model_id):
        where = f"model {model_id!r}"
    else:
        problems.append(f"{where}: id must be lowercase letters, digits, '.', '_' or '-'")
        model_id = f"#{index + 1}"

    repo = raw.get("repo")
    if not isinstance(repo, str) or not _REPO.match(repo):
        problems.append(f"{where}: repo must look like owner/name")
    revision = raw.get("revision")
    if not isinstance(revision, str) or not _REVISION.match(revision):
        problems.append(f"{where}: revision must be a full 40-character commit hash, not a branch or tag")
    license_text = raw.get("license")
    if not isinstance(license_text, str) or not license_text.strip():
        problems.append(f"{where}: license is required")

    try:
        tag = LicenseTag(str(raw.get("license_tag")))
    except ValueError:
        problems.append(f"{where}: license_tag must be one of {', '.join(t.value for t in LicenseTag)}")
        return None

    profiles: list[Profile] = []
    raw_profiles = raw.get("profiles")
    if not isinstance(raw_profiles, list) or not raw_profiles:
        problems.append(f"{where}: profiles must list at least one profile")
        raw_profiles = []
    for value in raw_profiles:
        try:
            profile = Profile(value)
        except ValueError:
            problems.append(f"{where}: unknown profile {value!r}")
            continue
        if not allows(profile, tag):
            problems.append(f"{where}: license tag {tag.value} is not allowed under the {profile.value} profile")
        profiles.append(profile)

    stages = raw.get("stages", [])
    if not isinstance(stages, list) or not all(isinstance(s, str) for s in stages):
        problems.append(f"{where}: stages must be a list of stage names")
        stages = []

    raw_files = raw.get("files")
    files: list[LockedFile] = []
    if not isinstance(raw_files, list) or not raw_files:
        problems.append(f"{where}: needs at least one [[model.files]] entry")
    else:
        for item in raw_files:
            locked = _check_file(where, item, problems)
            if locked:
                files.append(locked)
        if files and not any(_suffix(f.path) in WEIGHT_SUFFIXES for f in files):
            problems.append(f"{where}: no safetensors, GGUF or ONNX weight file listed")
        seen: set[str] = set()
        for f in files:
            if f.path in seen:
                problems.append(f"{where}: {f.path} is listed twice")
            seen.add(f.path)

    source = raw.get("source")
    known = {"id", "repo", "revision", "license", "license_tag", "profiles", "stages", "files", "source"}
    for extra in sorted(set(raw) - known):
        problems.append(f"{where}: unknown field {extra!r}")

    return LockedModel(
        id=str(model_id),
        repo=str(repo),
        revision=str(revision),
        license=str(license_text),
        license_tag=tag,
        profiles=tuple(profiles),
        stages=tuple(stages),
        files=tuple(files),
        source=source if isinstance(source, str) else None,
    )


def parse_lock_text(text: str) -> LockReport:
    report = LockReport()
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        report.problems.append(f"not valid TOML: {exc}")
        return report
    if data.get("version") != LOCK_VERSION:
        report.problems.append(f"version must be {LOCK_VERSION}")
    for extra in sorted(set(data) - {"version", "model"}):
        report.problems.append(f"unknown top-level key {extra!r}")
    raw_models = data.get("model", [])
    if not isinstance(raw_models, list):
        report.problems.append("[[model]] must be an array of tables")
        return report
    ids: set[str] = set()
    for index, raw in enumerate(raw_models):
        model = _check_model(index, raw, report.problems)
        if model is None:
            continue
        if model.id in ids:
            report.problems.append(f"model {model.id!r}: id is used twice")
        ids.add(model.id)
        report.models.append(model)
    return report


def load_lock(path: Path) -> LockReport:
    if not path.is_file():
        return LockReport(problems=[f"{path} not found"])
    return parse_lock_text(path.read_text(encoding="utf-8"))


def find_model(report: LockReport, model_id: str) -> LockedModel:
    for model in report.models:
        if model.id == model_id:
            return model
    raise KeyError(f"model {model_id!r} is not in models.lock")
