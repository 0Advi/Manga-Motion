"""Pin models from Hugging Face into ``models.lock``, and download exactly what the lock pins.

Two steps, on purpose:

``resolve`` reads ``models.candidates.toml`` (which repo, which files, which license we
expect), asks the Hub for the commit each repo is at now, records every matching file's
sha256 and checks the license the Hub reports against the one we expect. It refuses
pickle weights and code files. The result is written as ``models.lock`` for a person to
review and commit. After that, nothing moves unless someone pins again.

``fetch`` downloads each locked file from ``/resolve/<commit>/<path>`` (never a branch),
hashes it while it streams and refuses it on any mismatch. A file the lock marks as
converted is downloaded as its upstream pickle, verified, converted in a child process by
``core.convert`` (which never runs checkpoint code), and verified again.

The network goes through :class:`HubClient`, so tests swap in a fake.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from mangamotion.core.cache import sha256_file
from mangamotion.core.licenses import LicenseTag, Profile, allows
from mangamotion.core.lock import (
    AUX_SUFFIXES,
    CONVERTERS,
    PICKLE_SUFFIXES,
    WEIGHT_SUFFIXES,
    LockedFile,
    LockedModel,
    parse_lock_text,
)

HUB = "https://huggingface.co"
CHUNK = 1 << 20


class HubError(Exception):
    """The Hub answered something the lock does not accept, or a download did not match its pin."""


class HubClient(Protocol):
    def get_json(self, url: str) -> Any: ...

    def download(self, url: str, dest: Path) -> str:
        """Stream ``url`` to ``dest`` and return the sha256 of what was written."""
        ...


class UrllibHubClient:
    """The real client. Sends ``HF_TOKEN`` only if it is set in the environment (for gated repos)."""

    def __init__(self, token: str | None = None, timeout: float = 60.0) -> None:
        self.token = token if token is not None else os.environ.get("HF_TOKEN")
        self.timeout = timeout

    def _request(self, url: str) -> urllib.request.Request:
        if not url.startswith(HUB + "/"):
            raise HubError(f"refusing to fetch {url}: only {HUB} is allowed")
        headers = {"User-Agent": "mangamotion"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return urllib.request.Request(url, headers=headers)  # noqa: S310 - the scheme and host are checked above

    def get_json(self, url: str) -> Any:
        with urllib.request.urlopen(self._request(url), timeout=self.timeout) as resp:  # noqa: S310
            return json.loads(resp.read().decode("utf-8"))

    def download(self, url: str, dest: Path) -> str:
        digest = hashlib.sha256()
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(self._request(url), timeout=self.timeout) as resp, dest.open("wb") as out:  # noqa: S310
            for chunk in iter(lambda: resp.read(CHUNK), b""):
                digest.update(chunk)
                out.write(chunk)
        return digest.hexdigest()


def _quote(path: str) -> str:
    return urllib.parse.quote(path, safe="/")


def file_url(repo: str, revision: str, path: str) -> str:
    return f"{HUB}/{repo}/resolve/{revision}/{_quote(path)}"


# ---- candidates ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConvertSpec:
    from_path: str
    path: str
    convert: str


@dataclass(frozen=True)
class Candidate:
    id: str
    repo: str
    license: str
    hub_license: str  # the identifier the Hub reports, e.g. "apache-2.0"
    license_tag: LicenseTag
    profiles: tuple[Profile, ...]
    stages: tuple[str, ...]
    include: tuple[str, ...]
    exclude: tuple[str, ...] = ()
    convert: tuple[ConvertSpec, ...] = ()
    ref: str = "main"
    source: str | None = None
    optional: bool = False


def load_candidates(path: Path) -> list[Candidate]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    out = []
    for raw in data.get("candidate", []):
        out.append(
            Candidate(
                id=raw["id"],
                repo=raw["repo"],
                license=raw["license"],
                hub_license=str(raw.get("hub_license", "")).lower(),
                license_tag=LicenseTag(raw["license_tag"]),
                profiles=tuple(Profile(p) for p in raw["profiles"]),
                stages=tuple(raw.get("stages", [])),
                include=tuple(raw.get("include", [])),
                exclude=tuple(raw.get("exclude", [])),
                convert=tuple(ConvertSpec(c["from_path"], c["path"], c["convert"]) for c in raw.get("convert", [])),
                ref=str(raw.get("ref", "main")),
                source=raw.get("source"),
                optional=bool(raw.get("optional", False)),
            )
        )
    return out


# ---- resolve ------------------------------------------------------------------------------


@dataclass
class ResolveReport:
    models: list[LockedModel] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def _hub_license(info: Any) -> str:
    card = info.get("cardData") or {}
    lic = card.get("license")
    if isinstance(lic, list):
        lic = lic[0] if lic else None
    if isinstance(lic, str) and lic:
        return lic.lower()
    for tag in info.get("tags", []):
        if isinstance(tag, str) and tag.startswith("license:"):
            return tag.split(":", 1)[1].lower()
    return ""


def _matches(path: str, patterns: Iterable[str]) -> bool:
    return any(fnmatch.fnmatchcase(path, p) for p in patterns)


def resolve_candidate(
    client: HubClient,
    cand: Candidate,
    scratch: Path,
    *,
    converter: Callable[[str, Path, Path], None] | None = None,
) -> LockedModel:
    """Pin one candidate at the commit its ``ref`` points to now."""
    info = client.get_json(f"{HUB}/api/models/{cand.repo}/revision/{_quote(cand.ref)}")
    revision = str(info.get("sha", ""))
    if len(revision) != 40:
        raise HubError(f"{cand.id}: the Hub did not return a commit for {cand.repo}@{cand.ref}")
    reported = _hub_license(info)
    if cand.hub_license and reported != cand.hub_license:
        raise HubError(
            f"{cand.id}: the Hub reports license {reported or 'none'!r} for {cand.repo}, the candidate expects "
            f"{cand.hub_license!r}; read the model card and update models.candidates.toml before pinning"
        )
    tree = client.get_json(f"{HUB}/api/models/{cand.repo}/tree/{revision}?recursive=true")
    entries = {e["path"]: e for e in tree if isinstance(e, dict) and e.get("type") == "file"}

    wanted = sorted(p for p in entries if _matches(p, cand.include) and not _matches(p, cand.exclude))
    converted_sources = {c.from_path for c in cand.convert}
    files: list[LockedFile] = []
    for path in wanted:
        if path in converted_sources:
            continue
        suffix = PurePosixPath(path).suffix.lower()
        if suffix in PICKLE_SUFFIXES:
            raise HubError(f"{cand.id}: {path} is a pickle-format file; tighten include or add a [[candidate.convert]] entry")
        if suffix not in WEIGHT_SUFFIXES | AUX_SUFFIXES:
            raise HubError(f"{cand.id}: {path} has a file type the lock refuses ({suffix or 'none'}); exclude it")
        files.append(LockedFile(path, _entry_sha(client, cand.repo, revision, entries[path], scratch)))

    for spec in cand.convert:
        if spec.convert not in CONVERTERS:
            raise HubError(f"{cand.id}: unknown converter {spec.convert!r}")
        if spec.from_path not in entries:
            raise HubError(f"{cand.id}: {spec.from_path} is not in {cand.repo}@{revision[:12]}")
        src = scratch / cand.id / spec.from_path
        from_sha = client.download(file_url(cand.repo, revision, spec.from_path), src)
        lfs = (entries[spec.from_path].get("lfs") or {}).get("oid")
        if lfs and lfs != from_sha:
            raise HubError(f"{cand.id}: {spec.from_path} downloaded with sha256 {from_sha[:12]}, the Hub says {lfs[:12]}")
        dst = scratch / cand.id / spec.path
        (converter or run_converter)(spec.convert, src, dst)
        out_sha = sha256_file(dst)
        files.append(LockedFile(spec.path, out_sha, from_path=spec.from_path, from_sha256=from_sha, convert=spec.convert))

    if not any(PurePosixPath(f.path).suffix.lower() in WEIGHT_SUFFIXES for f in files):
        raise HubError(
            f"{cand.id}: no safetensors, GGUF or ONNX file in {cand.repo}@{revision[:12]} matches {list(cand.include)}"
        )
    for profile in cand.profiles:
        if not allows(profile, cand.license_tag):
            raise HubError(f"{cand.id}: license tag {cand.license_tag.value} is not allowed under {profile.value}")
    return LockedModel(
        id=cand.id,
        repo=cand.repo,
        revision=revision,
        license=cand.license,
        license_tag=cand.license_tag,
        profiles=cand.profiles,
        stages=cand.stages,
        files=tuple(sorted(files, key=lambda f: f.path)),
        source=cand.source or f"{HUB}/{cand.repo}",
    )


def _entry_sha(client: HubClient, repo: str, revision: str, entry: dict[str, Any], scratch: Path) -> str:
    lfs = entry.get("lfs") or {}
    oid = lfs.get("oid") or lfs.get("sha256")
    if isinstance(oid, str) and len(oid) == 64:
        return oid
    # Small files are stored in git, not LFS, so the Hub only knows their git hash: download and hash them.
    dest = scratch / "small" / hashlib.sha256(f"{repo}/{entry['path']}".encode()).hexdigest()
    sha = client.download(file_url(repo, revision, entry["path"]), dest)
    dest.unlink(missing_ok=True)
    return sha


def resolve_all(
    client: HubClient,
    candidates: list[Candidate],
    *,
    only: set[str] | None = None,
    converter: Callable[[str, Path, Path], None] | None = None,
    scratch: Path | None = None,
) -> ResolveReport:
    report = ResolveReport()
    with tempfile.TemporaryDirectory(prefix="mm-resolve-") as tmp:
        base = scratch or Path(tmp)
        for cand in candidates:
            if only and cand.id not in only:
                continue
            try:
                report.models.append(resolve_candidate(client, cand, base, converter=converter))
            except (HubError, KeyError, OSError, ValueError) as exc:
                if cand.optional:
                    report.skipped.append(f"{cand.id}: {exc}")
                else:
                    report.problems.append(f"{cand.id}: {exc}")
    return report


def _toml_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def render_lock(models: Iterable[LockedModel]) -> str:
    """The lock as TOML, stable so a re-pin shows only real changes in a diff."""
    lines = [
        "# Every weight file the pipeline may load, pinned to a commit and a sha256.",
        "# Written by `mangamotion lock resolve` from models.candidates.toml. Review the diff before committing:",
        "# a new revision or hash means new weights. `mangamotion lock check` runs in CI. See docs/models-lock.md.",
        "version = 1",
    ]
    for m in sorted(models, key=lambda m: m.id):
        lines += [
            "",
            "[[model]]",
            f"id = {_toml_str(m.id)}",
            f"repo = {_toml_str(m.repo)}",
            f"revision = {_toml_str(m.revision)}",
            f"license = {_toml_str(m.license)}",
            f"license_tag = {_toml_str(m.license_tag.value)}",
            "profiles = [" + ", ".join(_toml_str(p.value) for p in m.profiles) + "]",
            "stages = [" + ", ".join(_toml_str(s) for s in m.stages) + "]",
        ]
        if m.source:
            lines.append(f"source = {_toml_str(m.source)}")
        for f in m.files:
            lines += ["", "[[model.files]]", f"path = {_toml_str(f.path)}", f"sha256 = {_toml_str(f.sha256)}"]
            if f.from_path:
                lines += [
                    f"from_path = {_toml_str(f.from_path)}",
                    f"from_sha256 = {_toml_str(f.from_sha256 or '')}",
                    f"convert = {_toml_str(f.convert or '')}",
                ]
    return "\n".join(lines) + "\n"


def merge_lock(existing: list[LockedModel], fresh: list[LockedModel]) -> list[LockedModel]:
    by_id = {m.id: m for m in existing}
    by_id.update({m.id: m for m in fresh})
    return list(by_id.values())


# ---- fetch --------------------------------------------------------------------------------


def model_dir(models_root: Path, model: LockedModel) -> Path:
    return models_root / model.id / model.revision


def run_converter(convert: str, src: Path, dst: Path) -> None:
    if convert not in CONVERTERS:
        raise HubError(f"unknown converter {convert!r}")
    # -I: isolated mode, so nothing in the current directory or the environment changes what runs.
    cmd = [sys.executable, "-I", "-m", "mangamotion.core.convert", str(src), str(dst)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise HubError(f"converting {src.name} failed: {proc.stderr.strip()[-400:]}")


def fetch_model(
    client: HubClient,
    model: LockedModel,
    models_root: Path,
    *,
    converter: Callable[[str, Path, Path], None] = run_converter,
    log: Callable[[str], None] = lambda _msg: None,
) -> Path:
    """Make sure every locked file of ``model`` is on disk and matches its pin. Returns the model directory."""
    root = model_dir(models_root, model)
    for f in model.files:
        dest = root / f.path
        if dest.is_file() and sha256_file(dest) == f.sha256:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".fetch-", dir=root))
        try:
            got = tmp / PurePosixPath(f.download_path).name
            log(f"{model.id}: downloading {f.download_path}")
            sha = client.download(file_url(model.repo, model.revision, f.download_path), got)
            expected = f.from_sha256 if f.from_path else f.sha256
            if sha != expected:
                raise HubError(f"{model.id}: {f.download_path} has sha256 {sha[:12]}, the lock pins {str(expected)[:12]}")
            if f.from_path:
                out = tmp / "converted.safetensors"
                converter(f.convert or "", got, out)
                conv_sha = sha256_file(out)
                if conv_sha != f.sha256:
                    raise HubError(
                        f"{model.id}: converting {f.from_path} gave sha256 {conv_sha[:12]}, the lock pins {f.sha256[:12]}"
                    )
                got = out
            os.replace(got, dest)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return root


def lock_from_text(text: str) -> list[LockedModel]:
    report = parse_lock_text(text)
    if not report.ok:
        raise HubError("models.lock has problems: " + "; ".join(report.problems))
    return report.models
