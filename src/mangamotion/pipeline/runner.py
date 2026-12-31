"""Run the stage graph through the content-addressed cache.

A stage whose key is already in the cache is skipped and its stored output reused, so a
run killed at any point resumes from the last finished stage. Stages run one at a time,
in order, which matches how the GPU stages will run later: one model loaded at a time.
"""

from __future__ import annotations

import os
import signal
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mangamotion.core.cache import Cache, cache_key, sha256_bytes
from mangamotion.core.config import Settings
from mangamotion.core.licenses import LicenseTag, check_model
from mangamotion.core.provenance import make_record
from mangamotion.ingest.importer import Chapter
from mangamotion.pipeline.stages import STAGES, Stage, StageContext, decode, encode, stage_order

OUTPUT = "out.json"
# Test hook: kill the process with SIGKILL right after this stage is stored in the cache.
KILL_AFTER_ENV = "MANGAMOTION_TEST_KILL_AFTER"


@dataclass(frozen=True)
class StageResult:
    stage: str
    key: str
    status: str  # "ran" or "cached"
    output_sha256: str


@dataclass
class RunReport:
    chapter: str
    profile: str
    results: list[StageResult] = field(default_factory=list)
    output: Path | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "chapter": self.chapter,
            "profile": self.profile,
            "output": str(self.output) if self.output else None,
            "stages": [r.__dict__ for r in self.results],
        }


def run_pipeline(
    chapter: Chapter,
    settings: Settings,
    *,
    stages: tuple[Stage, ...] = STAGES,
    on_stage: Callable[[StageResult], None] | None = None,
) -> tuple[RunReport, dict[str, Any]]:
    """Run every stage and return the report plus every stage's output, by stage name."""
    stages = stage_order(stages)
    cache = Cache(settings.cache_dir)
    cache.sweep_tmp()
    report = RunReport(chapter=chapter.name, profile=settings.profile.value)
    outputs: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    tags: list[tuple[str, LicenseTag]] = []
    kill_after = os.environ.get(KILL_AFTER_ENV)

    for stage in stages:
        check_model(stage.model, stage.license_tag, settings.profile)  # load-time gate
        input_hashes = [hashes[name] for name in stage.needs]
        if stage.uses_chapter:
            input_hashes += chapter.hashes
        params = stage.params(settings)
        key = cache_key(stage.name, stage.version, input_hashes, params, stage.model_ref, settings.seed)

        entry = cache.get(stage.name, key)
        status = "cached"
        if entry is None:
            ctx = StageContext(
                chapter=chapter,
                settings=settings,
                inputs={name: outputs[name] for name in stage.needs},
                upstream_tags=tuple(tags),
            )
            data = encode(stage.run(ctx))
            record = make_record(
                artifact_sha256=sha256_bytes(data),
                stage=stage.name,
                stage_version=stage.version,
                inputs=input_hashes,
                model=stage.model,
                revision=stage.revision,
                license_tag=stage.license_tag,
                params=params,
                seed=settings.seed,
            )
            entry = cache.put(stage.name, key, {OUTPUT: data}, {"provenance": record.model_dump(mode="json")})
            status = "ran"

        data = entry.file(OUTPUT).read_bytes()
        output_sha = sha256_bytes(data)
        if entry.meta.get("files", {}).get(OUTPUT) != output_sha:
            raise RuntimeError(f"cache entry for {stage.name} is corrupt; delete {entry.path} and run again")
        outputs[stage.name] = decode(data)
        hashes[stage.name] = output_sha
        tags.append((output_sha, LicenseTag(entry.meta["provenance"]["license_tag"])))

        result = StageResult(stage=stage.name, key=key, status=status, output_sha256=output_sha)
        report.results.append(result)
        if on_stage:
            on_stage(result)
        if kill_after == stage.name:
            os.kill(os.getpid(), signal.SIGKILL)

    return report, outputs
