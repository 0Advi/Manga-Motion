"""Helpers for writing a ProvenanceRecord next to every artifact."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from mangamotion.core.contracts import ProvenanceRecord
from mangamotion.core.licenses import LicenseTag


def make_record(
    *,
    artifact_sha256: str,
    stage: str,
    stage_version: str,
    inputs: list[str],
    model: str,
    revision: str,
    license_tag: LicenseTag,
    params: Mapping[str, Any],
    seed: int,
    weights_sha256: str | None = None,
    prompt: str | None = None,
    now: datetime | None = None,
) -> ProvenanceRecord:
    return ProvenanceRecord(
        artifact_sha256=artifact_sha256,
        stage=stage,
        stage_version=stage_version,
        inputs=sorted(inputs),
        model=model,
        revision=revision,
        weights_sha256=weights_sha256,
        license_tag=license_tag,
        params=dict(params),
        seed=seed,
        prompt=prompt,
        created_at=now or datetime.now(UTC),
    )
