"""License tags, profiles and the gate that enforces them.

Every model in ``models.lock`` carries a license tag. A profile is an allowlist of tags.
The gate runs twice: when a backend loads a model, and when the renderer walks the
provenance of every artifact that went into an episode.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum


class LicenseTag(StrEnum):
    PERMISSIVE = "P"  # Apache, MIT, BSD
    OPENRAIL = "OR"  # OpenRAIL family: use restrictions travel with the weights
    COMMUNITY = "C"  # community or revenue-capped licenses
    NON_COMMERCIAL = "NC"  # research or non-commercial only
    GPL_PROCESS = "GPL-proc"  # copyleft, only ever run as a separate process
    AGPL_PROCESS = "AGPL-proc"


class Profile(StrEnum):
    CLEAN = "clean"
    CLEAN_COMMUNITY = "clean+community"
    RESEARCH = "research"


_CLEAN = frozenset({LicenseTag.PERMISSIVE, LicenseTag.OPENRAIL, LicenseTag.GPL_PROCESS, LicenseTag.AGPL_PROCESS})

PROFILE_ALLOWS: dict[Profile, frozenset[LicenseTag]] = {
    Profile.CLEAN: _CLEAN,
    Profile.CLEAN_COMMUNITY: _CLEAN | {LicenseTag.COMMUNITY},
    Profile.RESEARCH: frozenset(LicenseTag),
}

PROFILE_NOTES: dict[Profile, str] = {
    Profile.CLEAN: "Permissive and OpenRAIL models; copyleft tools only as separate processes. Safe to share.",
    Profile.CLEAN_COMMUNITY: "Clean, plus community or revenue-capped licenses, whose terms go in the credits.",
    Profile.RESEARCH: "Everything, including non-commercial models. Renders carry a research burn-in and flag.",
}

RESEARCH_BURN_IN = "Research use only - non-commercial"


class LicenseError(Exception):
    """A model or artifact is not allowed under the active profile."""


def allows(profile: Profile, tag: LicenseTag) -> bool:
    return tag in PROFILE_ALLOWS[profile]


def burn_in_text(profile: Profile) -> str | None:
    """Text the renderer must burn into every frame for this profile, if any."""
    return RESEARCH_BURN_IN if profile is Profile.RESEARCH else None


def check_model(model_id: str, tag: LicenseTag, profile: Profile) -> None:
    """Load-time gate: a backend calls this before it touches any weights."""
    if not allows(profile, tag):
        raise LicenseError(f"model {model_id!r} has license tag {tag.value}, which the {profile.value} profile does not allow")


def check_artifacts(tags: Iterable[tuple[str, LicenseTag]], profile: Profile) -> None:
    """Render-time gate: fail if any artifact in an episode came from a disallowed model.

    ``tags`` holds ``(artifact_sha256, license_tag)`` pairs taken from provenance records.
    """
    bad = sorted({sha[:12] for sha, tag in tags if not allows(profile, tag)})
    if bad:
        raise LicenseError(
            f"{len(bad)} artifact(s) came from models the {profile.value} profile does not allow: {', '.join(bad)}"
        )
