"""Generate ``LICENSES.md`` from ``models.lock``. CI regenerates it and fails on any difference."""

from __future__ import annotations

from mangamotion.core.licenses import PROFILE_ALLOWS, PROFILE_NOTES, Profile
from mangamotion.core.lock import LockReport

HEADER = """# License matrix

Generated from `models.lock` by `mangamotion licenses`. Do not edit by hand: CI fails if this file
and the lock disagree.

## Profiles

| Profile | Allowed tags | Meaning |
|---|---|---|
"""


def render_matrix(report: LockReport) -> str:
    lines = [HEADER.rstrip("\n")]
    for profile in Profile:
        tags = ", ".join(sorted(t.value for t in PROFILE_ALLOWS[profile]))
        lines.append(f"| `{profile.value}` | {tags} | {PROFILE_NOTES[profile]} |")
    lines += ["", "## Models", ""]
    if not report.models:
        lines.append("No models are pinned yet. Phase 1 adds the first ones.")
    else:
        lines += [
            "| Model | Repo @ revision | License | Tag | Profiles | Stages |",
            "|---|---|---|---|---|---|",
        ]
        for m in sorted(report.models, key=lambda m: m.id):
            profiles = ", ".join(p.value for p in m.profiles)
            stages = ", ".join(m.stages) or "-"
            lines.append(
                f"| `{m.id}` | `{m.repo}` @ `{m.revision[:12]}` | {m.license} | {m.license_tag.value} | {profiles} | {stages} |"
            )
    return "\n".join(lines) + "\n"
