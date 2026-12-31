"""End-card credits and CREDITS.txt, generated from what actually went into the episode."""

from __future__ import annotations

from collections.abc import Iterable

from mangamotion.core.contracts import VoiceAsset, VoiceOrigin
from mangamotion.core.licenses import LicenseTag, Profile, burn_in_text
from mangamotion.core.lock import LockedModel

_ORIGIN_TEXT = {
    VoiceOrigin.DESIGNED: "designed from a text description",
    VoiceOrigin.PRESET: "licensed preset",
    VoiceOrigin.CONSENTED: "used with the speaker's recorded consent",
}


def render_credits(
    *,
    title: str,
    source_credit: str,
    profile: Profile,
    models: Iterable[LockedModel],
    voices: Iterable[VoiceAsset],
) -> str:
    lines = [title, "", f"Based on: {source_credit}", ""]
    voice_list = sorted(voices, key=lambda v: v.id)
    if voice_list:
        lines.append("AI-generated voices. Every line carries an inaudible watermark.")
        for v in voice_list:
            credit = f" - {v.credit_text}" if v.credit_text else ""
            lines.append(f"  {v.id}: {_ORIGIN_TEXT[v.origin]} ({v.engine.split('@')[0]}){credit}")
        lines.append("")
    model_list = sorted(models, key=lambda m: m.id)
    if model_list:
        lines.append("Models")
        for m in model_list:
            note = " [non-commercial]" if m.license_tag is LicenseTag.NON_COMMERCIAL else ""
            lines.append(f"  {m.id}: {m.repo} ({m.license}){note}")
        lines.append("")
    burn_in = burn_in_text(profile)
    if burn_in:
        lines.append(f"{burn_in}. Made with research-only models; not for sale or client work.")
    lines.append("Made with MangaMotion.")
    return "\n".join(lines) + "\n"
