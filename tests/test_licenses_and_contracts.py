from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from mangamotion.core.contracts import ALL_CONTRACTS, VoiceAsset, VoiceOrigin
from mangamotion.core.licenses import (
    LicenseError,
    LicenseTag,
    Profile,
    allows,
    burn_in_text,
    check_artifacts,
    check_model,
)
from mangamotion.core.provenance import make_record

SHA = "c" * 64


def test_profiles() -> None:
    assert not allows(Profile.CLEAN, LicenseTag.NON_COMMERCIAL)
    assert not allows(Profile.CLEAN, LicenseTag.COMMUNITY)
    assert allows(Profile.CLEAN_COMMUNITY, LicenseTag.COMMUNITY)
    assert all(allows(Profile.RESEARCH, t) for t in LicenseTag)
    assert allows(Profile.CLEAN, LicenseTag.GPL_PROCESS)


def test_load_gate() -> None:
    check_model("m", LicenseTag.NON_COMMERCIAL, Profile.RESEARCH)
    with pytest.raises(LicenseError):
        check_model("m", LicenseTag.NON_COMMERCIAL, Profile.CLEAN)


def test_render_gate_names_the_bad_artifact() -> None:
    check_artifacts([(SHA, LicenseTag.PERMISSIVE)], Profile.CLEAN)
    with pytest.raises(LicenseError, match=SHA[:12]):
        check_artifacts([(SHA, LicenseTag.PERMISSIVE), (SHA, LicenseTag.NON_COMMERCIAL)], Profile.CLEAN)


def test_research_renders_are_marked() -> None:
    assert burn_in_text(Profile.RESEARCH)
    assert burn_in_text(Profile.CLEAN) is None


def voice(**over: object) -> dict[str, object]:
    data: dict[str, object] = {
        "id": "v-hero",
        "origin": "designed",
        "description": "young, bright, slightly hoarse",
        "engine": "qwen3-tts@" + "0" * 40,
        "license": "Apache-2.0",
        "license_tag": "P",
        "watermark_payload": 7,
    }
    data.update(over)
    return data


def test_designed_voice_ok() -> None:
    assert VoiceAsset.model_validate(voice()).origin is VoiceOrigin.DESIGNED


def test_consented_voice_needs_record_and_reference() -> None:
    with pytest.raises(ValidationError, match="consent_record_id"):
        VoiceAsset.model_validate(voice(origin="consented"))
    with pytest.raises(ValidationError, match="reference"):
        VoiceAsset.model_validate(voice(origin="consented", consent_record_id="c1"))
    VoiceAsset.model_validate(voice(origin="consented", consent_record_id="c1", reference_wav_sha256=SHA))


def test_non_consented_voice_cannot_claim_consent() -> None:
    with pytest.raises(ValidationError):
        VoiceAsset.model_validate(voice(consent_record_id="c1"))


def test_watermark_payload_is_16_bit() -> None:
    with pytest.raises(ValidationError):
        VoiceAsset.model_validate(voice(watermark_payload=2**16))


def test_contracts_forbid_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        VoiceAsset.model_validate(voice(clone_from="someone"))


def test_every_contract_has_a_schema() -> None:
    for model in ALL_CONTRACTS:
        assert model.model_json_schema()["title"] == model.__name__


def test_provenance_record() -> None:
    rec = make_record(
        artifact_sha256=SHA,
        stage="ingest.ocr",
        stage_version="0",
        inputs=["b" * 64, "a" * 64],
        model="stub",
        revision="0" * 40,
        license_tag=LicenseTag.PERMISSIVE,
        params={"x": 1},
        seed=0,
        now=datetime(2026, 12, 31, tzinfo=UTC),
    )
    assert rec.inputs == ["a" * 64, "b" * 64]
