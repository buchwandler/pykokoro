from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

import pykokoro._onnxvoice as onnxvoice_adapter
import pykokoro.discovery as discovery
from pykokoro.model_profiles import get_registry_model_profile
from pykokoro.model_registry import ModelRegistry


class RegistryClientStub:
    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry
        self.calls: list[dict[str, bool]] = []

    def load(self, *, offline: bool = False, refresh: bool = False) -> ModelRegistry:
        self.calls.append({"offline": offline, "refresh": refresh})
        return self.registry


def _distribution(distribution_id: str = "github") -> dict:
    return {
        "id": distribution_id,
        "provider": "github-release" if distribution_id == "github" else "huggingface",
        "transport": "https",
        "runtime_ready": True,
        "artifacts": [
            {
                "id": f"{distribution_id}-model",
                "role": "model",
                "format": "onnx",
                "url": "https://example.test/model.onnx",
                "local_name": "model.onnx",
                "size": 1,
                "sha256": "0" * 64,
                "quality": "fp32",
            },
            {
                "id": f"{distribution_id}-voices",
                "role": "voices",
                "format": "numpy-npz",
                "url": "https://example.test/voices.npz",
                "local_name": "voices.npz",
                "size": 1,
                "sha256": "0" * 64,
            },
        ],
    }


def _model(
    model_id: str,
    *,
    frontend: str,
    languages: list[str],
    voices: list[str],
    default_voice: str | None,
    runtime_available: bool = True,
    redistribution_allowed: bool = True,
    distributions: list[dict] | None = None,
    source: str = "github",
    voice_mode: str = "static",
    layout: str = "single-onnx-v1",
    voice_enrollers: list[dict] | None = None,
    runtime_extra: dict | None = None,
) -> dict:
    return {
        "runtime": {
            "frontend": frontend,
            "language_codes": languages,
            "voices": voices,
            "default_voice": default_voice,
            "layout": layout,
            "voice_mode": voice_mode,
            "sample_rate": 24000,
            "max_tokens": 510,
            "voice_enrollers": voice_enrollers or [],
            **(runtime_extra or {}),
        },
        "runtime_available": runtime_available,
        "redistribution_allowed": redistribution_allowed,
        "model_source": source,
        "distributions": distributions if distributions is not None else [_distribution()],
    }


_AKINVOX_ENGLISH_VOICES = (
    "AV_ariala",
    "AV_brody",
    "AV_david",
    "AV_elliott",
    "AV_ralph",
    "AV_cori",
    "AV_phil",
    "AV_helen",
)
_AKINVOX_GERMAN_VOICES = (
    "AV_thorsten",
    "AV_bernd",
    "AV_eva_k",
    "AV_karlsson",
    "AV_kerstin",
    "AV_mucky",
    "AV_hokuspokus",
    "AV_julia",
)


def _registry() -> ModelRegistry:
    return ModelRegistry(
        {
            "schema": 1,
            "runtime_contract": 1,
            "models": {
                "z-unsupported": _model(
                    "z-unsupported",
                    frontend="future-frontend-v2",
                    languages=["EN_us"],
                    voices=["future"],
                    default_voice="future",
                ),
                "en-akinvox-cloning-v1": _model(
                    "en-akinvox-cloning-v1",
                    frontend="pykokoro-native-v1",
                    languages=["en"],
                    voices=[],
                    default_voice=None,
                    voice_mode="reference",
                    layout="cloning-onnx-v1",
                ),
                "akinvox-multispeaker-v1": _model(
                    "akinvox-multispeaker-v1",
                    frontend="akinvox-multispeaker-v1",
                    languages=["en", "en-us", "en-gb", "de", "de-de", "de-at", "de-ch"],
                    voices=list(_AKINVOX_ENGLISH_VOICES + _AKINVOX_GERMAN_VOICES),
                    default_voice="AV_ariala",
                    layout="language-router-onnx-v1",
                    runtime_extra={
                        "language_models": {"en": "model_en", "de": "model_de"},
                        "voice_metadata": {
                            **{
                                voice: {
                                    "gender": "unknown",
                                    "language": "en",
                                    "locale": "en",
                                    "language_label": "English",
                                }
                                for voice in _AKINVOX_ENGLISH_VOICES
                            },
                            **{
                                voice: {
                                    "gender": "unknown",
                                    "language": "de",
                                    "locale": "de",
                                    "language_label": "German",
                                }
                                for voice in _AKINVOX_GERMAN_VOICES
                            },
                        },
                    },
                ),
                "de-crane": _model(
                    "de-crane",
                    frontend="german-ipa-v1",
                    languages=["de_DE"],
                    voices=["df_kerstin"],
                    default_voice="df_kerstin",
                ),
                "de-anna": _model(
                    "de-anna",
                    frontend="german-ipa-v1",
                    languages=["de"],
                    voices=["df_anna"],
                    default_voice="df_anna",
                    voice_enrollers=[
                        {
                            "id": "inno-v0.2",
                            "kind": "zero-shot-tuner",
                            "transcript_required": False,
                            "min_seconds": 3.0,
                            "max_seconds": 30.0,
                            "recommended_seconds": 10.0,
                            "output_format": "kokoro-voicepack-v1",
                        }
                    ],
                ),
                "de-thorsten": _model(
                    "de-thorsten",
                    frontend="kokorog2p-de-thorsten-v1",
                    languages=["DE", "de_AT"],
                    voices=["thorsten"],
                    default_voice="thorsten",
                ),
                "pt-eu-logus2k": _model(
                    "pt-eu-logus2k",
                    frontend="tts-eu-pt-v1",
                    languages=["pt"],
                    voices=["pt_eu"],
                    default_voice="pt_eu",
                ),
                "restricted": _model(
                    "restricted",
                    frontend="pykokoro-native-v1",
                    languages=["en"],
                    voices=["voice"],
                    default_voice="voice",
                    redistribution_allowed=False,
                ),
                "unavailable": _model(
                    "unavailable",
                    frontend="pykokoro-native-v1",
                    languages=["fr"],
                    voices=["voice"],
                    default_voice="voice",
                    runtime_available=False,
                    distributions=[],
                ),
            },
        },
        "fixture-cache",
    )


def _use_fixture(monkeypatch: pytest.MonkeyPatch) -> RegistryClientStub:
    client = RegistryClientStub(_registry())
    monkeypatch.setattr(discovery, "RegistryClient", lambda: client)
    return client


def test_discover_models_is_public() -> None:
    from pykokoro import (
        ModelCapabilities,
        ModelDiscoveryResult,
        VoiceEnrollmentReadiness,
        discover_models,
        inspect_voice_enrollment_readiness,
    )

    assert callable(discover_models)
    assert callable(inspect_voice_enrollment_readiness)
    assert ModelCapabilities.__module__ == "pykokoro.discovery"
    assert ModelDiscoveryResult.__module__ == "pykokoro.discovery"
    assert VoiceEnrollmentReadiness.__module__ == "pykokoro.discovery"


def test_discovery_returns_complete_sorted_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_fixture(monkeypatch)

    result = discovery.discover_models(offline=True)
    assert [model.model_id for model in result.models] == [
        "akinvox-multispeaker-v1",
        "de-anna",
        "de-crane",
        "de-thorsten",
        "en-akinvox-cloning-v1",
        "pt-eu-logus2k",
        "restricted",
        "unavailable",
        "z-unsupported",
    ]
    assert result.registry_source == "fixture-cache"
    assert result.cache_fallback is False
    assert result.offline is True
    cloning = next(model for model in result.models if model.model_id == "en-akinvox-cloning-v1")
    assert cloning.default_voice is None
    assert cloning.voices == ()
    assert cloning.voice_mode == "reference"
    assert cloning.supports_reference_enrollment is True
    assert cloning.speed_supported is False

    akinvox = next(model for model in result.models if model.model_id == "akinvox-multispeaker-v1")
    assert akinvox.languages == ("en", "en-us", "en-gb", "de", "de-de", "de-at", "de-ch")
    assert akinvox.default_voice == "AV_ariala"
    assert akinvox.voices == _AKINVOX_ENGLISH_VOICES + _AKINVOX_GERMAN_VOICES
    assert len(akinvox.voice_details) == 16
    assert akinvox.layout == "language-router-onnx-v1"
    assert akinvox.frontend == "akinvox-multispeaker-v1"
    assert akinvox.status == "ready"
    profile = get_registry_model_profile("akinvox-multispeaker-v1", registry=_registry())
    assert profile.voice_languages == {
        **dict.fromkeys(_AKINVOX_ENGLISH_VOICES, ("en",)),
        **dict.fromkeys(_AKINVOX_GERMAN_VOICES, ("de",)),
    }

    anna = next(model for model in result.models if model.model_id == "de-anna")
    assert anna.source == "github"
    assert anna.languages == ("de",)
    assert anna.default_voice == "df_anna"
    assert anna.voices == ("df_anna",)
    assert anna.qualities == ("fp32",)
    assert anna.g2p_backend == "kokorog2p"
    assert anna.frontend == "german-ipa-v1"
    assert anna.status == "ready"
    assert anna.experimental is False
    assert anna.runtime_available is True
    assert anna.distribution_id == "github"
    assert anna.provider == "github-release"
    assert anna.sample_rate == 24000
    assert anna.max_tokens == 510

    thorsten = next(model for model in result.models if model.model_id == "de-thorsten")
    assert thorsten.source == "github"
    assert thorsten.languages == ("de", "de-at")
    assert thorsten.default_voice == "thorsten"
    assert thorsten.voices == ("thorsten",)
    assert thorsten.qualities == ("fp32",)
    assert thorsten.g2p_backend == "kokorog2p"
    assert thorsten.frontend == "kokorog2p-de-thorsten-v1"
    assert thorsten.status == "ready"
    assert thorsten.experimental is False
    assert thorsten.runtime_available is True
    assert thorsten.redistribution_allowed is True
    assert thorsten.distribution_id == "github"
    assert thorsten.provider == "github-release"
    assert thorsten.sample_rate == 24000
    assert thorsten.max_tokens == 510
    portuguese = next(model for model in result.models if model.model_id == "pt-eu-logus2k")
    assert portuguese.languages == ("pt-pt",)
    assert portuguese.default_voice == "pt_eu"
    assert portuguese.voices == ("pt_eu",)
    assert portuguese.qualities == ("fp32",)
    assert portuguese.g2p_backend == "kokorog2p"
    assert portuguese.lexicons == ("lexhint",)
    assert portuguese.frontend == "tts-eu-pt-v1"
    assert portuguese.status == "ready"

    crane = next(model for model in result.models if model.model_id == "de-crane")
    assert crane.voices == ("default",)
    assert crane.default_voice == "default"
    assert crane.status == "ready"
    assert crane.experimental is False

    assert (
        next(model for model in result.models if model.model_id == "restricted").status
        == "restricted"
    )
    assert next(model for model in result.models if model.model_id == "unavailable").status == (
        "registry-unavailable"
    )
    assert next(model for model in result.models if model.model_id == "z-unsupported").status == (
        "unsupported-frontend"
    )

    with pytest.raises(FrozenInstanceError):
        thorsten.status = "changed"  # type: ignore[misc]


def test_discovery_exposes_voice_details_in_roster_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _registry()
    registry.data["models"]["de-anna"]["runtime"]["voice_metadata"] = {
        "df_anna": {
            "gender": "female",
            "language": "de",
            "locale": "de",
            "language_label": "German",
        }
    }
    client = RegistryClientStub(registry)
    monkeypatch.setattr(discovery, "RegistryClient", lambda: client)
    model = next(item for item in discovery.discover_models().models if item.model_id == "de-anna")
    assert tuple(detail.name for detail in model.voice_details) == model.voices
    assert model.voice_details[0].locale == "de"


def test_discovery_uses_selected_distribution(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = _registry()
    registry.data["models"]["de-thorsten"]["distributions"] = [
        _distribution("github"),
        _distribution("hf"),
    ]
    client = RegistryClientStub(registry)
    monkeypatch.setattr(discovery, "RegistryClient", lambda: client)

    model = next(
        item
        for item in discovery.discover_models(preference="huggingface").models
        if item.model_id == "de-thorsten"
    )
    assert model.source == "huggingface"
    assert model.provider == "huggingface"
    assert model.distribution_id == "hf"


def test_offline_refresh_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _use_fixture(monkeypatch)

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *args, **kwargs: pytest.fail("offline refresh attempted a network request"),
    )
    with pytest.raises(ValueError, match="offline and refresh cannot be combined"):
        discovery.discover_models(offline=True, refresh=True)
    assert client.calls == []


def test_refresh_provenance_is_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _use_fixture(monkeypatch)

    result = discovery.discover_models(refresh=True)

    assert client.calls == [{"offline": False, "refresh": True}]
    assert result.refreshed is True


def test_discovery_never_downloads_assets_or_imports_onnx(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_fixture(monkeypatch)
    monkeypatch.setattr(
        "pykokoro.model_registry.download_artifact",
        lambda *args, **kwargs: pytest.fail("discovery downloaded an artifact"),
    )

    result = discovery.discover_models(offline=True)

    assert result.models
    assert "onnxruntime" not in discovery.__dict__


@dataclass(frozen=True)
class _ArtifactFixture:
    role: str
    component: str | None
    path: Path


class _InstallationFixture:
    def __init__(self, artifacts: tuple[_ArtifactFixture, ...]) -> None:
        self.artifacts = artifacts
        self.metadata = {
            "runtime": {
                "layout": "single-onnx-v1",
                "voice_enrollers": [
                    {
                        "id": "inno-v0.2",
                        "kind": "kokoro-voicepack-tuner",
                        "input": "reference-audio",
                        "model_component": "inno_voicepack",
                        "metadata_component": "inno_tuner",
                        "transcript_required": False,
                        "min_seconds": 3.0,
                        "recommended_seconds": 5.0,
                        "max_seconds": 30.0,
                        "output": {
                            "format": "kokoro-voicepack-v1",
                            "shape": [510, 1, 256],
                            "dtype": "float32",
                        },
                    }
                ],
            }
        }

    def require_artifact(
        self, role: str, *, component: str | None = None, quality: str | None = None
    ) -> _ArtifactFixture:
        matches = [
            artifact
            for artifact in self.artifacts
            if artifact.role == role and artifact.component == component
        ]
        if len(matches) != 1:
            raise KeyError((role, component, quality))
        return matches[0]


def _inno_installation(tmp_path: Path, *, include_graph: bool = True) -> _InstallationFixture:
    artifact_specs: list[tuple[str, str | None]] = [("model", None)]
    if include_graph:
        artifact_specs.append(("model", "inno_voicepack"))
    artifact_specs.append(("metadata", "inno_tuner"))
    artifacts = []
    for role, component in artifact_specs:
        path = tmp_path / f"{role}-{component or 'base'}.bin"
        path.write_bytes(b"fixture")
        artifacts.append(_ArtifactFixture(role, component, path))
    return _InstallationFixture(tuple(artifacts))


def _patch_local_onnxvoice(
    monkeypatch: pytest.MonkeyPatch,
    installations: list[_InstallationFixture],
    calls: list[tuple[str, object]],
) -> None:
    class OnnxVoiceStub:
        def __init__(self, *, cache_dir: str | Path | None, offline: bool) -> None:
            calls.append(("init", (cache_dir, offline)))

        def find_installed(self, ref: str) -> list[_InstallationFixture]:
            calls.append(("find", ref))
            return installations

    monkeypatch.setattr(
        onnxvoice_adapter, "_onnxvoice", lambda: SimpleNamespace(OnnxVoice=OnnxVoiceStub)
    )


def test_local_enrollment_readiness_is_offline_and_session_free(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _use_fixture(monkeypatch)
    manager_calls: list[tuple[str, object]] = []
    _patch_local_onnxvoice(monkeypatch, [_inno_installation(tmp_path)], manager_calls)
    monkeypatch.setattr(
        "pykokoro.model_registry.download_artifact",
        lambda *args, **kwargs: pytest.fail("readiness downloaded an asset"),
    )

    cache_dir = tmp_path / "cache"
    result = discovery.inspect_voice_enrollment_readiness("de-anna", cache_dir=cache_dir)

    assert result.status == "available"
    assert result.missing_assets == ()
    assert "cached model registry inspected offline" in result.checks_performed
    assert "local OnnxVoice installations inspected without loading sessions" in (
        result.checks_performed
    )
    assert client.calls == [{"offline": True, "refresh": False}]
    assert manager_calls == [("init", (cache_dir, True)), ("find", "kokoro:de-anna")]


def test_local_enrollment_readiness_reports_missing_inno_artifact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_fixture(monkeypatch)
    manager_calls: list[tuple[str, object]] = []
    _patch_local_onnxvoice(
        monkeypatch, [_inno_installation(tmp_path, include_graph=False)], manager_calls
    )

    result = discovery.inspect_voice_enrollment_readiness("de-anna")

    assert result.status == "missing"
    assert result.missing_assets == ("model:inno_voicepack",)


def test_local_enrollment_readiness_does_not_infer_absent_capability_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _registry()
    del registry.data["models"]["de-anna"]["runtime"]["voice_enrollers"]
    client = RegistryClientStub(registry)
    monkeypatch.setattr(discovery, "RegistryClient", lambda: client)
    monkeypatch.setattr(
        onnxvoice_adapter,
        "_onnxvoice",
        lambda: pytest.fail("readiness queried assets without capability metadata"),
    )

    result = discovery.inspect_voice_enrollment_readiness("de-anna")

    assert result.status == "unknown"
    assert result.missing_assets == ()
    assert "does not declare voice enrollers" in (result.detail or "")
    assert client.calls == [{"offline": True, "refresh": False}]


def test_local_enrollment_readiness_reports_unknown_without_registry_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class MissingRegistryClient:
        def load(self, *, offline: bool = False, refresh: bool = False) -> ModelRegistry:
            assert offline is True
            assert refresh is False
            raise FileNotFoundError("no local registry cache")

    monkeypatch.setattr(discovery, "RegistryClient", MissingRegistryClient)
    monkeypatch.setattr(
        onnxvoice_adapter,
        "_onnxvoice",
        lambda: pytest.fail("readiness inspected assets without registry metadata"),
    )

    result = discovery.inspect_voice_enrollment_readiness("de-anna")

    assert result.status == "unknown"
    assert result.missing_assets == ()
    assert "no local registry cache" in (result.detail or "")
