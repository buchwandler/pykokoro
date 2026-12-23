"""Metadata-only discovery of models supported by the PyKokoro runtime."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from .exceptions import BackendError, ConfigurationError
from .model_profiles import (
    canonical_voice_name,
    get_registry_model_profile,
    normalize_language_code,
    registry_support_status,
)
from .model_registry import (
    DownloadPreference,
    ModelRegistryError,
    RegistryClient,
    RuntimeDistribution,
    RuntimeModel,
    VoiceEnrollerSpec,
    distribution_source,
)

VoiceGender = Literal["female", "male", "neutral", "unknown"]


@dataclass(frozen=True, slots=True)
class VoiceCapabilities:
    """Canonical identity metadata for one registry voice."""

    name: str
    gender: VoiceGender
    language: str
    locale: str
    language_label: str


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    """Runtime capabilities advertised for one canonical registry model."""

    model_id: str
    source: str
    languages: tuple[str, ...]
    voices: tuple[str, ...]
    default_voice: str | None
    qualities: tuple[str, ...]
    g2p_backend: str | None
    lexicons: tuple[str, ...] | None
    frontend: str
    status: str
    experimental: bool
    runtime_available: bool
    redistribution_allowed: bool
    distribution_id: str | None = None
    provider: str | None = None
    sample_rate: int | None = None
    max_tokens: int | None = None
    voice_details: tuple[VoiceCapabilities, ...] = ()

    layout: str = ""
    voice_mode: str = "static"
    supports_reference_enrollment: bool = False
    speed_supported: bool = True

    voice_enrollers: tuple[VoiceEnrollerSpec, ...] = ()

    @property
    def supports_voice_enrollment(self) -> bool:
        return self.supports_reference_enrollment or bool(self.voice_enrollers)


@dataclass(frozen=True, slots=True)
class ModelDiscoveryResult:
    """Immutable model inventory and the registry provenance used to build it."""

    models: tuple[ModelCapabilities, ...]
    registry_source: str
    cache_fallback: bool
    offline: bool = False
    refreshed: bool = False


VoiceEnrollmentReadinessStatus = Literal["available", "missing", "unknown"]


@dataclass(frozen=True, slots=True)
class VoiceEnrollmentReadiness:
    """Network-free local readiness evidence for one voice enroller."""

    model_id: str
    enroller_id: str
    status: VoiceEnrollmentReadinessStatus
    checks_performed: tuple[str, ...]
    missing_assets: tuple[str, ...] = ()
    detail: str | None = None


def inspect_voice_enrollment_readiness(
    model_id: str,
    enroller_id: str = "inno-v0.2",
    *,
    cache_dir: str | Path | None = None,
) -> VoiceEnrollmentReadiness:
    """Inspect cached capability metadata and local assets without network or sessions.

    The registry lookup is forced offline. OnnxVoice is used only to list local
    installations, and Inno metadata validation does not open a model session.
    """

    if enroller_id != "inno-v0.2":
        return VoiceEnrollmentReadiness(
            model_id,
            enroller_id,
            "unknown",
            (),
            detail="Local readiness inspection is implemented only for inno-v0.2.",
        )
    checks = ["cached model registry inspected offline"]
    try:
        registry = RegistryClient().load(offline=True)
        model = registry.model(model_id)
    except (ModelRegistryError, OSError, json.JSONDecodeError) as exc:
        return VoiceEnrollmentReadiness(
            model_id,
            enroller_id,
            "unknown",
            tuple(checks),
            detail=f"Local registry metadata is unavailable: {exc}",
        )

    if "voice_enrollers" not in model.runtime:
        return VoiceEnrollmentReadiness(
            model_id,
            enroller_id,
            "unknown",
            tuple(checks),
            detail="Local registry metadata does not declare voice enrollers.",
        )
    try:
        enrollers = model.voice_enrollers
    except ModelRegistryError as exc:
        return VoiceEnrollmentReadiness(
            model_id,
            enroller_id,
            "unknown",
            tuple(checks),
            detail=f"Local voice-enroller metadata is invalid: {exc}",
        )
    if not any(enroller.id == enroller_id for enroller in enrollers):
        return VoiceEnrollmentReadiness(
            model_id,
            enroller_id,
            "missing",
            tuple(checks),
            detail="The cached model metadata does not advertise this enroller.",
        )
    checks.append("requested enroller is declared by cached model metadata")
    if not model.runtime_available:
        return VoiceEnrollmentReadiness(
            model_id,
            enroller_id,
            "missing",
            tuple(checks),
            missing_assets=(f"kokoro:{model_id}",),
            detail="The model registry does not advertise a runtime-ready model distribution.",
        )

    try:
        from ._onnxvoice import _onnxvoice

        manager = _onnxvoice().OnnxVoice(cache_dir=cache_dir, offline=True)
        installations = manager.find_installed(f"kokoro:{model_id}")
    except (BackendError, ConfigurationError, OSError) as exc:
        return VoiceEnrollmentReadiness(
            model_id,
            enroller_id,
            "unknown",
            tuple(checks),
            detail=f"Local OnnxVoice installations could not be inspected: {exc}",
        )
    checks.append("local OnnxVoice installations inspected without loading sessions")
    if not installations:
        return VoiceEnrollmentReadiness(
            model_id,
            enroller_id,
            "missing",
            tuple(checks),
            missing_assets=(f"kokoro:{model_id}",),
            detail="No local installation matches this Kokoro model.",
        )

    try:
        from onnxvoice.errors import CapabilityError
        from onnxvoice.systems.kokoro_inno import (
            INNO_GRAPH_COMPONENT,
            INNO_METADATA_COMPONENT,
            validate_inno_installation,
        )
    except ImportError as exc:
        return VoiceEnrollmentReadiness(
            model_id,
            enroller_id,
            "unknown",
            tuple(checks),
            detail=f"Installed OnnxVoice cannot validate Inno assets: {exc}",
        )

    checks.append("Inno installation metadata and required artifact files inspected")
    missing_assets: set[str] = set()
    unknown_installation = False
    for installation in installations:
        artifacts = tuple(getattr(installation, "artifacts", ()) or ())
        try:
            validate_inno_installation(installation)
        except CapabilityError:
            missing_before = len(missing_assets)
            artifact_keys = {
                (getattr(artifact, "role", None), getattr(artifact, "component", None))
                for artifact in artifacts
            }
            for role, component in (
                ("model", INNO_GRAPH_COMPONENT),
                ("metadata", INNO_METADATA_COMPONENT),
            ):
                if (role, component) not in artifact_keys:
                    missing_assets.add(f"{role}:{component}")
            if not any(
                getattr(artifact, "role", None) == "model"
                and getattr(artifact, "component", None) != INNO_GRAPH_COMPONENT
                for artifact in artifacts
            ):
                missing_assets.add("model:base")
            if len(missing_assets) == missing_before:
                unknown_installation = True
            continue

        required_artifacts = [
            artifact for artifact in artifacts if getattr(artifact, "role", None) == "model"
        ] + [
            artifact
            for artifact in artifacts
            if (getattr(artifact, "role", None), getattr(artifact, "component", None))
            == ("metadata", INNO_METADATA_COMPONENT)
        ]
        unavailable = []
        for artifact in required_artifacts:
            path = getattr(artifact, "path", None)
            if path is None or not Path(path).is_file():
                unavailable.append(artifact)
        if not unavailable:
            return VoiceEnrollmentReadiness(
                model_id,
                enroller_id,
                "available",
                tuple(checks),
                detail="Required local model and Inno assets are present.",
            )
        for artifact in unavailable:
            role = str(getattr(artifact, "role", "asset"))
            component = getattr(artifact, "component", None) or "base"
            missing_assets.add(f"{role}:{component}")

    if unknown_installation:
        return VoiceEnrollmentReadiness(
            model_id,
            enroller_id,
            "unknown",
            tuple(checks),
            missing_assets=tuple(sorted(missing_assets)),
            detail="Installed assets do not provide enough valid Inno metadata to verify readiness.",
        )
    return VoiceEnrollmentReadiness(
        model_id,
        enroller_id,
        "missing",
        tuple(checks),
        missing_assets=tuple(sorted(missing_assets)),
        detail="Required local model or Inno assets are missing.",
    )


def discover_models(
    *,
    offline: bool = False,
    refresh: bool = False,
    preference: DownloadPreference = "auto",
) -> ModelDiscoveryResult:
    """Return model capabilities without downloading model assets or creating sessions.

    Registry metadata follows the same cache and network policy as the runtime asset
    resolver. ``refresh`` only refreshes registry metadata. It never downloads model,
    voice, or auxiliary assets.
    """
    if offline and refresh:
        raise ValueError("offline and refresh cannot be combined")
    if preference not in {"auto", "github", "huggingface", "upstream"}:
        raise ModelRegistryError(f"Unknown download preference: {preference}")

    registry = RegistryClient().load(offline=offline, refresh=refresh)
    capabilities = tuple(
        _capabilities_for_model(model, preference=preference, registry=registry, offline=offline)
        for model in registry.models.values()
    )
    return ModelDiscoveryResult(
        models=tuple(sorted(capabilities, key=lambda item: (item.model_id, item.source))),
        registry_source=registry.source,
        cache_fallback=registry.cache_fallback,
        offline=offline,
        refreshed=refresh,
    )


def _voice_details(model: RuntimeModel) -> tuple[VoiceCapabilities, ...]:
    metadata = model.voice_metadata
    if not metadata or not all(voice in metadata for voice in model.voices):
        return ()
    return tuple(
        VoiceCapabilities(
            name=voice,
            gender=cast(VoiceGender, metadata[voice]["gender"]),
            language=metadata[voice]["language"],
            locale=metadata[voice]["locale"],
            language_label=metadata[voice]["language_label"],
        )
        for voice in model.voices
    )


def _capabilities_for_model(
    model: RuntimeModel,
    *,
    preference: DownloadPreference,
    registry: object,
    offline: bool,
) -> ModelCapabilities:
    status = registry_support_status(model)
    distribution: RuntimeDistribution | None = None
    profile = None

    if model.runtime_available:
        try:
            distribution = model.distribution(preference)
        except ModelRegistryError:
            distribution = None
        try:
            profile = get_registry_model_profile(
                model.model_id,
                preference=preference,
                offline=offline,
                registry=registry,
            )
        except ModelRegistryError:
            profile = None

    experimental = bool(profile and profile.frontend_experimental)
    if status == "ready" and experimental:
        status = "experimental"

    voices = tuple(canonical_voice_name(model.model_id, voice) for voice in model.voices)
    default_voice = (
        canonical_voice_name(model.model_id, model.default_voice)
        if model.default_voice is not None
        else None
    )
    source = _source_for_model(model, distribution)
    qualities = _qualities(distribution)

    voice_mode = model.voice_mode
    speed_supported = model.runtime.get("speed_supported")
    if not isinstance(speed_supported, bool):
        speed_supported = voice_mode != "reference"
    return ModelCapabilities(
        model_id=model.model_id,
        source=source,
        languages=tuple(normalize_language_code(language) for language in model.language_codes),
        voices=voices,
        default_voice=default_voice,
        voice_details=_voice_details(model),
        qualities=qualities,
        g2p_backend=profile.g2p_backend if profile is not None else None,
        lexicons=profile.named_lexicons if profile is not None else None,
        frontend=model.frontend,
        status=status,
        experimental=experimental,
        runtime_available=model.runtime_available,
        redistribution_allowed=model.redistribution_allowed,
        distribution_id=distribution.id if distribution is not None else None,
        provider=distribution.provider if distribution is not None else None,
        sample_rate=model.sample_rate,
        max_tokens=model.max_tokens,
        layout=model.layout,
        voice_mode=voice_mode,
        supports_reference_enrollment=voice_mode == "reference",
        speed_supported=speed_supported,
        voice_enrollers=model.voice_enrollers,
    )


def _qualities(distribution: RuntimeDistribution | None) -> tuple[str, ...]:
    if distribution is None:
        return ()
    return tuple(
        dict.fromkeys(quality for quality in distribution.qualities if quality is not None)
    )


def _source_for_model(model: RuntimeModel, distribution: RuntimeDistribution | None) -> str:
    if distribution is not None:
        return distribution_source(distribution)
    for candidate in model.distributions:
        try:
            return distribution_source(candidate)
        except ModelRegistryError:
            continue
    configured = model.data.get("model_source", model.data.get("source", ""))
    return str(configured) if configured is not None else ""


__all__ = [
    "ModelCapabilities",
    "ModelDiscoveryResult",
    "VoiceEnrollerSpec",
    "VoiceCapabilities",
    "discover_models",
]
