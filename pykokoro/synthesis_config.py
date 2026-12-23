"""Configuration owned by the request-centric Kokoro synthesis engine."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from .asset_progress import AssetProgressCallback
from .config_types import ModelQuality, ModelSource, ModelVariant, ProviderType
from .exceptions import (
    ConfigurationError,
    InvalidLanguageError,
    InvalidModelError,
    InvalidVoiceError,
)
from .generation_config import GenerationConfig
from .language_routing import LanguageRoutingConfig
from .reference_voice import ReferenceVoice
from .short_sentence_handler import ShortSentenceConfig
from .voice_level import VoiceLevelConfig
from .voice_manager import VoiceBlend
from .voice_pack import KokoroVoicePack

LongTextSplitMode = Literal["none", "sentence"]


class AudioOutputPolicy(str, Enum):
    """Controls PyKokoro post-inference audio processing."""

    PROCESSED = "processed"
    PRESERVE_SILENCE = "preserve_silence"
    RAW = "raw"


def _forbids_silence_trim(policy: AudioOutputPolicy) -> bool:
    return policy in {AudioOutputPolicy.PRESERVE_SILENCE, AudioOutputPolicy.RAW}


def _allows_processed_features(policy: AudioOutputPolicy) -> bool:
    return policy is not AudioOutputPolicy.RAW


def _requires_raw_sample_identity(policy: AudioOutputPolicy) -> bool:
    return policy is AudioOutputPolicy.RAW


_SENTENCE_ENDING_CONTEXT_VOICES = frozenset(
    {"AV_ariala", "AV_brody", "AV_david", "AV_elliott", "AV_ralph"}
)


def _uses_sentence_ending_context(
    config: SynthesisConfig,
    *,
    language: str,
    voice: str | VoiceBlend | KokoroVoicePack | ReferenceVoice | None,
) -> bool:
    language_code = language.strip().lower().replace("_", "-").split("-", 1)[0]
    return (
        config.generation.enable_sentence_ending_context
        and config.audio_output_policy is not AudioOutputPolicy.RAW
        and config.model_source == "github"
        and config.model_variant == "akinvox-multispeaker-v1"
        and language_code == "en"
        and isinstance(voice, str)
        and voice in _SENTENCE_ENDING_CONTEXT_VOICES
    )


if TYPE_CHECKING:
    from .tokenizer import TokenizerConfig


@dataclass(frozen=True, slots=True)
class SynthesisConfig:
    """Model, frontend, and inference settings for Kokoro speech synthesis."""

    voice: str | VoiceBlend | KokoroVoicePack | ReferenceVoice | None = None
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    language_routing: LanguageRoutingConfig | None = None

    model_quality: ModelQuality | None = None
    model_source: ModelSource | None = None
    model_variant: ModelVariant | None = None
    model_path: Path | str | None = None
    voices_path: Path | str | None = None
    model_config_path: Path | str | None = None
    release_manifest_path: Path | str | None = None
    model_artifacts: Mapping[str, Path | str] | None = None
    model_identity: str | None = None
    provider: ProviderType | None = None
    provider_options: dict[str, Any] | None = None
    session_options: Any | None = None

    asset_progress: AssetProgressCallback | None = None
    tokenizer_config: TokenizerConfig | None = None
    short_sentence_config: ShortSentenceConfig | None = None
    waveform_validation: Literal["off", "warn", "strict"] = "off"
    audio_output_policy: AudioOutputPolicy = AudioOutputPolicy.PROCESSED
    inference_audio_diagnostics: bool = False
    long_text_split: LongTextSplitMode = "none"
    long_text_use_spacy: bool | None = False
    inference_cache_enabled: bool = True
    inference_cache_max_bytes: int = 128 * 1024 * 1024
    voice_level: VoiceLevelConfig = field(default_factory=VoiceLevelConfig)
    return_trace: bool = False
    cache_dir: Path | str | None = None
    refresh_model_assets: bool = False
    allow_experimental_frontend: bool = False

    def __post_init__(self) -> None:
        if self.voice is not None and not isinstance(
            self.voice, (str, VoiceBlend, KokoroVoicePack, ReferenceVoice)
        ):
            raise InvalidVoiceError(
                "voice must be a voice name, VoiceBlend, KokoroVoicePack, ReferenceVoice, or None"
            )
        if isinstance(self.voice, str) and not self.voice.strip():
            raise InvalidVoiceError("voice must be non-empty when supplied")
        if self.model_artifacts is not None:
            if not isinstance(self.model_artifacts, Mapping):
                raise ConfigurationError(
                    "model_artifacts must be a mapping of component names to paths"
                )
            if any(
                not isinstance(name, str) or not isinstance(path, (Path, str))
                for name, path in self.model_artifacts.items()
            ):
                raise ConfigurationError("model_artifacts keys and paths must be strings or paths")
        if self.language_routing is not None and not isinstance(
            self.language_routing, LanguageRoutingConfig
        ):
            raise TypeError("language_routing must be LanguageRoutingConfig or None")
        if self.waveform_validation not in ("off", "warn", "strict"):
            raise ValueError("waveform_validation must be 'off', 'warn', or 'strict'")
        if not isinstance(self.audio_output_policy, AudioOutputPolicy):
            raise ConfigurationError("audio_output_policy must be an AudioOutputPolicy")
        if self.long_text_split not in ("none", "sentence"):
            raise ConfigurationError("long_text_split must be 'none' or 'sentence'")
        if self.long_text_use_spacy is not None and not isinstance(self.long_text_use_spacy, bool):
            raise ConfigurationError("long_text_use_spacy must be True, False, or None")
        if isinstance(self.inference_cache_max_bytes, bool) or not isinstance(
            self.inference_cache_max_bytes, int
        ):
            raise TypeError("inference_cache_max_bytes must be an integer")
        if self.inference_cache_max_bytes < 0:
            raise ValueError("inference_cache_max_bytes must be non-negative")
        if not isinstance(self.generation, GenerationConfig):
            raise TypeError("generation must be GenerationConfig")
        if not isinstance(self.voice_level, VoiceLevelConfig):
            raise TypeError("voice_level must be VoiceLevelConfig")


def _manifest_model_name(
    assets: list[dict[str, Any]], *, quality: ModelQuality, manifest_path: Path
) -> str | None:
    models = [
        item for item in assets if item.get("role") == "model" and isinstance(item.get("name"), str)
    ]
    matching = [item for item in models if item.get("quality") == quality]
    if len(matching) == 1:
        return str(matching[0]["name"])
    if len(matching) > 1:
        raise ValueError(
            f"Release manifest {manifest_path} has multiple model assets for quality {quality!r}"
        )
    if len(models) == 1 and models[0].get("quality") in {None, quality}:
        return str(models[0]["name"])
    if models:
        available = sorted(
            {str(item["quality"]) for item in models if isinstance(item.get("quality"), str)}
        )
        suffix = f" Available: {', '.join(available)}" if available else ""
        raise ValueError(
            f"Release manifest {manifest_path} has no model asset for quality {quality!r}.{suffix}"
        )
    return None


_LANGUAGE_ROUTER_LAYOUT = "language-router-onnx-v1"
_LANGUAGE_ROUTER_COMPONENTS = ("model_en", "model_de")
_LANGUAGE_ROUTER_MODELS = {"en": "model_en", "de": "model_de"}


_REFERENCE_ARTIFACTS = frozenset(
    {
        "reference_wavlm",
        "reference_encoders",
        "reference_mapper",
        "prosody",
        "curves",
        "decoder",
        "source_params",
        "config",
    }
)


def _resolve_language_router_manifest_paths(
    config: SynthesisConfig, data: dict[str, Any], manifest_path: Path
) -> SynthesisConfig:
    runtime = data.get("runtime")
    if not isinstance(runtime, dict) or runtime.get("layout") != _LANGUAGE_ROUTER_LAYOUT:
        raise ValueError(
            f"Release manifest {manifest_path} must declare runtime layout "
            f"{_LANGUAGE_ROUTER_LAYOUT!r}"
        )
    if runtime.get("language_models") != _LANGUAGE_ROUTER_MODELS:
        raise ValueError(
            f"Release manifest {manifest_path} must map language_models to "
            "en:model_en and de:model_de"
        )
    if config.model_path is not None:
        raise ValueError(
            "Language-router manifests require component model_artifacts, not model_path"
        )

    assets = [item for item in data.get("assets", []) if isinstance(item, dict)]
    model_assets = [item for item in assets if item.get("role") == "model"]
    unexpected = {
        item.get("component")
        for item in model_assets
        if item.get("component") not in _LANGUAGE_ROUTER_COMPONENTS
    }
    if unexpected:
        raise ValueError(
            f"Release manifest {manifest_path} has unsupported model components: "
            + ", ".join(sorted(repr(component) for component in unexpected))
        )

    base = manifest_path.parent

    def asset_path(item: dict[str, Any]) -> Path:
        name = item.get("name", item.get("filename", item.get("local_name", item.get("path"))))
        if not isinstance(name, str) or not name:
            raise ValueError(f"Release manifest {manifest_path} has an unnamed asset")
        return base / name

    artifacts: dict[str, Path] = {}
    for component in _LANGUAGE_ROUTER_COMPONENTS:
        matches = [
            item
            for item in model_assets
            if item.get("component") == component and item.get("quality") == config.model_quality
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Release manifest {manifest_path} requires exactly one model asset for "
                f"component {component!r} and quality {config.model_quality!r}"
            )
        artifacts[component] = asset_path(matches[0])

    voices = [
        item
        for item in assets
        if item.get("role") == "voices" and item.get("format") == "numpy-npz"
    ]
    if len(voices) != 1:
        raise ValueError(
            f"Release manifest {manifest_path} requires exactly one voices numpy-npz asset"
        )
    voices_path = (
        Path(config.voices_path) if config.voices_path is not None else asset_path(voices[0])
    )

    config_assets = [item for item in assets if item.get("role") == "config"]
    if len(config_assets) > 1:
        raise ValueError(f"Release manifest {manifest_path} has multiple config assets")
    manifest_config = asset_path(config_assets[0]) if config_assets else None
    config_path = (
        Path(config.model_config_path) if config.model_config_path is not None else manifest_config
    )
    artifacts.update({name: Path(path) for name, path in (config.model_artifacts or {}).items()})
    unexpected = set(artifacts) - set(_LANGUAGE_ROUTER_COMPONENTS)
    if unexpected:
        raise ValueError(
            "Language-router model_artifacts contain unsupported components: "
            + ", ".join(sorted(unexpected))
        )
    for component, path in artifacts.items():
        if not path.is_file():
            raise ValueError(
                f"Release manifest {manifest_path} component {component!r} does not exist: {path}"
            )
    if not voices_path.is_file():
        raise ValueError(
            f"Release manifest {manifest_path} voices NPZ does not exist: {voices_path}"
        )
    if config_path is not None and not config_path.is_file():
        raise ValueError(f"Release manifest {manifest_path} config does not exist: {config_path}")

    return replace(
        config,
        model_path=None,
        model_artifacts=artifacts,
        voices_path=voices_path,
        model_config_path=config_path,
    )


def _resolve_reference_manifest_paths(
    config: SynthesisConfig, data: dict[str, Any], manifest_path: Path
) -> SynthesisConfig:
    base = manifest_path.parent
    manifest_assets = [
        item
        for key in ("assets", "components")
        for item in (data.get(key, []) if isinstance(data.get(key, []), list) else [])
        if isinstance(item, dict)
    ]
    artifacts: dict[str, Path] = {}
    for item in manifest_assets:
        component = item.get("component")
        role = item.get("role")
        key = component if component in _REFERENCE_ARTIFACTS else role
        if key not in _REFERENCE_ARTIFACTS:
            continue
        name = item.get("name", item.get("filename", item.get("local_name", item.get("path"))))
        if isinstance(name, str) and name:
            artifacts[str(key)] = base / name

    source_params = data.get("source_params")
    if "source_params" not in artifacts and isinstance(source_params, dict):
        name = source_params.get("path", source_params.get("filename"))
        if isinstance(name, str) and name:
            artifacts["source_params"] = base / name
    config_asset = data.get("config")
    if "config" not in artifacts:
        name = (
            config_asset.get("path", config_asset.get("filename"))
            if isinstance(config_asset, dict)
            else config_asset
        )
        if isinstance(name, str) and name:
            artifacts["config"] = base / name
    if "config" not in artifacts and (base / "config.json").is_file():
        artifacts["config"] = base / "config.json"

    artifacts.update({name: Path(path) for name, path in (config.model_artifacts or {}).items()})
    if config.model_config_path is not None:
        artifacts["config"] = Path(config.model_config_path)
    missing = sorted(_REFERENCE_ARTIFACTS - artifacts.keys())
    if missing:
        raise ValueError(
            f"Reference release manifest {manifest_path} lacks component artifacts: "
            + ", ".join(missing)
        )
    return replace(
        config,
        model_artifacts=artifacts,
        model_config_path=config.model_config_path or artifacts["config"],
    )


def _resolve_manifest_paths(config: SynthesisConfig) -> SynthesisConfig:
    if config.release_manifest_path is None:
        return config
    manifest_path = Path(config.release_manifest_path)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Release manifest {manifest_path} must contain an object")
    assets = [item for item in data.get("assets", []) if isinstance(item, dict)]
    if config.model_quality is None:
        raise ValueError("Manifest model resolution requires an effective model quality")
    from .model_profiles import get_model_profile

    profile = get_model_profile(config.model_variant or "v1.0", config.model_source or "github")
    if profile.voice_mode == "reference":
        return _resolve_reference_manifest_paths(config, data, manifest_path)
    if profile.layout == _LANGUAGE_ROUTER_LAYOUT:
        return _resolve_language_router_manifest_paths(config, data, manifest_path)
    model = _manifest_model_name(assets, quality=config.model_quality, manifest_path=manifest_path)
    voices = next(
        (
            str(item["name"])
            for item in assets
            if item.get("role") == "voices" and item.get("format") == "numpy-npz"
        ),
        next((str(item["name"]) for item in assets if item.get("role") == "voices"), None),
    )
    model_config = next(
        (str(item["name"]) for item in assets if item.get("role") == "config"), None
    )
    if data.get("schema") != 2:
        names = [str(item["name"]) for item in assets if item.get("name")]
        model = model or next((name for name in names if name.endswith(".onnx")), None)
        voices = voices or next((name for name in names if "voice" in name.lower()), None)
        model_config = model_config or next(
            (
                name
                for name in names
                if name.endswith(".json") and "manifest" not in name and "bundle" not in name
            ),
            None,
        )
    if model is None or voices is None:
        raise ValueError(f"Release manifest {manifest_path} lacks model or voice assets")
    base = manifest_path.parent
    return replace(
        config,
        model_path=config.model_path or base / model,
        voices_path=config.voices_path or base / voices,
        model_config_path=config.model_config_path
        or (base / model_config if model_config else None),
    )


def resolve_synthesis_config(
    config: SynthesisConfig,
    *,
    language: str,
    voice: str | VoiceBlend | KokoroVoicePack | ReferenceVoice | None = None,
    reference_enrollment: bool = False,
) -> SynthesisConfig:
    """Resolve one request's explicit language and voice to a concrete Kokoro profile."""
    from .model_profiles import (
        get_model_profile,
        model_id_for_voice,
        normalize_language_code,
        profile_for_language,
        profile_for_voice,
    )

    language = normalize_language_code(language)
    effective_voice = voice if voice is not None else config.voice
    if (
        isinstance(effective_voice, (ReferenceVoice, KokoroVoicePack))
        and config.audio_output_policy is not AudioOutputPolicy.RAW
        and config.voice_level.mode == "calibrated"
        and config.voice_level.gain_db is None
    ):
        raise ConfigurationError(
            "automatic voice-level calibration is unavailable for reference voices or voice packs"
        )
    source = config.model_source
    variant = config.model_variant
    if isinstance(effective_voice, ReferenceVoice):
        if variant is not None and variant != effective_voice.model_id:
            raise InvalidModelError(
                f"Reference voice belongs to model {effective_voice.model_id!r}, "
                f"not configured model {variant!r}"
            )
        variant = effective_voice.model_id
    if variant is None and isinstance(effective_voice, str):
        voice_model = model_id_for_voice(effective_voice)
        if voice_model is not None:
            voice_profile = profile_for_voice(effective_voice)
            if voice_profile is None or voice_profile.variant != voice_model:
                raise InvalidModelError(
                    f"Voice {effective_voice!r} maps to {voice_model!r} but has no compatible profile"
                )
            variant = voice_model
            source = voice_profile.source
    if variant is None and isinstance(effective_voice, str):
        voice_profile = profile_for_voice(effective_voice)
        if (
            voice_profile is not None
            and language in voice_profile.language_codes
            and source in {None, voice_profile.source}
        ):
            variant = voice_profile.variant
            source = voice_profile.source
    if variant is None:
        language_profile = profile_for_language(language)
        if language_profile is not None and source in {None, "github"}:
            variant = language_profile.variant
            source = language_profile.source if source is None else source
        elif language.startswith("zh") and source in {None, "github"}:
            variant = "v1.1-zh"
            source = "github" if source is None else source
        else:
            variant = "v1.0"
            source = "github" if source is None else source
    elif source is None:
        source = "github"

    assert source is not None and variant is not None
    try:
        profile = get_model_profile(variant, source)
    except ValueError as exc:
        raise InvalidModelError(f"Invalid model {source!r}/{variant!r}: {exc}") from exc
    if profile.runtime_available is False and config.release_manifest_path is None:
        raise InvalidModelError(
            f"Model profile {variant!r} is present but has no runtime-ready distribution"
        )
    if isinstance(effective_voice, ReferenceVoice):
        if profile.voice_mode != "reference" or profile.layout != "cloning-onnx-v1":
            raise InvalidModelError(
                "ReferenceVoice requires a model with the cloning-onnx-v1 reference layout"
            )
        if language not in profile.language_codes:
            raise InvalidLanguageError(
                f"Reference voice model {variant!r} does not support language {language!r}"
            )
    elif isinstance(effective_voice, KokoroVoicePack):
        if profile.voice_mode != "static":
            raise InvalidModelError("KokoroVoicePack requires a static Kokoro model")
        base_model = effective_voice.metadata.get("base_model")
        if isinstance(base_model, str) and base_model.strip() and base_model != variant:
            raise InvalidModelError(
                f"KokoroVoicePack declares base model {base_model!r}, "
                f"but the configured model is {variant!r}"
            )
    elif profile.voice_mode == "reference" and not reference_enrollment:
        raise InvalidVoiceError(
            "This model requires a ReferenceVoice. Enroll a reference voice before synthesis."
        )
    quality = config.model_quality or cast(
        ModelQuality, profile.available_qualities[0] if profile.available_qualities else "fp32"
    )
    resolved = _resolve_manifest_paths(
        replace(
            config,
            model_source=source,
            model_variant=variant,
            model_quality=quality,
            voice=effective_voice,
        )
    )
    if source == "huggingface" and profile.quality_files and quality not in profile.quality_files:
        available = ", ".join(profile.quality_files) or "none"
        raise InvalidModelError(
            f"Quality {quality!r} is not available for {source}/{variant}. Available: {available}"
        )
    if resolved.voice is None:
        resolved = replace(resolved, voice=profile.default_voice)
    elif (
        config.voices_path is None
        and isinstance(resolved.voice, str)
        and profile.voice_names
        and resolved.voice not in profile.voice_names
    ):
        available = ", ".join(profile.voice_names)
        raise InvalidVoiceError(
            f"Voice {resolved.voice!r} is not available for model variant {variant!r}. "
            f"Available voices: {available}"
        )
    if config.voices_path is None and isinstance(resolved.voice, str):
        voice_languages = profile.voice_languages.get(resolved.voice)
        requested_language = normalize_language_code(language).split("-", 1)[0]
        supported_languages = {
            normalize_language_code(code).split("-", 1)[0] for code in voice_languages or ()
        }
        if supported_languages and requested_language not in supported_languages:
            available = ", ".join(sorted(supported_languages))
            raise InvalidVoiceError(
                f"Voice {resolved.voice!r} does not support language {language!r}. "
                f"Supported language(s): {available}"
            )
    return replace(resolved, generation=replace(resolved.generation, lang=language))
