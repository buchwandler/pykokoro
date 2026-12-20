from __future__ import annotations

from typing import get_args

import pytest

import pykokoro
from pykokoro import (
    AudioOutputPolicy,
    LongTextSplitMode,
    SynthesisConfig,
    SynthesisInputTooLongError,
)
from pykokoro.exceptions import ConfigurationError, InvalidModelError
from pykokoro.generation_config import GenerationConfig
from pykokoro.synthesis_config import (
    _allows_processed_features,
    _forbids_silence_trim,
    _requires_raw_sample_identity,
    _uses_sentence_ending_context,
    resolve_synthesis_config,
)


def test_synthesis_config_never_splits_long_text() -> None:
    config = SynthesisConfig()

    assert config.long_text_split == "none"


def test_audio_output_policy_is_public_and_defaults_to_processed() -> None:
    config = SynthesisConfig()

    assert config.audio_output_policy is AudioOutputPolicy.PROCESSED
    assert AudioOutputPolicy.PROCESSED.value == "processed"
    assert AudioOutputPolicy.PRESERVE_SILENCE.value == "preserve_silence"
    assert AudioOutputPolicy.RAW.value == "raw"
    assert pykokoro.AudioOutputPolicy is AudioOutputPolicy
    assert "AudioOutputPolicy" in pykokoro.__all__
    assert SynthesisConfig(audio_output_policy=AudioOutputPolicy.RAW).audio_output_policy is (
        AudioOutputPolicy.RAW
    )
    assert (
        SynthesisConfig(audio_output_policy=AudioOutputPolicy.PRESERVE_SILENCE).audio_output_policy
        is AudioOutputPolicy.PRESERVE_SILENCE
    )


@pytest.mark.parametrize(
    ("policy", "trim_forbidden", "processed_features", "raw_identity"),
    [
        (AudioOutputPolicy.PROCESSED, False, True, False),
        (AudioOutputPolicy.PRESERVE_SILENCE, True, True, False),
        (AudioOutputPolicy.RAW, True, False, True),
    ],
)
def test_audio_output_policy_semantics_matrix(
    policy: AudioOutputPolicy,
    trim_forbidden: bool,
    processed_features: bool,
    raw_identity: bool,
) -> None:
    assert _forbids_silence_trim(policy) is trim_forbidden
    assert _allows_processed_features(policy) is processed_features
    assert _requires_raw_sample_identity(policy) is raw_identity


def test_synthesis_config_rejects_invalid_audio_output_policy() -> None:
    with pytest.raises(
        ConfigurationError, match="audio_output_policy must be an AudioOutputPolicy"
    ):
        SynthesisConfig(audio_output_policy="raw")  # type: ignore[arg-type]


def test_synthesis_config_accepts_sentence_splitting() -> None:
    config = SynthesisConfig(long_text_split="sentence")

    assert config.long_text_split == "sentence"


def test_synthesis_config_rejects_unknown_long_text_mode() -> None:
    with pytest.raises(ConfigurationError, match="long_text_split must be 'none' or 'sentence'"):
        SynthesisConfig(long_text_split="unsupported")  # type: ignore[arg-type]


@pytest.mark.parametrize("use_spacy", [True, False, None])
def test_synthesis_config_accepts_explicit_spacy_policy(use_spacy: bool | None) -> None:
    assert SynthesisConfig(long_text_use_spacy=use_spacy).long_text_use_spacy is use_spacy


def test_synthesis_config_rejects_invalid_spacy_policy() -> None:
    with pytest.raises(ConfigurationError, match="long_text_use_spacy must"):
        SynthesisConfig(long_text_use_spacy="auto")  # type: ignore[arg-type]


def test_long_text_mode_and_input_error_are_public_and_structured() -> None:
    error = SynthesisInputTooLongError(
        text_length=100,
        token_count=511,
        max_tokens=510,
        model_id="github:v1.0:fp32",
    )

    assert get_args(LongTextSplitMode) == ("none", "sentence")
    assert issubclass(SynthesisInputTooLongError, ValueError)
    assert error.text_length == 100
    assert error.token_count == 511
    assert error.max_tokens == 510
    assert error.model_id == "github:v1.0:fp32"
    assert "LongTextSplitMode" in pykokoro.__all__
    assert "SynthesisInputTooLongError" in pykokoro.__all__


def test_invalid_speed_is_a_typed_configuration_error() -> None:
    with pytest.raises(ConfigurationError, match="speed must"):
        GenerationConfig(speed=0)


def test_model_resolution_uses_typed_error() -> None:
    with pytest.raises(InvalidModelError, match="Invalid model"):
        resolve_synthesis_config(
            SynthesisConfig(model_variant="unknown"),  # type: ignore[arg-type]
            language="en-us",
        )


def test_cache_dir_survives_synthesis_config_resolution(tmp_path) -> None:
    config = SynthesisConfig(cache_dir=tmp_path, voice="af_heart")

    resolved = resolve_synthesis_config(config, language="en-us")

    assert resolved.cache_dir == tmp_path


def _reference_voice():
    import numpy as np

    from pykokoro import ReferenceVoice

    return ReferenceVoice(
        style=np.zeros((1, 256), dtype=np.float32),
        memory=np.ones((1, 2, 192), dtype=np.float32),
        memory_mask=np.ones((1, 2), dtype=np.bool_),
        model_id="en-akinvox-cloning-v1",
        model_fingerprint="model-build",
    )


def test_reference_voice_selects_only_its_bound_cloning_model() -> None:
    voice = _reference_voice()

    resolved = resolve_synthesis_config(SynthesisConfig(), language="en-us", voice=voice)

    assert resolved.model_variant == "en-akinvox-cloning-v1"
    assert resolved.voice is voice


def test_reference_voice_rejects_explicit_model_conflict() -> None:
    with pytest.raises(InvalidModelError, match="belongs to model"):
        resolve_synthesis_config(
            SynthesisConfig(model_variant="v1.0"), language="en-us", voice=_reference_voice()
        )


def test_reference_only_model_requires_enrollment_and_keeps_english_default_static() -> None:
    from pykokoro.exceptions import InvalidVoiceError

    with pytest.raises(InvalidVoiceError, match="Enroll a reference voice"):
        resolve_synthesis_config(
            SynthesisConfig(model_variant="en-akinvox-cloning-v1"), language="en-us"
        )

    regular = resolve_synthesis_config(SynthesisConfig(), language="en-us")
    assert regular.model_variant == "v1.0"
    assert regular.voice == "af_heart"


def test_sentence_ending_context_selection_is_explicit_and_target_scoped() -> None:
    enabled = SynthesisConfig(
        generation=GenerationConfig(enable_sentence_ending_context=True),
        model_source="github",
        model_variant="akinvox-multispeaker-v1",
    )
    resolved = resolve_synthesis_config(enabled, language="en-us", voice="AV_brody")

    assert _uses_sentence_ending_context(resolved, language="en-us", voice=resolved.voice)
    assert not _uses_sentence_ending_context(resolved, language="de-de", voice=resolved.voice)
    assert not _uses_sentence_ending_context(resolved, language="en-us", voice="AV_ariala")

    disabled = resolve_synthesis_config(
        SynthesisConfig(model_source="github", model_variant="akinvox-multispeaker-v1"),
        language="en-us",
        voice="AV_brody",
    )
    assert not _uses_sentence_ending_context(disabled, language="en-us", voice=disabled.voice)

    raw = resolve_synthesis_config(
        SynthesisConfig(
            generation=GenerationConfig(enable_sentence_ending_context=True),
            model_source="github",
            model_variant="akinvox-multispeaker-v1",
            audio_output_policy=AudioOutputPolicy.RAW,
        ),
        language="en-us",
        voice="AV_brody",
    )
    assert not _uses_sentence_ending_context(raw, language="en-us", voice=raw.voice)

    other_model = resolve_synthesis_config(
        SynthesisConfig(
            generation=GenerationConfig(enable_sentence_ending_context=True),
            model_source="github",
            model_variant="v1.0",
        ),
        language="en-us",
        voice="AV_brody",
    )
    assert not _uses_sentence_ending_context(other_model, language="en-us", voice=other_model.voice)
