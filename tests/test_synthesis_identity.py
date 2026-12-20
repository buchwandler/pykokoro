from __future__ import annotations

import numpy as np

import pykokoro
from pykokoro.generation_config import GenerationConfig
from pykokoro.synthesis_config import SynthesisConfig, resolve_synthesis_config
from pykokoro.synthesis_identity import SynthesisIdentity, build_synthesis_identity
from pykokoro.synthesis_types import SayAsSpan
from pykokoro.voice_pack import KokoroVoicePack


def _identity(
    config: SynthesisConfig | None = None,
    *,
    say_as: tuple[SayAsSpan, ...] = (),
) -> SynthesisIdentity:
    resolved = resolve_synthesis_config(
        config or SynthesisConfig(), language="en-us", voice="af_heart"
    )
    return build_synthesis_identity(resolved, language="en-us", voice=resolved.voice, say_as=say_as)


def test_resolved_synthesis_identity_is_stable_and_output_sensitive() -> None:
    base = _identity()
    same = _identity()
    faster = _identity(SynthesisConfig(generation=GenerationConfig(speed=1.2)))

    assert base.package_version == pykokoro.__version__
    assert base.model_id == "github:v1.0:fp32"
    assert base.voice == "af_heart"
    assert base.language == "en-us"
    assert base.short_sentence == '{"enabled":false}'
    assert base.cache_key == same.cache_key
    assert base.cache_key != faster.cache_key
    assert len(base.cache_key) == 64


def test_sentence_ending_context_identity_is_effective_and_voice_scoped() -> None:
    config = SynthesisConfig(
        generation=GenerationConfig(enable_sentence_ending_context=True),
        model_source="github",
        model_variant="akinvox-multispeaker-v1",
    )
    resolved = resolve_synthesis_config(config, language="en-us", voice="AV_brody")
    enabled = build_synthesis_identity(resolved, language="en-us", voice=resolved.voice)

    disabled_config = SynthesisConfig(
        generation=GenerationConfig(enable_sentence_ending_context=False),
        model_source="github",
        model_variant="akinvox-multispeaker-v1",
    )
    disabled_resolved = resolve_synthesis_config(
        disabled_config, language="en-us", voice="AV_brody"
    )
    disabled = build_synthesis_identity(
        disabled_resolved, language="en-us", voice=disabled_resolved.voice
    )

    other_resolved = resolve_synthesis_config(config, language="en-us", voice="AV_ariala")
    other = build_synthesis_identity(other_resolved, language="en-us", voice=other_resolved.voice)

    assert enabled.sentence_ending_context is True
    assert disabled.sentence_ending_context is False
    assert other.sentence_ending_context is False
    assert enabled.cache_key != disabled.cache_key
    other_disabled_config = SynthesisConfig(
        generation=GenerationConfig(enable_sentence_ending_context=False),
        model_source="github",
        model_variant="akinvox-multispeaker-v1",
    )
    other_disabled_resolved = resolve_synthesis_config(
        other_disabled_config, language="en-us", voice="AV_ariala"
    )
    other_disabled = build_synthesis_identity(
        other_disabled_resolved, language="en-us", voice=other_disabled_resolved.voice
    )

    assert enabled.sentence_ending_context is True
    assert disabled.sentence_ending_context is False
    assert other.sentence_ending_context is False
    assert enabled.cache_key != disabled.cache_key
    assert other.cache_key == other_disabled.cache_key


def test_synthesis_identity_includes_semantic_say_as_values() -> None:
    first = _identity(say_as=(SayAsSpan(0, 3, "characters"),))
    same = _identity(say_as=(SayAsSpan(0, 3, "characters"),))
    changed_detail = _identity(say_as=(SayAsSpan(0, 3, "characters", detail="letters"),))

    assert first.cache_key == same.cache_key
    assert first.cache_key != changed_detail.cache_key
    assert first.say_as == ((0, 3, "characters", None, None),)


def test_synthesis_identity_includes_active_long_text_policy() -> None:
    base = _identity()
    sentence = _identity(SynthesisConfig(long_text_split="sentence"))
    automatic_spacy = _identity(
        SynthesisConfig(long_text_split="sentence", long_text_use_spacy=None)
    )
    inactive_spacy_setting = _identity(SynthesisConfig(long_text_use_spacy=True))

    assert base.cache_key == inactive_spacy_setting.cache_key
    assert base.cache_key != sentence.cache_key
    assert sentence.cache_key != automatic_spacy.cache_key


def test_synthesis_identity_does_not_include_transient_model_paths(tmp_path) -> None:
    first = _identity(SynthesisConfig(model_path=tmp_path / "one.onnx"))
    second = _identity(SynthesisConfig(model_path=tmp_path / "two.onnx"))

    assert first.cache_key == second.cache_key


def test_voice_pack_identity_uses_its_precomputed_fingerprint() -> None:
    first = KokoroVoicePack.from_array(
        np.zeros((510, 1, 256), dtype=np.float32), engine="inno-v0.2"
    )
    changed = np.zeros((510, 1, 256), dtype=np.float32)
    changed[0, 0, 0] = 1
    second = KokoroVoicePack.from_array(changed, engine="inno-v0.2")

    resolved = resolve_synthesis_config(SynthesisConfig(voice=first), language="en-us")
    identity = build_synthesis_identity(resolved, language="en-us", voice=resolved.voice)
    second_resolved = resolve_synthesis_config(SynthesisConfig(voice=second), language="en-us")
    second_identity = build_synthesis_identity(
        second_resolved, language="en-us", voice=second_resolved.voice
    )

    assert identity.voice == f"voicepack:{first.fingerprint}"
    assert identity.cache_key != second_identity.cache_key
