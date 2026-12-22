"""Compare AV_brody speech with an Inno-tuned voice pack.

Run with ``python examples/inno_tuner.py``. The first run may download model
assets for the AkinVox Brody reference and the Kokoro v1.0 Inno enroller.
"""

from __future__ import annotations

from pykokoro import GenerationConfig, KokoroSynthesizer, SynthesisConfig

try:
    from ._output import artifact_path
except ImportError:
    from _output import artifact_path

LANGUAGE = "en-us"
REFERENCE_TEXT = (
    "Beyond the last house in the village, a narrow path crossed the meadow, where the morning "
    "light touched the grass and a small stream moved quietly beneath the old stone bridge."
)
FOLLOWUP_TEXT = (
    "Today, we will follow the river toward the hills and see what the afternoon brings."
)
COMPARISON_TEXT = f"{REFERENCE_TEXT} {FOLLOWUP_TEXT}"

BRODY_CONFIG = SynthesisConfig(
    voice="AV_brody",
    model_source="github",
    model_variant="akinvox-multispeaker-v1",
    generation=GenerationConfig(lang=LANGUAGE),
)
INNO_CONFIG = SynthesisConfig(
    model_source="github",
    model_variant="v1.0",
    refresh_model_assets=True,
    generation=GenerationConfig(lang=LANGUAGE),
)


def main() -> None:
    reference_path = artifact_path("inno_tuner_reference.wav")
    tuned_path = artifact_path("inno_tuner_comparison.wav")

    print("First run may download model assets for AV_brody and the Inno v1.0 enroller.")
    print("Refreshing the model catalog and Inno v1.0 assets to avoid stale cached capabilities.")
    print(f"Rendering AV_brody reference: {REFERENCE_TEXT}")
    with KokoroSynthesizer(BRODY_CONFIG) as synthesizer:
        reference = synthesizer.synthesize_text(
            REFERENCE_TEXT,
            language=LANGUAGE,
            voice="AV_brody",
        )
    reference.save_wav(reference_path)
    print(
        f"Reference WAV: {reference_path} "
        f"({len(reference.audio) / reference.sample_rate:.2f} s, {reference.sample_rate} Hz)"
    )

    print("Enrolling the reference audio with Inno, without a transcript.")
    with KokoroSynthesizer(INNO_CONFIG) as synthesizer:
        voice_pack = synthesizer.enroll_voice(
            reference_path,
            engine="inno",
            language=LANGUAGE,
            name="inno-tuned-brody-reference",
        )
        print(f"Rendering Inno-tuned text: {COMPARISON_TEXT}")
        tuned = synthesizer.synthesize_text(
            COMPARISON_TEXT,
            language=LANGUAGE,
            voice=voice_pack,
        )
    tuned.save_wav(tuned_path)
    print(
        f"Inno-tuned WAV: {tuned_path} "
        f"({len(tuned.audio) / tuned.sample_rate:.2f} s, {tuned.sample_rate} Hz)"
    )


if __name__ == "__main__":
    main()
