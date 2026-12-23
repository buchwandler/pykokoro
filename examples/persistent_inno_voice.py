"""Persist an Inno voice pack and synthesize with it from a later process.

Run ``python examples/persistent_inno_voice.py --help`` for the two commands. The
synthesis command loads only the saved pack and does not need the enrollment recording.
First use may provision Kokoro v1.0 and its Inno assets.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from pykokoro import GenerationConfig, KokoroSynthesizer, KokoroVoicePack, SynthesisConfig

MODEL_CONFIG = SynthesisConfig(
    model_source="github",
    model_variant="v1.0",
    generation=GenerationConfig(lang="en-us"),
)
EXPECTED_SAMPLE_RATE = 24_000


def enroll(reference_audio: Path, pack_path: Path) -> None:
    pack_path.parent.mkdir(parents=True, exist_ok=True)
    with KokoroSynthesizer(MODEL_CONFIG) as synthesizer:
        pack = synthesizer.enroll_voice(
            reference_audio,
            engine="inno",
            language="en-us",
            name="persistent-inno-speaker",
        )
        pack.save(pack_path)
    print(f"Saved Inno voice pack to {pack_path} (fingerprint {pack.fingerprint})")


def synthesize(text: str, pack_path: Path, output_path: Path) -> None:
    pack = KokoroVoicePack.load(pack_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with KokoroSynthesizer(MODEL_CONFIG) as synthesizer:
        rendered = synthesizer.synthesize_text(text, language="en-us", voice=pack)

    if rendered.audio.size == 0:
        raise RuntimeError("synthesis returned an empty waveform")
    if not np.isfinite(rendered.audio).all():
        raise RuntimeError("synthesis returned a non-finite waveform")
    if rendered.sample_rate != EXPECTED_SAMPLE_RATE:
        raise RuntimeError(
            f"expected {EXPECTED_SAMPLE_RATE} Hz audio, received {rendered.sample_rate} Hz"
        )

    rendered.save_wav(output_path)
    print(
        f"Verified {rendered.audio.size} finite samples at {rendered.sample_rate} Hz; "
        f"saved {output_path}"
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    enroll_parser = commands.add_parser(
        "enroll", help="enroll reference audio and save a voice pack"
    )
    enroll_parser.add_argument("reference_audio", type=Path)
    enroll_parser.add_argument("--pack", type=Path, default=Path("speaker-inno.npz"))

    synthesize_parser = commands.add_parser(
        "synthesize", help="load a saved voice pack and render new text"
    )
    synthesize_parser.add_argument("text")
    synthesize_parser.add_argument("--pack", type=Path, default=Path("speaker-inno.npz"))
    synthesize_parser.add_argument("--output", type=Path, default=Path("persistent-inno.wav"))

    args = parser.parse_args(argv)
    if args.command == "enroll":
        enroll(args.reference_audio, args.pack)
    else:
        synthesize(args.text, args.pack, args.output)


if __name__ == "__main__":
    main()
