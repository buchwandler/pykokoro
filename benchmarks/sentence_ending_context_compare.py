from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from pykokoro import (
    AudioOutputPolicy,
    GenerationConfig,
    KokoroSynthesizer,
    SynthesisConfig,
    VoiceLevelConfig,
)

_CASES = (
    ("gold-period", "The evening sky had turned gold."),
    ("gold-question", "Did the evening sky turn gold?"),
    ("gold-exclamation", "The evening sky had turned gold!"),
    ("coat-period", "They found the coat."),
    ("coat-question", "Did they find the coat?"),
    ("coat-exclamation", "They found the coat!"),
    ("glass-period", "She set down the glass."),
    ("glass-question", "Did she set down the glass?"),
    ("glass-exclamation", "She set down the glass!"),
)
_CONTINUATION = " The next scene begins now."


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    pcm = np.rint(np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        output.writeframes(pcm.tobytes())


def _render_case(
    synthesizer: KokoroSynthesizer,
    *,
    output_dir: Path,
    case_id: str,
    text: str,
    seed: int,
    mode: str,
) -> dict[str, object]:
    started = time.perf_counter()
    rendered = synthesizer.synthesize_text(text, language="en-us", voice="AV_brody")
    elapsed = time.perf_counter() - started
    audio = np.asarray(rendered.audio, dtype=np.float32).reshape(-1)
    filename = f"{case_id}-seed-{seed}-{mode}.wav"
    _save_wav(output_dir / filename, audio, rendered.sample_rate)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
    tail = audio[-round(rendered.sample_rate * 0.25) :]
    tail_rms = float(np.sqrt(np.mean(np.square(tail)))) if tail.size else 0.0
    seconds = audio.size / rendered.sample_rate
    return {
        "case": case_id,
        "seed": seed,
        "mode": mode,
        "text": text,
        "file": filename,
        "frames": int(audio.size),
        "sample_rate": rendered.sample_rate,
        "seconds": seconds,
        "runtime_seconds": elapsed,
        "rtf": elapsed / seconds if seconds else None,
        "peak": peak,
        "clipped_samples": int(np.count_nonzero(np.abs(audio) >= 1.0)),
        "rms": rms,
        "tail_250ms_rms": tail_rms,
    }


def _summarize(records: list[dict[str, object]]) -> dict[str, object]:
    groups: dict[str, object] = {}
    for mode in ("body-only", "contextual"):
        selected = [record for record in records if record["mode"] == mode]
        runtimes = [float(record["runtime_seconds"]) for record in selected]
        groups[mode] = {
            "renders": len(selected),
            "mean_runtime_seconds": float(np.mean(runtimes)),
            "max_runtime_seconds": max(runtimes),
            "max_peak": max(float(record["peak"]) for record in selected),
            "clipped_samples": sum(int(record["clipped_samples"]) for record in selected),
        }

    return {
        "render_count": len(records),
        "case_count": len(_CASES),
        "seed_count": len({record["seed"] for record in records}),
        "groups": groups,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare local AV_brody body-only and contextual sentence endings."
    )
    parser.add_argument("--model-en-path", type=Path, required=True)
    parser.add_argument("--model-de-path", type=Path, required=True)
    parser.add_argument("--voices-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261006, 20261007, 20261008])
    args = parser.parse_args()

    model_en_path = args.model_en_path.resolve()
    model_de_path = args.model_de_path.resolve()
    voices_path = args.voices_path.resolve()
    for path in (model_en_path, model_de_path, voices_path):
        if not path.is_file():
            parser.error(f"local model asset does not exist: {path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, object]] = []
    for seed in args.seeds:
        config = SynthesisConfig(
            voice="AV_brody",
            generation=GenerationConfig(lang="en-us", random_seed=seed),
            model_source="github",
            model_variant="akinvox-multispeaker-v1",
            model_artifacts={"model_en": model_en_path, "model_de": model_de_path},
            voices_path=voices_path,
            audio_output_policy=AudioOutputPolicy.PRESERVE_SILENCE,
            voice_level=VoiceLevelConfig(mode="off"),
            long_text_split="none",
            long_text_use_spacy=False,
        )
        with KokoroSynthesizer(config) as synthesizer:
            for case_id, body in _CASES:
                records.append(
                    _render_case(
                        synthesizer,
                        output_dir=args.output_dir,
                        case_id=case_id,
                        text=body,
                        seed=seed,
                        mode="body-only",
                    )
                )
                records.append(
                    _render_case(
                        synthesizer,
                        output_dir=args.output_dir,
                        case_id=case_id,
                        text=body + _CONTINUATION,
                        seed=seed,
                        mode="contextual",
                    )
                )

    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    report = {
        "source_revision": revision,
        "model_variant": "akinvox-multispeaker-v1",
        "voice": "AV_brody",
        "language": "en-us",
        "model_en_path": str(model_en_path),
        "model_en_sha256": _sha256(model_en_path),
        "model_de_path": str(model_de_path),
        "model_de_sha256": _sha256(model_de_path),
        "voices_path": str(voices_path),
        "voices_sha256": _sha256(voices_path),
        "audio_output_policy": AudioOutputPolicy.PRESERVE_SILENCE.value,
        "continuation": _CONTINUATION,
        "summary": _summarize(records),
        "records": records,
    }
    report_path = args.output_dir / "comparison.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} rendered cases to {args.output_dir}")
    print(f"Comparison metadata: {report_path}")


if __name__ == "__main__":
    main()
