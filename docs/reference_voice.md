# Voice enrollment

PyKokoro exposes two distinct enrollment engines through
`KokoroSynthesizer.enroll_voice()`. Inno creates a normal static Kokoro voice pack from
reference audio only. AkinVox creates a transcript-conditioned `ReferenceVoice` for its
cloning model. These outputs have separate formats and synthesis paths.

## Frontend measurement before reference enrollment

A reference-only target can be preflighted before its reference recording is loaded or
enrolled:

```text
discover / validate target and request
              ↓
measure_request   # request frontend and model-token count only
              ↓
enroll_voice      # execution-time reference conditioning
              ↓
synthesize
```

`KokoroSynthesizer.measure_request(request, maximum=...)` measures the narration request
with the same G2P/tokenizer frontend as `prepare()` and returns a `RequestMeasure`. It
does not require a `ReferenceVoice` or reference audio, enroll a voice, or run
acoustic/reference inference. The optional `maximum` lets the caller report whether the
token count fits a known model limit.

Measurement covers the narration request's frontend/model-token size only. It does not
download, inspect, or prove that a reference WAV is valid for enrollment; enrollment
errors can still occur later. `prepare()` remains synthesis-oriented and continues to
require a compatible `ReferenceVoice` for reference-only targets. Resolve and validate
reference audio in the application, then call `enroll_voice()` at execution time before
synthesizing with the resulting voice.

## Inno voice tuning

Inno v0.2 is a zero-shot voice tuner, not a strong identity cloner. It requires
reference audio but no transcript, and returns a standard `[510, 1, 256]`
`KokoroVoicePack` usable immediately with ordinary static Kokoro synthesis:

Install the optional runtime dependencies with `pip install "pykokoro[cpu,inno]"`. The
`inno` extra adds OnnxVoice's Inno runtime requirements.

The local registry may advertise Inno for Kokoro v1.0. If cached capability metadata is
stale or does not include `inno-v0.2`, call `discover_models(refresh=True)` while
online. This refreshes registry metadata only; it does not install model or Inno assets.
A later enrollment reads the refreshed cache. Asset provisioning is separate and may
still need the network on first use. The maintained
[`inno_tuner.py` example](../examples/inno_tuner.py) writes an AV_brody reference WAV
and a second WAV with the same sentence followed by new text synthesized using the
returned Inno voice pack. It uses separate AkinVox and Kokoro v1.0 models, which may
download assets on first run. The comparison is for listening only. Inno tunes a voice
but is not a strong identity cloner.

```python
from pykokoro import KokoroSynthesizer, KokoroVoicePack

with KokoroSynthesizer() as synthesizer:
    pack = synthesizer.enroll_voice("reference.wav", engine="inno", language="en")
    pack.save("speaker.npz")

    rendered = synthesizer.synthesize_text(
        "New words in the tuned voice.", language="en-us", voice=pack
    )
    rendered.save_wav("tuned.wav")

reloaded = KokoroVoicePack.load("speaker.npz")
```

For a real process boundary, run the two commands separately. The second process loads
only the saved pack, needs no reference recording, and checks for finite nonempty audio
at 24 kHz:

```bash
python examples/persistent_inno_voice.py enroll reference.wav --pack speaker.npz
python examples/persistent_inno_voice.py synthesize "New words in the tuned voice." \
  --pack speaker.npz --output tuned.wav
```

The default engine is Inno, so omit `reference_text`. Supplying a transcript to Inno is
an error. `InnoEnrollmentOptions(fmax=...)` can forward the supported `fmax` tuning
option. The reference audio is read, downmixed to finite mono float32, and passed with
its original sample rate. No raw audio is stored in the voice pack.

Enrollment requires a model whose runtime metadata advertises the `inno-v0.2` enroller.
The default selection is Kokoro v1.0. For an explicitly selected model, enrollment is
rejected unless that model advertises a compatible Inno capability. Inspect this
metadata without loading model weights:

```python
from pykokoro import discover_models

for model in discover_models(offline=True).models:
    for enroller in model.voice_enrollers:
        print(model.model_id, enroller.id, enroller.min_seconds, enroller.max_seconds)
```

Enroller metadata includes transcript requirements, supported reference duration, and
output format. The installed OnnxVoice distribution must implement the advertised
enrollment contract. PyKokoro does not depend on the Inno source package, PyTorch,
torchaudio, or Transformers.

### Capability refresh and offline behavior

`discover_models(offline=True)` reads cached capability metadata only.
`inspect_voice_enrollment_readiness()` is also strictly local: it reports `available`,
`missing`, or `unknown` after inspecting metadata and installed files, but it does not
enroll a voice or open an inference session. Unknown means the local metadata is
insufficient; it is not proof that the model lacks Inno support.

`discover_models(refresh=True)` explicitly requests a network refresh of registry
metadata only. If refresh fails but a valid cache exists, the client can fall back to
it; it never installs model assets. Combining `offline=True` and `refresh=True` raises
`ValueError` before I/O. If an offline registry cache is missing or corrupt, discovery
raises the underlying file/JSON error or `ModelRegistryError` and does not use the
network. The readiness query reports unavailable registry metadata as `unknown`.

`KokoroSynthesizer.enroll_voice()` has no offline switch. It may read or refresh
registry metadata and may provision Kokoro/Inno assets through OnnxVoice. For offline
deployment, provision the registry cache and required assets first, then inspect local
readiness. `SynthesisConfig.refresh_model_assets` controls runtime asset provisioning
and is separate from capability-registry refresh.

A model that does not advertise the requested enroller raises `UnsupportedFeatureError`;
unknown or unusable model selections raise `InvalidModelError`. Invalid audio raises
`InvalidVoiceError`. Registry loading failures may be `FileNotFoundError`,
`JSONDecodeError`, or `ModelRegistryError`. Runtime enrollment failures use
`PyKokoroError` diagnostics; they do not include raw audio or transcript content.
`KokoroVoicePack.save()` writes schema 1 of `pykokoro-voicepack-v1` as a pickle-free NPZ
archive with exactly `data.npy` and `metadata_json_utf8.npy`. The finite voice tensor
has shape `[510, 1, 256]` and dtype float16 or float32; `from_array()` canonicalizes
imported arrays to float32. Metadata is bounded JSON, not a pickle or object array.
Writes use a same-directory temporary file and atomic replacement.

`KokoroVoicePack.fingerprint` is a content fingerprint over tensor dtype, shape and
bytes, plus canonical name, engine, and metadata. It is not a SHA-256 of the NPZ file.
When the runtime provides them, `metadata["model_fingerprint"]` and
`metadata["enroller_fingerprint"]` preserve runtime technical provenance. These values
are also not file-byte hashes. VoiceFolio or another caller that needs an exact archive
hash must hash the saved file separately.

New Inno enrollment packs include `metadata["base_model"]` with the selected Kokoro
model ID. Static synthesis rejects a declared base-model ID that differs from the
selected model. This check is model-ID level; runtime model fingerprints are retained as
metadata but are not compared against the installed model at synthesis time. Historical
or manually-created packs without a reliable `metadata["base_model"]` remain loadable
and usable, with model compatibility unknown. The schema's top-level `base_model` field
defaults to `"v1.0"` when that metadata is absent for backwards compatibility; this
fallback is not provenance. Unsupported schema versions, unexpected fields, malformed
arrays, and fingerprint mismatches are rejected when loading. A pack is not a
`ReferenceVoice`, and the two formats are not interchangeable.

Generated packs have no catalog voice calibration. Voice-level mode `off` and an
explicit gain override are supported. Automatic named-voice calibration is unavailable.
Dynamic-pack blending and legacy `.pt` import are not provided.

## AkinVox reference cloning

AkinVox requires reference audio and its exact transcript. Select it explicitly. The
result is a model-bound `ReferenceVoice` state, not a static voice pack:

```python
from pykokoro import KokoroSynthesizer, ReferenceVoice

with KokoroSynthesizer() as synthesizer:
    voice = synthesizer.enroll_voice(
        "reference.wav",
        "The exact words spoken in the reference.",
        engine="akinvox",
        language="en-us",
        name="speaker",
    )
    voice.save("speaker-reference.npz")

    reusable = ReferenceVoice.load("speaker-reference.npz")
    rendered = synthesizer.synthesize_text(
        "New words with reference conditioning.", language="en-us", voice=reusable
    )
    rendered.save_wav("cloned.wav")
```

The maintained [`reference_voice.py` example](../examples/reference_voice.py) accepts a
reference-audio path, its exact transcript, and target text:

```bash
python examples/reference_voice.py reference.wav \
  "The exact words spoken in the reference." \
  "New words spoken with the enrolled voice."
```

AkinVox enrollment or synthesis may provision the cloning model through OnnxVoice. Reuse
a saved state with `ReferenceVoice.load()`; reference audio is not needed again.

### Reference requirements and limits

- Version 1 supports English only. Use `en` or `en-us` for enrollment and synthesis.
- Reference audio must be 3 to 30 seconds long, mono or multichannel, and supplied as a
  WAV/file path or NumPy waveform with an explicit sample rate.
- Use a clean, intelligible recording of one speaker. Avoid background speech, music,
  strong reverberation, silence, and clipping.
- Audio is downmixed to mono and resampled with SoXR high-quality mode. The parity test
  against the upstream resampler checks relative RMS error below `5e-4` and maximum
  absolute error below `3e-4` on its deterministic test signal.
- Supply the exact words spoken in the reference. The transcript is phonemized by the
  English frontend to prepare enrollment tokens; it is not inferred by ASR.
- `ReferenceVoice` is bound to its cloning model ID and model fingerprint. A state
  cannot be used with a different model build. Keep the saved state when reusing the
  same model.
- Reference synthesis currently requires `GenerationConfig.speed == 1.0`.
- `GenerationConfig.random_seed=None` leaves the seed unspecified so the runtime may
  apply its own default; an explicit integer requests that seed where supported.
- Automatic static-voice calibration is unavailable for a reference voice. Voice-level
  mode `off` and an explicit gain override are supported.

## Saved state and privacy

A `ReferenceVoice` NPZ stores model-bound conditioning tensors and metadata, not the
original audio or transcript. A `KokoroVoicePack` stores a static style and metadata,
not its source audio. The `ReferenceVoice.fingerprint` identifies the canonical model
binding, metadata, and conditioning tensors; the `KokoroVoicePack.fingerprint`
identifies its style tensor, name, engine, and metadata. Neither is the SHA-256 of the
saved NPZ file.

The optional `reference_audio_sha256` hashes the original sample rate as ASCII decimal,
a NUL byte, and the decoded, downmixed mono float32 sample bytes before resampling. For
a WAV input it is not a hash of the original file bytes. `reference_text_sha256` hashes
the exact UTF-8 bytes of the supplied transcript. These stable hashes are identifiers,
not anonymization.

When exposed by OnnxVoice, Inno `model_fingerprint` covers the model identity, selected
distribution and quality, Inno revision, and SHA-256 records for the base model, Inno
graph, and tuner metadata, excluding local paths. `enroller_fingerprint` covers the
enroller ID, version and commit, checkpoint digest, graph digest, and tuner metadata
digest. They are technical provenance, not an archive hash or a reference-audio hash. A
caller that needs the exact saved-file hash must hash the file separately.

Conditioning state is derived from a person's voice and should be handled as sensitive
data. Protect and share it only with the speaker's permission. You must have permission
to use reference voices for synthesis.

The runtime uses OnnxVoice and ONNX Runtime. PyKokoro does not require PyTorch,
torchaudio, Transformers, or the AkinVox Python package for these features. Reference
audio and transcript content are not written into synthesis traces by default.

For enrollment or synthesis troubleshooting, catch `PyKokoroError` and serialize
`pykokoro.error_diagnostic(exc)`. The stage distinguishes `reference_enrollment` from
`voice_enrollment`; safe SHA-256 reference fingerprints may be included, but the raw
transcript and audio arrays are not. Existing typed exceptions remain appropriate for
normal control flow. See the [API reference](api_reference.md) for public enrollment
types and [model discovery](languages.md) for runtime capability metadata.
