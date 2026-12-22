"""Validated, provider-neutral client for the pykokoro model registry."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .utils import get_user_cache_path

MODEL_REGISTRY_URL = (
    "https://raw.githubusercontent.com/buchwandler/kokoro-onnx-models/main/catalog/models.json"
)
logger = logging.getLogger(__name__)
DEFAULT_REGISTRY_MAX_AGE_S = 24 * 60 * 60
DownloadPreference = Literal["auto", "github", "huggingface", "upstream"]


class ModelRegistryError(RuntimeError):
    """Raised when the model registry or an artifact is unusable."""


class ArtifactIntegrityError(ModelRegistryError):
    """Artifact bytes do not match the selected registry metadata."""

    def __init__(
        self,
        artifact_id: str,
        *,
        reason: str,
        expected: str | int | None = None,
        actual: str | int | None = None,
    ) -> None:
        self.artifact_id = artifact_id
        self.reason = reason
        self.expected = expected
        self.actual = actual
        detail = f"expected {expected!r}, got {actual!r}" if expected is not None else ""
        super().__init__(f"{reason} for artifact {artifact_id!r}: {detail}".rstrip(": "))


@dataclass(frozen=True, slots=True)
class RuntimeArtifact:
    id: str
    role: str
    format: str
    url: str
    local_name: str
    size: int
    sha256: str
    quality: str | None = None
    component: str | None = None
    voice: str | None = None
    handling: Mapping[str, Any] | None = None


ArtifactByteProgress = Callable[[RuntimeArtifact, int, int], None]
ArtifactPhaseProgress = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class VoiceEnrollerSpec:
    id: str
    kind: str
    transcript_required: bool
    min_seconds: float
    max_seconds: float
    recommended_seconds: float | None
    output_format: str


def _voice_enroller_specs(
    runtime: Mapping[str, Any], model_id: str
) -> tuple[VoiceEnrollerSpec, ...]:
    raw_specs = runtime.get("voice_enrollers", [])
    if not isinstance(raw_specs, list):
        raise ModelRegistryError(f"Model {model_id} has invalid voice enrollers")
    specs: list[VoiceEnrollerSpec] = []
    seen_ids: set[str] = set()
    for raw in raw_specs:
        if not isinstance(raw, Mapping):
            raise ModelRegistryError(f"Model {model_id} has invalid voice enroller metadata")
        enroller_id = raw.get("id")
        kind = raw.get("kind")
        output_format = raw.get("output_format")
        transcript_required = raw.get("transcript_required")
        output = raw.get("output")
        if output_format is None and isinstance(output, Mapping):
            output_format = output.get("format")
        minimum = raw.get("min_seconds")
        maximum = raw.get("max_seconds")
        recommended = raw.get("recommended_seconds")
        if (
            not isinstance(enroller_id, str)
            or not enroller_id.strip()
            or enroller_id in seen_ids
            or not isinstance(kind, str)
            or not kind.strip()
            or not isinstance(output_format, str)
            or not output_format.strip()
            or not isinstance(transcript_required, bool)
            or type(minimum) not in (int, float)
            or type(maximum) not in (int, float)
            or minimum < 0
            or maximum <= minimum
            or (recommended is not None and type(recommended) not in (int, float))
            or (recommended is not None and not minimum <= recommended <= maximum)
        ):
            raise ModelRegistryError(f"Model {model_id} has invalid voice enroller metadata")
        seen_ids.add(enroller_id)
        specs.append(
            VoiceEnrollerSpec(
                id=enroller_id,
                kind=kind,
                transcript_required=transcript_required,
                min_seconds=float(minimum),
                max_seconds=float(maximum),
                recommended_seconds=float(recommended) if recommended is not None else None,
                output_format=output_format,
            )
        )
    return tuple(specs)


@dataclass(frozen=True, slots=True)
class RuntimeDistribution:
    id: str
    provider: str
    transport: str
    runtime_ready: bool
    artifacts: tuple[RuntimeArtifact, ...]
    repository: str | None = None
    revision: str | None = None
    release_key: str | None = None
    release_tag: str | None = None
    provenance: Mapping[str, Any] | None = None

    def artifact(self, role: str, *, quality: str | None = None) -> RuntimeArtifact:
        matches = [
            item
            for item in self.artifacts
            if item.role == role and (quality is None or item.quality == quality)
        ]
        if not matches:
            available = ", ".join(
                f"{item.role}/{item.quality or item.format}" for item in self.artifacts
            )
            detail = f" ({available})" if available else ""
            quality_detail = f" quality {quality!r}" if quality is not None else ""
            raise ModelRegistryError(
                f"Distribution {self.id!r} has no {role}{quality_detail}{detail}"
            )
        return matches[0]

    @property
    def qualities(self) -> tuple[str, ...]:
        return tuple(
            item.quality
            for item in self.artifacts
            if item.role == "model" and item.quality is not None
        )


@dataclass(frozen=True, slots=True)
class RuntimeModel:
    model_id: str
    data: Mapping[str, Any]
    distributions: tuple[RuntimeDistribution, ...]

    @property
    def runtime(self) -> Mapping[str, Any]:
        return self.data["runtime"]

    @property
    def voices(self) -> tuple[str, ...]:
        return tuple(str(voice) for voice in self.runtime.get("voices", ()))

    @property
    def voice_metadata(self) -> Mapping[str, Mapping[str, str]]:
        metadata = self.runtime.get("voice_metadata", {})
        if not isinstance(metadata, Mapping):
            return {}
        return {
            str(name): {str(key): str(value) for key, value in detail.items()}
            for name, detail in metadata.items()
            if isinstance(detail, Mapping)
        }

    @property
    def default_voice(self) -> str | None:
        value = self.runtime.get("default_voice")
        return value if isinstance(value, str) else None

    @property
    def voice_mode(self) -> str:
        return str(self.runtime.get("voice_mode", "static"))

    @property
    def voice_enrollers(self) -> tuple[VoiceEnrollerSpec, ...]:
        return _voice_enroller_specs(self.runtime, self.model_id)

    @property
    def runtime_available(self) -> bool:
        return bool(self.data.get("runtime_available", True))

    @property
    def language_codes(self) -> tuple[str, ...]:
        values = self.data.get("language_codes", self.runtime.get("language_codes", []))
        codes = tuple(str(value) for value in values)
        if self.model_id == "pt-eu-logus2k" and tuple(code.lower() for code in codes) == ("pt",):
            # Older catalog revisions used generic pt for this European Portuguese model.
            return ("pt-pt",)
        return codes

    @property
    def frontend(self) -> str:
        return str(self.data.get("frontend", self.runtime.get("frontend", "")))

    @property
    def layout(self) -> str:
        return str(self.runtime.get("layout", ""))

    @property
    def sample_rate(self) -> int:
        return int(self.data.get("sample_rate", self.runtime.get("sample_rate", 24000)))

    @property
    def max_tokens(self) -> int:
        return int(self.runtime.get("max_tokens", self.data.get("max_tokens", 510)))

    @property
    def onnx_contract(self) -> Mapping[str, Any]:
        contract = self.data.get(
            "onnx_contract", self.runtime.get("onnx", self.data.get("onnx", {}))
        )
        return contract if isinstance(contract, Mapping) else {}

    @property
    def redistribution_allowed(self) -> bool:
        license_data = self.data.get("license")
        if isinstance(license_data, Mapping):
            redistribution = str(license_data.get("redistribution", "allowed"))
            if (
                redistribution.lower().startswith("restrict")
                or redistribution.lower() == "forbidden"
            ):
                return False
        policy = self.data.get("redistribution", self.data.get("redistribution_allowed", True))
        if isinstance(policy, Mapping):
            return bool(policy.get("allowed", True))
        return bool(policy)

    def distribution(self, preference: DownloadPreference = "auto") -> RuntimeDistribution:
        available = tuple(item for item in self.distributions if item.runtime_ready)
        if not available:
            raise ModelRegistryError(f"Model {self.model_id!r} has no runtime-ready distribution")
        return select_distribution(available, preference)


@dataclass(frozen=True, slots=True)
class ModelRegistry:
    data: Mapping[str, Any]
    source: str
    cache_fallback: bool = False

    @property
    def models(self) -> Mapping[str, RuntimeModel]:
        return {
            model_id: RuntimeModel(
                model_id,
                model,
                tuple(_distribution(item) for item in model["distributions"]),
            )
            for model_id, model in self.data["models"].items()
        }

    def model(self, model_id: str) -> RuntimeModel:
        try:
            return self.models[model_id]
        except KeyError as exc:
            raise ModelRegistryError(f"Unknown model profile: {model_id}") from exc


class RegistryClient:
    """Load, cache, validate, and resolve the central model registry."""

    def __init__(
        self,
        *,
        url: str | None = None,
        path: Path | None = None,
        cache_path: Path | None = None,
    ) -> None:
        self.url = url or os.environ.get("PYKOKORO_MODEL_REGISTRY_URL", MODEL_REGISTRY_URL)
        configured_path = os.environ.get("PYKOKORO_MODEL_REGISTRY_PATH")
        self.path = path or (Path(configured_path) if configured_path else None)
        self.cache_path = cache_path or get_user_cache_path("registry") / "models.json"

    def load(
        self,
        *,
        offline: bool = False,
        refresh: bool = False,
        allow_cache_fallback: bool = True,
        max_cache_age_s: float | None = DEFAULT_REGISTRY_MAX_AGE_S,
    ) -> ModelRegistry:
        if offline and refresh:
            raise ValueError("offline and refresh cannot be combined")
        logger.debug(
            "registry.load.start path=%s offline=%s refresh=%s",
            self.path or self.cache_path,
            offline,
            refresh,
        )
        if self.path is not None:
            data = _read_json(self.path)
            _validate_registry(data)
            return ModelRegistry(data, str(self.path))
        if offline:
            data = _read_json(self.cache_path)
            _validate_registry(data)
            return ModelRegistry(data, str(self.cache_path))
        if (
            not refresh
            and max_cache_age_s is not None
            and max_cache_age_s > 0
            and self.cache_path.is_file()
        ):
            try:
                age_s = max(0.0, time.time() - self.cache_path.stat().st_mtime)
                if age_s <= max_cache_age_s:
                    data = _read_json(self.cache_path)
                    _validate_registry(data)
                    logger.debug(
                        "registry.load.cache_hit path=%s age_ms=%.3f",
                        self.cache_path,
                        age_s * 1000.0,
                    )
                    return ModelRegistry(data, str(self.cache_path))
            except (OSError, json.JSONDecodeError, ModelRegistryError):
                pass
        request_url = _cache_busted_url(self.url) if refresh else self.url
        headers = {"User-Agent": "pykokoro-model-registry/1"}
        if refresh:
            headers.update({"Cache-Control": "no-cache", "Pragma": "no-cache"})
            logger.info("registry.load.refresh reason=explicit")
        remote_started = time.perf_counter()
        try:
            with urllib.request.urlopen(
                urllib.request.Request(request_url, headers=headers),
                timeout=60,
            ) as response:
                data = json.loads(response.read())
            _validate_registry(data)
        except (OSError, urllib.error.URLError, json.JSONDecodeError, ModelRegistryError) as exc:
            if not allow_cache_fallback:
                raise ModelRegistryError(f"Cannot load fresh model registry: {exc}") from exc
            if not self.cache_path.is_file():
                raise ModelRegistryError(f"Cannot load model registry: {exc}") from exc
            try:
                data = _read_json(self.cache_path)
                _validate_registry(data)
            except (OSError, json.JSONDecodeError, ModelRegistryError) as cache_exc:
                raise ModelRegistryError(
                    f"Cannot load model registry or valid cache: {cache_exc}"
                ) from exc
            logger.warning(
                "Unable to refresh model registry (%s); using cached registry %s",
                exc,
                self.cache_path,
            )
            logger.debug(
                "registry.load.remote.finish elapsed_ms=%.3f",
                (time.perf_counter() - remote_started) * 1000.0,
            )
            return ModelRegistry(data, str(self.cache_path), cache_fallback=True)
        logger.debug(
            "registry.load.remote.finish elapsed_ms=%.3f",
            (time.perf_counter() - remote_started) * 1000.0,
        )
        _write_json_atomically(self.cache_path, data)
        return ModelRegistry(data, self.url)

    def select_distribution(
        self, model_id: str, preference: DownloadPreference = "auto", *, offline: bool = False
    ) -> RuntimeDistribution:
        return self.load(offline=offline).model(model_id).distribution(preference)

    def select_artifact(
        self,
        model_id: str,
        role: str,
        *,
        quality: str | None = None,
        preference: DownloadPreference = "auto",
        offline: bool = False,
    ) -> RuntimeArtifact:
        distribution = self.select_distribution(model_id, preference, offline=offline)
        return distribution.artifact(role, quality=quality)


def _cache_busted_url(url: str) -> str:
    parsed = urlsplit(url)
    query = parse_qsl(parsed.query, keep_blank_values=True)
    query.append(("pykokoro_refresh", str(time.time_ns())))
    return urlunsplit(parsed._replace(query=urlencode(query)))


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ModelRegistryError(f"Registry {path} must contain an object")
    return data


def _write_json_atomically(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.write("\n")
    temporary.replace(path)


def _validate_registry(data: Mapping[str, Any]) -> None:
    if data.get("schema") != 1 or data.get("runtime_contract") != 1:
        raise ModelRegistryError("Unsupported model registry schema or runtime contract")
    models = data.get("models")
    if not isinstance(models, dict) or not models:
        raise ModelRegistryError("Model registry has no models")
    distribution_ids: set[str] = set()
    for model_id, model in models.items():
        if not isinstance(model_id, str) or not isinstance(model, dict):
            raise ModelRegistryError("Model registry contains an invalid model entry")
        runtime = model.get("runtime")
        if not isinstance(runtime, dict):
            raise ModelRegistryError(f"Model {model_id} has invalid runtime metadata")
        voice_mode = runtime.get("voice_mode", "static")
        _voice_enroller_specs(runtime, model_id)
        if voice_mode not in ("static", "reference"):
            raise ModelRegistryError(f"Model {model_id} has unknown voice mode: {voice_mode!r}")
        voices = runtime.get("voices")
        if voice_mode == "static":
            if not isinstance(voices, list) or not voices:
                raise ModelRegistryError(f"Model {model_id} has an invalid voice roster")
            if any(not isinstance(voice, str) or not voice for voice in voices):
                raise ModelRegistryError(f"Model {model_id} has an invalid voice roster")
            if len(voices) != len(set(voices)):
                raise ModelRegistryError(f"Model {model_id} has an invalid voice roster")
            if runtime.get("default_voice") not in voices:
                raise ModelRegistryError(f"Model {model_id} default voice is not advertised")
        else:
            if voices is not None and not isinstance(voices, list):
                raise ModelRegistryError(f"Model {model_id} has an invalid voice roster")
            if voices is not None and (
                any(not isinstance(voice, str) or not voice for voice in voices)
                or len(voices) != len(set(voices))
            ):
                raise ModelRegistryError(f"Model {model_id} has an invalid voice roster")
            default_voice = runtime.get("default_voice")
            if default_voice is not None and (
                not isinstance(default_voice, str) or default_voice not in (voices or [])
            ):
                raise ModelRegistryError(f"Model {model_id} default voice is not advertised")
        distributions = model.get("distributions")
        if not isinstance(distributions, list):
            raise ModelRegistryError(f"Model {model_id} distributions are invalid")
        if not distributions:
            if model.get("runtime_available", True) is False:
                continue
            raise ModelRegistryError(f"Model {model_id} has no runtime distributions")
        for item in distributions:
            distribution = _distribution(item)
            if distribution.id in distribution_ids:
                raise ModelRegistryError(f"Duplicate distribution id: {distribution.id}")
            distribution_ids.add(distribution.id)
            if not distribution.artifacts:
                raise ModelRegistryError(f"Distribution {distribution.id} has no artifacts")
            if not any(asset.role == "model" for asset in distribution.artifacts):
                raise ModelRegistryError(f"Distribution {distribution.id} has no model artifact")
            if voice_mode == "static" and not any(
                asset.role in {"voice", "voices"} for asset in distribution.artifacts
            ):
                raise ModelRegistryError(f"Distribution {distribution.id} has no voice artifact")


def _distribution(data: Mapping[str, Any]) -> RuntimeDistribution:
    if not isinstance(data, Mapping):
        raise ModelRegistryError("Distribution is not an object")
    required = ("id", "provider", "transport", "runtime_ready", "artifacts")
    if any(not data.get(field) for field in required):
        raise ModelRegistryError("Distribution is missing required fields")
    artifacts_data = data["artifacts"]
    if not isinstance(artifacts_data, list):
        raise ModelRegistryError(f"Distribution {data.get('id')} artifacts are invalid")
    artifacts = tuple(_artifact(item) for item in artifacts_data)
    return RuntimeDistribution(
        id=str(data["id"]),
        provider=str(data["provider"]),
        transport=str(data["transport"]),
        runtime_ready=bool(data["runtime_ready"]),
        artifacts=artifacts,
        repository=str(data["repository"]) if data.get("repository") else None,
        revision=str(data["revision"]) if data.get("revision") else None,
        release_key=str(data["release_key"]) if data.get("release_key") else None,
        release_tag=str(data["release_tag"]) if data.get("release_tag") else None,
        provenance=data.get("provenance"),
    )


def _artifact(data: Mapping[str, Any]) -> RuntimeArtifact:
    if not isinstance(data, Mapping):
        raise ModelRegistryError("Artifact is not an object")
    required = ("id", "role", "format", "url", "local_name", "size", "sha256")
    if any(field not in data for field in required):
        raise ModelRegistryError("Artifact is missing required fields")
    url = str(data["url"])
    if not url.startswith("https://"):
        raise ModelRegistryError(f"Artifact URL is not HTTPS: {url}")
    size = data["size"]
    digest = str(data["sha256"])
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ModelRegistryError(f"Artifact {data['id']} has invalid size")
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ModelRegistryError(f"Artifact {data['id']} has invalid SHA-256")
    return RuntimeArtifact(
        id=str(data["id"]),
        role=str(data["role"]),
        format=str(data["format"]),
        url=url,
        local_name=str(data["local_name"]),
        size=size,
        sha256=digest,
        quality=str(data["quality"]) if data.get("quality") is not None else None,
        component=str(data["component"]) if data.get("component") is not None else None,
        voice=str(data["voice"]) if data.get("voice") is not None else None,
        handling=data.get("handling"),
    )


def select_distribution(
    distributions: tuple[RuntimeDistribution, ...], preference: DownloadPreference = "auto"
) -> RuntimeDistribution:
    if preference not in {"auto", "github", "huggingface", "upstream"}:
        raise ModelRegistryError(f"Unknown download preference: {preference}")
    providers = {
        "github": ("github-release",),
        "huggingface": ("huggingface",),
        "upstream": ("huggingface",),
        "auto": ("github-release", "huggingface"),
    }[preference]
    for provider in providers:
        for distribution in distributions:
            if distribution.runtime_ready and distribution.provider == provider:
                return distribution
    raise ModelRegistryError(f"No runtime distribution matches download preference {preference!r}")


def distribution_source(distribution: RuntimeDistribution) -> str:
    """Return the configured model source for a registry distribution."""
    if distribution.provider == "github-release":
        return "github"
    if distribution.provider == "huggingface":
        return "huggingface"
    raise ModelRegistryError(
        f"Distribution {distribution.id!r} has unsupported provider {distribution.provider!r}"
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifact(path: Path, artifact: RuntimeArtifact) -> None:
    if not path.is_file():
        raise ModelRegistryError(f"Artifact {artifact.id!r} is missing")
    actual_size = path.stat().st_size
    if actual_size != artifact.size:
        raise ArtifactIntegrityError(
            artifact.id,
            reason="Size mismatch",
            expected=artifact.size,
            actual=actual_size,
        )
    digest = _sha256_file(path)
    if digest != artifact.sha256:
        raise ArtifactIntegrityError(
            artifact.id,
            reason="SHA-256 mismatch",
            expected=artifact.sha256,
            actual=digest,
        )


def download_artifact(
    artifact: RuntimeArtifact,
    target: Path,
    *,
    progress_callback: ArtifactByteProgress | None = None,
    phase_callback: ArtifactPhaseProgress | None = None,
) -> Path:
    """Download one artifact and replace the target only after verification."""
    started = time.perf_counter()
    logger.info(
        "artifact.download.start artifact_id=%s role=%s bytes=%d",
        artifact.id,
        artifact.role,
        artifact.size,
    )
    logger.debug("artifact.download.target artifact_id=%s path=%s", artifact.id, target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=target.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        request = urllib.request.Request(artifact.url, headers={"User-Agent": "pykokoro/registry"})
        downloaded = 0
        with (
            urllib.request.urlopen(request, timeout=120) as response,
            temporary.open("wb") as output,
        ):
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                downloaded += len(chunk)
                if progress_callback is not None:
                    progress_callback(artifact, downloaded, artifact.size)
        if phase_callback is not None:
            phase_callback("verify")
        verify_artifact(temporary, artifact)
        temporary.replace(target)
        logger.info(
            "artifact.download.finish artifact_id=%s bytes=%d elapsed_ms=%.3f",
            artifact.id,
            downloaded,
            (time.perf_counter() - started) * 1000.0,
        )
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return target


ModelRegistryClient = RegistryClient


def load_registry(
    *,
    url: str | None = None,
    path: Path | None = None,
    cache_path: Path | None = None,
    offline: bool = False,
    refresh: bool = False,
    allow_cache_fallback: bool = True,
    max_cache_age_s: float | None = DEFAULT_REGISTRY_MAX_AGE_S,
) -> ModelRegistry:
    return RegistryClient(url=url, path=path, cache_path=cache_path).load(
        offline=offline,
        refresh=refresh,
        allow_cache_fallback=allow_cache_fallback,
        max_cache_age_s=max_cache_age_s,
    )
