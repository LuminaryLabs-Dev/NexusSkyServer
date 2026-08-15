from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    value = default if raw is None else int(raw)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _float_env(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    value = default if raw is None else float(raw)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


@dataclass(frozen=True, slots=True)
class Settings:
    service_name: str = "NexusSkyServer"
    model_repo: str = "LiquidAI/LFM2.5-350M-GGUF"
    model_file: str = "LFM2.5-350M-Q4_K_M.gguf"
    model_alias: str = "lfm-350m"
    model_dir: str = "/tmp/nexus-models"
    context: int = 4096
    max_output: int = 512
    temperature: float = 0.1
    top_k: int = 50
    api_key: str = ""
    cors_origins: tuple[str, ...] = ("*",)
    llama_server_bin: str = "/app/llama-server"
    backend_host: str = "127.0.0.1"
    backend_port: int = 8081
    startup_timeout: int = 180
    request_timeout: int = 300
    parallel: int = 1

    @property
    def model_path(self) -> str:
        return str(Path(self.model_dir) / self.model_file)

    @property
    def backend_url(self) -> str:
        return f"http://{self.backend_host}:{self.backend_port}"

    @classmethod
    def from_env(cls) -> "Settings":
        origins = tuple(
            origin.strip()
            for origin in os.getenv("NEXUS_CORS_ORIGINS", "*").split(",")
            if origin.strip()
        )
        return cls(
            service_name=os.getenv("NEXUS_SERVICE_NAME", "NexusSkyServer"),
            model_repo=os.getenv("NEXUS_MODEL", "LiquidAI/LFM2.5-350M-GGUF"),
            model_file=os.getenv("NEXUS_MODEL_FILE", "LFM2.5-350M-Q4_K_M.gguf"),
            model_alias=os.getenv("NEXUS_MODEL_ALIAS", "lfm-350m"),
            model_dir=os.getenv("NEXUS_MODEL_DIR", "/tmp/nexus-models"),
            context=_int_env("NEXUS_CONTEXT", 4096),
            max_output=_int_env("NEXUS_MAX_OUTPUT", 512),
            temperature=_float_env("NEXUS_TEMPERATURE", 0.1),
            top_k=_int_env("NEXUS_TOP_K", 50, minimum=0),
            api_key=os.getenv("NEXUS_API_KEY", "").strip(),
            cors_origins=origins or ("*",),
            llama_server_bin=os.getenv("LLAMA_SERVER_BIN", "/app/llama-server"),
            backend_host=os.getenv("NEXUS_BACKEND_HOST", "127.0.0.1"),
            backend_port=_int_env("NEXUS_BACKEND_PORT", 8081),
            startup_timeout=_int_env("NEXUS_STARTUP_TIMEOUT", 180),
            request_timeout=_int_env("NEXUS_REQUEST_TIMEOUT", 300),
            parallel=_int_env("NEXUS_PARALLEL", 1),
        )
