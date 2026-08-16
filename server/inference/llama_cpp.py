from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..config import Settings
from .base import BackendError, InferenceBackend


class LlamaCppBackend(InferenceBackend):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.process: subprocess.Popen[bytes] | None = None
        self.client = httpx.AsyncClient(
            base_url=settings.backend_url,
            timeout=httpx.Timeout(settings.request_timeout),
        )

    async def start(self) -> None:
        if self.process and self.process.poll() is None:
            return

        if not os.path.exists(self.settings.model_path):
            raise BackendError(
                f"Model file is missing: {self.settings.model_path}",
                status_code=503,
            )

        args = [
            self.settings.llama_server_bin,
            "-m",
            self.settings.model_path,
            "--host",
            self.settings.backend_host,
            "--port",
            str(self.settings.backend_port),
            "-c",
            str(self.settings.context),
            "-n",
            str(self.settings.max_output),
            "--alias",
            self.settings.model_alias,
            "--parallel",
            "1",
            "--jinja",
            "--no-webui",
            "--log-timestamps",
        ]

        self.process = subprocess.Popen(args)
        deadline = time.monotonic() + self.settings.startup_timeout

        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise BackendError(
                    f"llama-server exited with code {self.process.returncode}",
                    status_code=503,
                )
            if await self.ready():
                return
            await asyncio.sleep(0.5)

        await self.stop()
        raise BackendError("llama-server did not become ready before timeout", status_code=503)

    async def stop(self) -> None:
        process = self.process
        self.process = None

        if process and process.poll() is None:
            process.terminate()
            try:
                await asyncio.to_thread(process.wait, timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                await asyncio.to_thread(process.wait, timeout=5)

        await self.client.aclose()

    async def ready(self) -> bool:
        if self.process is None or self.process.poll() is not None:
            return False
        try:
            response = await self.client.get("/health", timeout=2.0)
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    async def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._post_json("/v1/chat/completions", payload)

    async def stream_chat(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        stream_payload = dict(payload)
        stream_payload["stream"] = True
        try:
            async with self.client.stream(
                "POST",
                "/v1/chat/completions",
                json=stream_payload,
            ) as response:
                if response.status_code >= 400:
                    raw = (await response.aread()).decode("utf-8", errors="replace")
                    try:
                        detail: Any = json.loads(raw)
                    except ValueError:
                        detail = raw
                    raise BackendError(
                        f"llama.cpp returned HTTP {response.status_code}: {detail}",
                        status_code=response.status_code,
                    )

                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        yield json.loads(data)
                    except ValueError as exc:
                        raise BackendError(
                            "llama.cpp returned invalid streaming JSON",
                            status_code=502,
                        ) from exc
        except httpx.TimeoutException as exc:
            raise BackendError("Inference request timed out", status_code=504) from exc
        except BackendError:
            raise
        except httpx.HTTPError as exc:
            raise BackendError(f"Inference backend unavailable: {exc}", status_code=502) from exc

    async def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._post_json("/v1/completions", payload)

    async def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self.client.post(path, json=payload)
        except httpx.TimeoutException as exc:
            raise BackendError("Inference request timed out", status_code=504) from exc
        except httpx.HTTPError as exc:
            raise BackendError(f"Inference backend unavailable: {exc}", status_code=502) from exc

        if response.status_code >= 400:
            try:
                detail: Any = response.json()
            except ValueError:
                detail = response.text
            raise BackendError(
                f"llama.cpp returned HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
            )

        try:
            return response.json()
        except ValueError as exc:
            raise BackendError("llama.cpp returned invalid JSON", status_code=502) from exc
