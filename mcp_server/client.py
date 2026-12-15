"""Endpoint persistence and the small subset of the ComfyUI HTTP API we use."""

import asyncio
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

LOCAL_URL = "http://127.0.0.1:8188"
OUTPUT_ROOT = Path(os.environ.get("COMFYUI_OUTPUT_DIR", os.path.join(os.getcwd(), "output")))
OUTPUT_DIRS = {"colab": OUTPUT_ROOT / "colab", "local": OUTPUT_ROOT / "local"}
PNG_HEADER = b"\x89PNG\r\n\x1a\n"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
PROMPT_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")


@dataclass(frozen=True)
class Endpoint:
    mode: str = "local"
    url: str = LOCAL_URL
    token: str | None = field(default=None, repr=False)

    @classmethod
    def from_args(cls, mode, url=None, token=None):
        if mode == "local":
            url = LOCAL_URL if url is None else url
            match = re.fullmatch(r"http://127\.0\.0\.1:([0-9]{1,5})/?", url)
            if token is not None or not match or not 1 <= int(match[1]) <= 65535:
                raise ValueError("本地模式只接受 http://127.0.0.1:<port> 根地址，无需 Token。")
            return cls(mode, f"http://127.0.0.1:{int(match[1])}")
        if mode != "colab" or not url or not token:
            raise ValueError("Colab 模式需要 HTTPS URL 和 Bearer Token。")
        try:
            parts = urlsplit(url)
            valid = (
                parts.scheme == "https" and parts.hostname and parts.username is None
                and parts.path in ("", "/") and not parts.query and not parts.fragment
                and parts.port in (None, 443) and re.fullmatch(r"https://[A-Za-z0-9.-]+(?::443)?/?", url)
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("Colab URL 须为 HTTPS 根地址，例如 https://example.trycloudflare.com。")
        if not re.fullmatch(r"[\x21-\x7e]{1,512}", token):
            raise ValueError("Token 须为不含空格的可见 ASCII 字符串，请勿带 Bearer 前缀。")
        return cls(mode, url.rstrip("/"), token)


class ComfyClient:
    def __init__(self, endpoint, transport=None):
        headers = {"Authorization": f"Bearer {endpoint.token}"} if endpoint.token else {}
        self.http = httpx.AsyncClient(
            base_url=endpoint.url, headers=headers, timeout=30,
            follow_redirects=False, trust_env=endpoint.mode == "colab", transport=transport,
        )

    @staticmethod
    def check_status(response):
        if response.status_code in (401, 403):
            raise RuntimeError("ComfyUI 拒绝鉴权。请用当前 Colab 会话的 URL 和 Token 重新绑定。")
        if not response.is_success:
            raise RuntimeError(f"ComfyUI {response.request.url.path} 返回 HTTP {response.status_code}。")

    async def get_json(self, path):
        return await self.request_json("GET", path)

    async def request_json(self, method, path, **kwargs):
        try:
            response = await self.http.request(method, path, **kwargs)
        except httpx.RequestError as exc:
            raise RuntimeError(f"无法请求 ComfyUI {path}（{type(exc).__name__}）。") from None
        self.check_status(response)
        try:
            data = response.json()
        except ValueError:
            raise RuntimeError(f"ComfyUI {path} 未返回有效 JSON。") from None
        if not isinstance(data, dict):
            raise RuntimeError(f"ComfyUI {path} 返回了意外的数据格式。")
        return data

    async def upload_image(self, path):
        file_path = Path(path).expanduser().resolve()
        if not file_path.is_file():
            raise ValueError(f"找不到本地参考图片：{file_path}")
        data = file_path.read_bytes()
        if not data or len(data) > MAX_UPLOAD_BYTES:
            raise ValueError(f"参考图片大小须在 1 B–10 MiB 之间：{file_path.name}")
        if data.startswith(PNG_HEADER):
            mime = "image/png"
        elif data.startswith(b"\xff\xd8\xff"):
            mime = "image/jpeg"
        elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            mime = "image/webp"
        else:
            raise ValueError(f"仅支持 PNG/JPEG/WEBP 图片上传：{file_path.name}")
        reply = await self.request_json(
            "POST", "/upload/image",
            files={"image": (file_path.name, data, mime)},
            data={"overwrite": "true"},
        )
        name = reply.get("name")
        if not isinstance(name, str) or not name:
            raise RuntimeError("ComfyUI /upload/image 未返回有效文件名。")
        subfolder = reply.get("subfolder") or ""
        return f"{subfolder}/{name}" if subfolder else name

    async def run_graph(self, graph, *, timeout, interval):
        reply = await self.request_json("POST", "/prompt", json={"prompt": graph, "client_id": str(uuid4())})
        job = reply.get("prompt_id")
        if not isinstance(job, str) or not PROMPT_ID.fullmatch(job):
            raise RuntimeError("ComfyUI 未返回有效的 prompt_id。")
        try:
            async with asyncio.timeout(timeout):
                while True:
                    item = (await self.get_json(f"/history/{job}")).get(job)
                    if item:
                        status = item.get("status") or {}
                        if status.get("status_str") in ("error", "interrupted"):
                            raise RuntimeError(f"ComfyUI 执行失败，任务 {job}。请检查运行日志。")
                        if status.get("status_str") == "success" or status.get("completed") is True:
                            return job, item.get("outputs", {})
                    await asyncio.sleep(interval)
        except TimeoutError:
            raise RuntimeError(f"等待 ComfyUI 任务 {job} 超时（{timeout:g} 秒），任务可能仍在队列中。") from None

    async def save_image(self, image, destination):
        if image.get("type") != "output" or not isinstance(image.get("filename"), str):
            raise RuntimeError("ComfyUI 未返回 SaveImage 原图描述。")
        params = {"filename": image["filename"], "subfolder": image.get("subfolder", ""), "type": "output"}
        temp = None
        try:
            async with self.http.stream("GET", "/view", params=params) as response:
                self.check_status(response)
                if response.headers.get("content-type", "").split(";")[0].strip().lower() != "image/png":
                    raise RuntimeError("ComfyUI /view 未返回 PNG 原图。")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as handle:
                    temp = Path(handle.name)
                    async for chunk in response.aiter_bytes():
                        handle.write(chunk)
                with temp.open("rb") as handle:
                    header = handle.read(24)
                if len(header) != 24 or header[:16] != PNG_HEADER + b"\x00\x00\x00\rIHDR":
                    raise RuntimeError("ComfyUI 返回的 PNG 无效。")
                width, height = (int.from_bytes(header[offset:offset + 4], "big") for offset in (16, 20))
                if not width or not height:
                    raise RuntimeError("ComfyUI 返回的 PNG 尺寸无效。")
                os.replace(temp, destination)
                return width, height
        except httpx.RequestError as exc:
            raise RuntimeError(f"无法下载 ComfyUI 原图（{type(exc).__name__}）。") from None
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
