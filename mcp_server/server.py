"""Launch with the project Python and this file as its only argument."""

import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Literal
from uuid import uuid4

from mcp.server.fastmcp import FastMCP

if __package__ in (None, ""):
    # MCP hosts can start this script from any working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp_server.client import ComfyClient, Endpoint, OUTPUT_DIRS
from mcp_server.workflow import (
    Lora, ROOT, Region, Style, UpscalePreset, image_graph, resources, validate_graph, wardrobe_graph,
)

mcp = FastMCP("colab-comfyui")


class ComfyService:
    def __init__(self, config_path, output_dirs=None, transport=None, interval=1.5, timeout=900):
        self.config_path = config_path
        self.output_dirs = OUTPUT_DIRS if output_dirs is None else output_dirs
        self.transport = transport
        self.interval = interval
        self.timeout = timeout

    def endpoint(self):
        try:
            config = json.loads(self.config_path.read_text(encoding="utf-8"))
            return Endpoint.from_args(config["mode"], config.get("url"), config.get("token"))
        except FileNotFoundError:
            return Endpoint()
        except (ValueError, KeyError, TypeError, AttributeError):
            raise RuntimeError("项目 config.json 无效。请重新调用 comfy_set_endpoint。") from None

    def client(self, endpoint=None):
        return ComfyClient(self.endpoint() if endpoint is None else endpoint, self.transport)

    async def set_endpoint(self, mode, url, token):
        endpoint = Endpoint.from_args(mode, url, token)
        client = self.client(endpoint)
        async with client.http:
            stats = await client.get_json("/system_stats")
            if not isinstance(stats.get("system"), dict) or not isinstance(stats.get("devices"), list):
                raise RuntimeError("/system_stats 的响应不是预期的 ComfyUI 系统信息。")
        self.save_endpoint(endpoint)
        return {
            "mode": endpoint.mode, "url": endpoint.url,
            "devices": [device.get("name") for device in stats["devices"] if isinstance(device, dict)],
        }

    def save_endpoint(self, endpoint):
        payload = {"mode": endpoint.mode, "url": endpoint.url}
        if endpoint.token:
            payload["token"] = endpoint.token
        temp = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.config_path.parent, prefix=".config-", suffix=".tmp",
                mode="w", encoding="utf-8", delete=False,
            ) as handle:
                temp = Path(handle.name)
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            os.replace(temp, self.config_path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    async def list_resources(self):
        endpoint = self.endpoint()
        client = self.client(endpoint)
        async with client.http:
            found = resources(await client.get_json("/object_info"))
        return {"mode": endpoint.mode, **found}

    async def wardrobe(self, action, text, level, seed, auto_fix, role_pick=None, scene_pick=None):
        client = self.client()
        async with client.http:
            info = await client.get_json("/object_info")
            graph, outputs, seed = wardrobe_graph(action, text, level, seed, auto_fix, role_pick, scene_pick)
            validate_graph(graph, info)
            job, history = await client.run_graph(graph, timeout=min(self.timeout, 120), interval=self.interval)
        try:
            rendered, report, selected_level = (history[node]["text"][0] for node in outputs[:3])
            if not all(isinstance(value, str) for value in (rendered, report, selected_level)):
                raise TypeError
            result = {"text": rendered, "level": selected_level, "report": report, "wardrobe_seed": seed}
            if action == "check":
                result["detected_level"] = int(history[outputs[3]]["text"][0])
            return result
        except (IndexError, KeyError, TypeError, ValueError):
            raise RuntimeError(f"Wardrobe 任务 {job} 缺少 PreviewAny 文本结果。") from None

    async def generate(
        self, prompt, negative_prompt, engine, width, height, steps, cfg, seed, loras, save_dir, upscale_by,
        style: Style | None = None,
        sampler_name: str | None = None,
        scheduler: str | None = None,
        upscale_preset: UpscalePreset | None = None,
        upscale_model: str | None = None,
        upscale_steps: int | None = None,
        upscale_cfg: float | None = None,
        upscale_denoise: float | None = None,
        upscale_tile: int | None = None,
        upscale_padding: int | None = None,
        reference_images: list[str] | None = None,
        regions: list[Region] | None = None,
        detail_face: bool = False,
        detail_hand: bool = False,
    ):
        endpoint = self.endpoint()
        directory = Path(save_dir).expanduser().resolve() if save_dir else self.output_dirs[endpoint.mode].resolve()
        unique = uuid4().hex
        client = self.client(endpoint)
        async with client.http:
            uploaded_refs = None
            if reference_images:
                uploaded_refs = [await client.upload_image(path) for path in reference_images]
            resolved_regions = None
            if regions:
                resolved_regions = [
                    Region(prompt=r.prompt, mask_image=await client.upload_image(r.mask_image), strength=r.strength)
                    for r in regions
                ]
            graph, actual = image_graph(
                prompt, negative_prompt, engine, width, height, steps, cfg, seed, loras, upscale_by, style,
                sampler_name=sampler_name, scheduler=scheduler, upscale_preset=upscale_preset,
                upscale_model=upscale_model, upscale_steps=upscale_steps, upscale_cfg=upscale_cfg,
                upscale_denoise=upscale_denoise, upscale_tile=upscale_tile, upscale_padding=upscale_padding,
                reference_images=uploaded_refs, regions=resolved_regions,
                detail_face=detail_face, detail_hand=detail_hand,
            )
            graph["9"]["inputs"]["filename_prefix"] = f"MCP/{engine}-{unique}"
            validate_graph(graph, await client.get_json("/object_info"))
            job, outputs = await client.run_graph(graph, timeout=self.timeout, interval=self.interval)
            images = outputs.get("9", {}).get("images", [])
            if len(images) != 1 or not isinstance(images[0], dict):
                raise RuntimeError(f"ComfyUI 任务 {job} 未返回唯一的 SaveImage 原图。")
            destination = directory / f"{engine}-{actual['seed']}-{unique}.png"
            output_width, output_height = await client.save_image(images[0], destination)
        return {
            "image_path": str(destination), "prompt_id": job, "mode": endpoint.mode,
            "output_width": output_width, "output_height": output_height, **actual,
        }


service = ComfyService(Path(os.environ.get("COMFYUI_CONFIG", ROOT / "config.json")))


@mcp.tool()
async def comfy_set_endpoint(
    mode: Literal["local", "colab"], url: str | None = None, token: str | None = None,
) -> dict:
    """切换当前 ComfyUI。colab 需要 HTTPS 根 URL 和原始 Token，local 接受 127.0.0.1 的 HTTP 端口，默认 8188。"""
    return await service.set_endpoint(mode, url, token)


@mcp.tool()
async def comfy_list_resources() -> dict:
    """列出当前实例的扩散模型、编码器、VAE、LoRA、采样器、调度器和 Wardrobe 可用性。"""
    return await service.list_resources()


@mcp.tool()
async def comfy_wardrobe_prompt(
    action: Literal["generate", "check"] = "generate",
    text: str | None = None,
    level: str = "sfw",
    seed: int | None = None,
    auto_fix: bool = False,
    role_pick: bool | None = None,
    scene_pick: bool | None = None,
) -> dict:
    """生成或检查二次元提示词。generate 可用 role_pick/scene_pick 控制是否随机抽角与抽景，seed 可复现。"""
    return await service.wardrobe(action, text, level, seed, auto_fix, role_pick, scene_pick)


@mcp.tool()
async def comfy_generate_image(
    prompt: str,
    negative_prompt: str | None = None,
    engine: Literal["krea2", "anima"] = "krea2",
    width: int | None = None,
    height: int | None = None,
    steps: int | None = None,
    cfg: float | None = None,
    seed: int | None = None,
    loras: list[Lora] | None = None,
    save_dir: str | None = None,
    upscale_by: float | None = None,
    style: Style | None = None,
    sampler_name: str | None = None,
    scheduler: str | None = None,
    upscale_preset: UpscalePreset | None = None,
    upscale_model: str | None = None,
    upscale_steps: int | None = None,
    upscale_cfg: float | None = None,
    upscale_denoise: float | None = None,
    upscale_tile: int | None = None,
    upscale_padding: int | None = None,
    reference_images: list[str] | None = None,
    regions: list[Region] | None = None,
    detail_face: bool = False,
    detail_hand: bool = False,
) -> dict:
    """按工作流出图并保存 PNG。支持 Krea2 参考图锁画风、Core 分区遮罩防串色、Face/Hand Detailer 及分画风高清放大。"""
    return await service.generate(
        prompt, negative_prompt, engine, width, height, steps, cfg, seed, loras or [], save_dir, upscale_by,
        style=style, sampler_name=sampler_name, scheduler=scheduler, upscale_preset=upscale_preset,
        upscale_model=upscale_model, upscale_steps=upscale_steps, upscale_cfg=upscale_cfg,
        upscale_denoise=upscale_denoise, upscale_tile=upscale_tile, upscale_padding=upscale_padding,
        reference_images=reference_images, regions=regions, detail_face=detail_face, detail_hand=detail_hand,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
