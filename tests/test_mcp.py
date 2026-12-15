import asyncio
import base64
import json
from pathlib import Path
import sys

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import pytest

from mcp_server.client import Endpoint, LOCAL_URL
from mcp_server.server import ComfyService
from mcp_server.workflow import Lora, ROOT

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/x6sAAAAASUVORK5CYII="
)
COLAB = "https://demo.trycloudflare.com"
TOKEN = "unit-test-token"


def node(required, optional=None):
    return {"input": {"required": required, "optional": optional or {}}}


@pytest.fixture
def info():
    dimension = ["INT", {"min": 16, "max": 16384}]
    text = ["STRING"]
    return {
        "UNETLoader": node({
            "unet_name": [["krea2_turbo_fp8_scaled.safetensors", "anima-base-v1.0.safetensors"]],
            "weight_dtype": [["default"]],
        }),
        "CLIPLoader": node({
            "clip_name": [["qwen3vl_4b_fp8_scaled.safetensors", "qwen_3_06b_base.safetensors"]],
            "type": [["krea2", "stable_diffusion"]],
        }, {"device": [["default", "cpu"]]}),
        "VAELoader": node({"vae_name": [["qwen_image_vae.safetensors"]]}),
        "CheckpointLoaderSimple": node({"ckpt_name": [["other_model.safetensors"]]}),
        "UpscaleModelLoader": node({
            "model_name": [["4x_example.pth", "RealESRGAN_x4plus_anime_6B.pth", "4x-UltraSharp.pth"]],
        }),
        "ImageUpscaleWithModel": node({"upscale_model": ["UPSCALE_MODEL"], "image": ["IMAGE"]}),
        "CLIPTextEncode": node({"clip": ["CLIP"], "text": text}),
        "ConditioningZeroOut": node({"conditioning": ["CONDITIONING"]}),
        "EmptyLatentImage": node({"width": dimension, "height": dimension, "batch_size": ["INT"]}),
        "KSampler": node({
            "model": ["MODEL"], "positive": ["CONDITIONING"], "negative": ["CONDITIONING"],
            "latent_image": ["LATENT"], "seed": ["INT"], "steps": ["INT"], "cfg": ["FLOAT"],
            "sampler_name": ["COMBO", {"options": ["euler", "euler_ancestral"]}],
            "scheduler": [["simple"]], "denoise": ["FLOAT"],
        }),
        "VAEDecode": node({"samples": ["LATENT"], "vae": ["VAE"]}),
        "SaveImage": node({"images": ["IMAGE"], "filename_prefix": text}),
        "LoraLoaderModelOnly": node({
            "model": ["MODEL"],
            "lora_name": [[
                "krea2_retroanime.safetensors", "krea2_softwatercolor.safetensors",
                "krea2_style_reference.safetensors", "anima/style.safetensors",
            ]],
            "strength_model": ["FLOAT"],
        }),
        "ModelSamplingFlux": node({
            "model": ["MODEL"], "max_shift": ["FLOAT"], "base_shift": ["FLOAT"],
            "width": dimension, "height": dimension,
        }),
        "LoadImage": node({"image": [["uploaded.png"]]}),
        "LoadImageMask": node({"image": [["uploaded.png"]], "channel": [["red", "alpha"]]}),
        "TextEncodeQwenImageEditPlus": node(
            {"clip": ["CLIP"], "prompt": text},
            {"vae": ["VAE"], "image1": ["IMAGE"], "image2": ["IMAGE"], "image3": ["IMAGE"]},
        ),
        "FluxKontextMultiReferenceLatentMethod": node({
            "conditioning": ["CONDITIONING"], "method": [["index_timestep_zero"]],
        }),
        "CFGGuider": node({
            "model": ["MODEL"], "positive": ["CONDITIONING"], "negative": ["CONDITIONING"], "cfg": ["FLOAT"],
        }),
        "RandomNoise": node({"noise_seed": ["INT"]}),
        "KSamplerSelect": node({"sampler_name": [["euler", "euler_ancestral"]]}),
        "BasicScheduler": node({
            "model": ["MODEL"], "scheduler": [["simple"]], "steps": ["INT"], "denoise": ["FLOAT"],
        }),
        "SamplerCustomAdvanced": node({
            "noise": ["NOISE"], "guider": ["GUIDER"], "sampler": ["SAMPLER"],
            "sigmas": ["SIGMAS"], "latent_image": ["LATENT"],
        }),
        "ConditioningSetMask": node({
            "conditioning": ["CONDITIONING"], "mask": ["MASK"], "strength": ["FLOAT"],
            "set_cond_area": [["default", "mask bounds"]],
        }),
        "ConditioningCombine": node({"conditioning_1": ["CONDITIONING"], "conditioning_2": ["CONDITIONING"]}),
        "ConditioningSetDefaultCombine": node({"cond": ["CONDITIONING"], "cond_DEFAULT": ["CONDITIONING"]}),
        "UltralyticsDetectorProvider": node({
            "model_name": [["bbox/anime_face_v1.4_s.pt", "bbox/anime_hand_v1.0_s.pt"]],
        }),
        "FaceDetailer": node({
            "image": ["IMAGE"], "model": ["MODEL"], "clip": ["CLIP"], "vae": ["VAE"],
            "positive": ["CONDITIONING"], "negative": ["CONDITIONING"], "bbox_detector": ["BBOX_DETECTOR"],
            "guide_size": ["FLOAT"], "guide_size_for": ["BOOLEAN"], "max_size": ["FLOAT"],
            "seed": ["INT"], "steps": ["INT"], "cfg": ["FLOAT"],
            "sampler_name": [["euler", "er_sde"]], "scheduler": [["simple"]], "denoise": ["FLOAT"],
            "feather": ["INT"], "noise_mask": ["BOOLEAN"], "force_inpaint": ["BOOLEAN"],
            "bbox_threshold": ["FLOAT"], "bbox_dilation": ["INT"], "bbox_crop_factor": ["FLOAT"],
            "sam_detection_hint": [["center-1"]], "sam_dilation": ["INT"], "sam_threshold": ["FLOAT"],
            "sam_bbox_expansion": ["INT"], "sam_mask_hint_threshold": ["FLOAT"],
            "sam_mask_hint_use_negative": [["False"]], "drop_size": ["INT"], "wildcard": text, "cycle": ["INT"],
        }),
        "BboxDetectorSEGS": node({
            "bbox_detector": ["BBOX_DETECTOR"], "image": ["IMAGE"], "threshold": ["FLOAT"],
            "dilation": ["INT"], "crop_factor": ["FLOAT"], "drop_size": ["INT"],
        }, {"labels": text}),
        "DetailerForEach": node({
            "image": ["IMAGE"], "segs": ["SEGS"], "model": ["MODEL"], "clip": ["CLIP"], "vae": ["VAE"],
            "positive": ["CONDITIONING"], "negative": ["CONDITIONING"],
            "guide_size": ["FLOAT"], "guide_size_for": ["BOOLEAN"], "max_size": ["FLOAT"],
            "seed": ["INT"], "steps": ["INT"], "cfg": ["FLOAT"],
            "sampler_name": [["euler", "er_sde"]], "scheduler": [["simple"]], "denoise": ["FLOAT"],
            "feather": ["INT"], "noise_mask": ["BOOLEAN"], "force_inpaint": ["BOOLEAN"],
            "wildcard": text, "cycle": ["INT"],
        }),
        "ImageScaleBy": node({"image": ["IMAGE"], "upscale_method": [["lanczos"]], "scale_by": ["FLOAT"]}),
        "UltimateSDUpscaleNoUpscale": node({
            "upscaled_image": ["IMAGE"], "model": ["MODEL"], "positive": ["CONDITIONING"],
            "negative": ["CONDITIONING"], "vae": ["VAE"], "seed": ["INT"], "steps": ["INT"],
            "cfg": ["FLOAT"], "sampler_name": [["euler_ancestral"]], "scheduler": [["simple"]],
            "denoise": ["FLOAT"], "mode_type": [["Linear"]], "tile_width": ["INT"],
            "tile_height": ["INT"], "mask_blur": ["INT"], "tile_padding": ["INT"],
            "seam_fix_mode": [["None"]], "seam_fix_denoise": ["FLOAT"], "seam_fix_mask_blur": ["INT"],
            "seam_fix_width": ["INT"], "seam_fix_padding": ["INT"],
            "force_uniform_tiles": ["BOOLEAN"], "tiled_decode": ["BOOLEAN"], "batch_size": ["INT"],
        }),
        "AnimaV5RandomPrompt": node({
            "nsfw_level": [["sfw", "suggestive"], {"default": "sfw"}], "seed": ["INT"],
            "extra_body": text, "role_pick": ["BOOLEAN"], "scene_pick": ["BOOLEAN"],
            "tag_cap": [["自动"]], "base_prob": ["FLOAT"], "disabled_sections": text, "lock_fields": text,
            "force_role": text, "weights_json": text, "appearance_follow": ["BOOLEAN"], "selected_roles": text,
            "big_breasts": ["BOOLEAN"], "role_works": text, "breast_size": [["不指定"]], "outfit_style": [["随机"]],
            "role_fav_only": ["BOOLEAN"], "hair_follow": ["BOOLEAN"], "hair_len_pick": [["角色标签发型"]],
            "hair_tie_pick": [["角色标签发型"]], "hair_curl_pick": [["角色标签发型"]],
            "hair_acc_pick": [["角色标签发型"]],
        }),
        "AnimaV5PromptCheck": node(
            {"text": text, "level": [["sfw", "suggestive"]]}, {"auto_fix": ["BOOLEAN"]},
        ),
        "PreviewAny": node({"source": ["*"]}),
    }


class FakeComfy:
    def __init__(self, info):
        self.info = info
        self.requests = []
        self.graph = None
        self.polls = 0
        self.never_finishes = False
        self.bad_image = False

    def handle(self, request):
        self.requests.append(request)
        if request.url.host != "127.0.0.1" and request.headers.get("Authorization") != "Bearer " + TOKEN:
            return httpx.Response(401)
        path = request.url.path
        if path == "/system_stats":
            return httpx.Response(200, json={"system": {}, "devices": [{"name": "Mock GPU"}]})
        if path == "/object_info":
            return httpx.Response(200, json=self.info)
        if path == "/upload/image":
            return httpx.Response(200, json={"name": "uploaded.png", "subfolder": "", "type": "input"})
        if path == "/prompt":
            self.graph = json.loads(request.content)["prompt"]
            self.polls = 0
            return httpx.Response(200, json={"prompt_id": "test-job"})
        if path == "/history/test-job":
            self.polls += 1
            if self.polls == 1 or self.never_finishes:
                return httpx.Response(200, json={})
            if "9" in self.graph and self.graph["9"]["class_type"] == "SaveImage":
                outputs = {"9": {"images": [
                    {"filename": "生成的 图.png", "subfolder": "MCP", "type": "output"},
                ]}}
            elif "1" in self.graph:
                outputs = {"2": {"text": ["sunny meadow, grass"]}, "3": {"text": ["checked"]}, "4": {"text": ["sfw"]}}
            else:
                outputs = {
                    "6": {"text": ["blue sky"]}, "7": {"text": ["checked"]},
                    "8": {"text": ["sfw"]}, "9": {"text": ["0"]},
                }
            return httpx.Response(200, json={"test-job": {
                "status": {"completed": True, "status_str": "success"}, "outputs": outputs,
            }})
        if path == "/view":
            assert dict(request.url.params) == {"filename": "生成的 图.png", "subfolder": "MCP", "type": "output"}
            return httpx.Response(
                200, headers={"Content-Type": "image/png"}, content=b"invalid" if self.bad_image else PNG,
            )
        raise AssertionError(f"Unexpected URL: {request.url}")


@pytest.fixture
def api(tmp_path, info):
    backend = FakeComfy(info)
    service = ComfyService(
        tmp_path / "config.json",
        output_dirs={mode: tmp_path / mode for mode in ("local", "colab")},
        transport=httpx.MockTransport(backend.handle), interval=0,
    )
    return service, backend


def generate(service, **kwargs):
    args = dict(
        prompt="a mountain in spring", negative_prompt=None, engine="krea2", width=None, height=None,
        steps=None, cfg=None, seed=123, loras=[], save_dir=None, upscale_by=None,
    )
    return asyncio.run(service.generate(**(args | kwargs)))


def test_switch_auth_and_failed_change_is_atomic(api):
    service, backend = api
    assert service.endpoint().url == LOCAL_URL
    result = asyncio.run(service.set_endpoint("colab", COLAB + "/", TOKEN))
    assert result == {"mode": "colab", "url": COLAB, "devices": ["Mock GPU"]}
    assert service.endpoint().token == TOKEN
    saved = service.config_path.read_bytes()
    with pytest.raises(RuntimeError, match="鉴权"):
        asyncio.run(service.set_endpoint("colab", "https://other.trycloudflare.com", "wrong"))
    assert service.config_path.read_bytes() == saved
    assert TOKEN not in str(result)
    asyncio.run(service.set_endpoint("local", None, None))
    assert json.loads(service.config_path.read_text()) == {"mode": "local", "url": LOCAL_URL}
    assert [request.headers.get("Authorization") for request in backend.requests] == [
        "Bearer " + TOKEN, "Bearer wrong", None,
    ]


@pytest.mark.parametrize("url", ["http://host", "https://host/path", "https://host?q=1", "https://user@host"])
def test_bad_colab_urls(url):
    with pytest.raises(ValueError, match="HTTPS"):
        Endpoint.from_args("colab", url, TOKEN)


@pytest.mark.parametrize("port", [1, 8188, 18188, 65535])
def test_loopback_port_is_verified_and_persisted(api, port):
    service, backend = api
    url = f"http://127.0.0.1:{port}"
    result = asyncio.run(service.set_endpoint("local", url + "/", None))
    assert result["url"] == service.endpoint().url == url
    assert backend.requests[-1].url.port == port
    assert "Authorization" not in backend.requests[-1].headers


@pytest.mark.parametrize("url", [
    "http://127.0.0.1", "http://127.0.0.1:0", "http://127.0.0.1:65536", "http://127.0.0.1:-1",
    "http://127.0.0.1:１２３", "http://127.0.0.1:18188/api", "http://127.0.0.1:18188?x=1",
    "http://127.0.0.1:18188#", "http://localhost:18188", "http://127.0.0.2:18188",
    "http://127.0.0.1:18188@elsewhere.test", "https://127.0.0.1:18188",
])
def test_local_endpoint_requires_an_explicit_loopback_port(url):
    with pytest.raises(ValueError, match="127.0.0.1"):
        Endpoint.from_args("local", url)


def test_local_endpoint_rejects_bearer_token():
    with pytest.raises(ValueError, match="Token"):
        Endpoint.from_args("local", "http://127.0.0.1:18188", TOKEN)


@pytest.mark.parametrize(("style", "anchor"), [
    ("anime_modern", "modern anime illustration, crisp clean lineart"),
    ("anime_retro", "purple retro anime style, 90s anime cel shading"),
    ("dnd_official", "Wizards of the Coast D&D 5e rulebook illustration"),
    ("fvtt_map", "camera pointing exactly 90 degrees down, floor-plan view, zero perspective"),
    ("dnd_item", "clean isolated item on dark velvet or aged parchment"),
])
def test_styles_are_applied_to_positive_prompt(api, style, anchor):
    service, backend = api
    prompt = "A mountain shrine"
    result = generate(service, style=style, prompt=prompt, negative_prompt="blur")
    positive = backend.graph["4"]["inputs"]["text"]
    assert anchor in positive and positive.endswith(", " + prompt)
    assert backend.graph["5"]["inputs"]["text"] == "blur"
    assert result["style"] == style and result["prompt"] == positive
    assert result["loras"] == []


def test_style_without_preset_keeps_original_prompt(api):
    service, backend = api
    result = generate(service, engine="anima", prompt=" A mountain shrine. ", style=None)
    assert backend.graph["4"]["inputs"]["text"] == result["prompt"] == " A mountain shrine. "
    assert "style" not in result


def test_anima_style_uses_same_presets_and_rejects_unknown_style(api):
    service, backend = api
    result = generate(service, engine="anima", style="anime_modern")
    assert result["prompt"].startswith("modern anime illustration")
    request_count = len(backend.requests)
    with pytest.raises(ValueError, match="画风预设"):
        generate(service, style="unknown")
    assert len(backend.requests) == request_count


def test_list_models_samplers_and_wardrobe(api):
    service, _ = api
    result = asyncio.run(service.list_resources())
    assert result["mode"] == "local"
    assert result["diffusion_models"] == ["krea2_turbo_fp8_scaled.safetensors", "anima-base-v1.0.safetensors"]
    assert result["loras"][-1] == "anima/style.safetensors"
    assert result["samplers"] == ["euler", "euler_ancestral"]
    assert result["wardrobe"]["AnimaV5PromptCheck"] is True
    assert result["wardrobe"]["level_choices"] == ["sfw", "suggestive"]


def test_default_krea2_and_original_png(api):
    service, backend = api
    result = generate(service)
    graph = backend.graph
    assert graph["2"]["inputs"]["type"] == "krea2"
    assert graph["6"]["inputs"] == {"width": 1024, "height": 1024, "batch_size": 1}
    assert graph["7"]["inputs"] == {
        "model": ["1", 0], "positive": ["4", 0], "negative": ["12", 0], "latent_image": ["6", 0],
        "seed": 123, "steps": 8, "cfg": 1, "sampler_name": "euler", "scheduler": "simple", "denoise": 1,
    }
    assert {"5", "10", "11"}.isdisjoint(graph)
    assert result["engine"] == "krea2"
    assert (result["output_width"], result["output_height"]) == (1, 1)
    saved = Path(result["image_path"])
    assert saved.parent == service.output_dirs["local"]
    assert saved.read_bytes() == PNG
    assert [request.url.path for request in backend.requests] == [
        "/object_info", "/prompt", "/history/test-job", "/history/test-job", "/view",
    ]
    assert all("Authorization" not in request.headers for request in backend.requests)


def test_krea2_portrait_two_loras_and_colab_auth(api):
    service, backend = api
    asyncio.run(service.set_endpoint("colab", COLAB, TOKEN))
    loras = [
        Lora(name="krea2_retroanime.safetensors", strength=0.65),
        Lora(name="krea2_softwatercolor.safetensors", strength=0.4),
    ]
    result = generate(service, width=832, height=1216, steps=10, cfg=2, negative_prompt="blur", loras=loras)
    graph = backend.graph
    assert graph["10"]["inputs"] == {"model": ["1", 0], "lora_name": loras[0].name, "strength_model": 0.65}
    assert graph["11"]["inputs"] == {"model": ["10", 0], "lora_name": loras[1].name, "strength_model": 0.4}
    assert graph["7"]["inputs"]["model"] == ["11", 0]
    assert graph["7"]["inputs"]["negative"] == ["5", 0]
    assert graph["5"]["inputs"]["text"] == "blur"
    assert "12" not in graph
    assert (result["width"], result["height"], result["steps"], result["cfg"]) == (832, 1216, 10, 2)
    assert Path(result["image_path"]).parent == service.output_dirs["colab"]
    assert all(request.headers["Authorization"] == "Bearer " + TOKEN for request in backend.requests)


@pytest.mark.parametrize("scale", [None, 1.5])
def test_anima_defaults_lora_optional_upscale_and_save_dir(api, tmp_path, scale):
    service, backend = api
    output = tmp_path / "custom"
    result = generate(
        service, engine="anima", negative_prompt="blur", loras=[Lora(name="anima/style.safetensors")],
        upscale_by=scale, save_dir=str(output),
    )
    graph = backend.graph
    assert graph["1"]["inputs"]["unet_name"] == "anima-base-v1.0.safetensors"
    assert graph["2"]["inputs"]["type"] == "stable_diffusion"
    assert graph["5"]["inputs"]["text"] == "blur"
    assert graph["7"]["inputs"]["model"] == ["10", 0]
    assert "11" not in graph
    assert (result["width"], result["height"], result["steps"], result["cfg"]) == (768, 1024, 30, 5)
    assert result["sampler_name"] == "euler_ancestral"
    if scale:
        assert graph["12"]["inputs"]["scale_by"] == 1.5
        assert graph["13"]["inputs"]["model"] == ["10", 0]
        assert graph["13"]["inputs"]["seed"] == 123
        assert graph["9"]["inputs"]["images"] == ["13", 0]
    else:
        assert {"12", "13"}.isdisjoint(graph)
        assert graph["9"]["inputs"]["images"] == ["8", 0]
    assert Path(result["image_path"]).read_bytes() == PNG
    assert Path(result["image_path"]).parent == output


@pytest.mark.parametrize("change, args, message", [
    ("unet", {}, "UNETLoader.unet_name"),
    ("clip_type", {}, "CLIPLoader.type"),
    ("node", {}, "缺少节点 VAEDecode"),
    ("lora", {"loras": [Lora(name="unavailable.safetensors")]}, "lora_name"),
    ("upscale_node", {"engine": "anima", "upscale_by": 1.5}, "缺少节点 UltimateSDUpscaleNoUpscale"),
])
def test_object_info_rejects_before_queue(api, change, args, message):
    service, backend = api
    if change == "unet":
        backend.info["UNETLoader"]["input"]["required"]["unet_name"] = [[]]
    elif change == "clip_type":
        backend.info["CLIPLoader"]["input"]["required"]["type"] = [["stable_diffusion"]]
    elif change == "node":
        del backend.info["VAEDecode"]
    elif change == "upscale_node":
        del backend.info["UltimateSDUpscaleNoUpscale"]
    with pytest.raises(ValueError, match=message):
        generate(service, **args)
    assert [request.url.path for request in backend.requests] == ["/object_info"]


def test_wardrobe_random_and_check_run_independently(api):
    service, backend = api
    generated = asyncio.run(service.wardrobe("generate", "sunny meadow", "sfw", 19, False))
    assert generated == {"text": "sunny meadow, grass", "level": "sfw", "report": "checked", "wardrobe_seed": 19}
    assert set(backend.graph) == {"1", "2", "3", "4"}
    inputs = backend.graph["1"]["inputs"]
    assert (inputs["nsfw_level"], inputs["seed"], inputs["extra_body"]) == ("sfw", 19, "sunny meadow")
    assert inputs["role_pick"] is True
    assert inputs["scene_pick"] is True
    checked = asyncio.run(service.wardrobe("check", "blue sky", "sfw", None, True))
    assert checked == {
        "text": "blue sky", "level": "sfw", "report": "checked", "wardrobe_seed": None, "detected_level": 0,
    }
    assert set(backend.graph) == {"5", "6", "7", "8", "9"}
    assert backend.graph["5"]["inputs"]["auto_fix"] is True


def test_failed_download_leaves_no_partial_file(api):
    service, backend = api
    backend.bad_image = True
    with pytest.raises(RuntimeError, match="PNG 无效"):
        generate(service)
    assert list(service.output_dirs["local"].iterdir()) == []


def test_queue_timeout_does_not_resubmit(api):
    service, backend = api
    backend.never_finishes = True
    service.timeout = 0.02
    service.interval = 0.003
    with pytest.raises(RuntimeError, match="任务 test-job 超时"):
        generate(service)
    assert sum(request.method == "POST" for request in backend.requests) == 1


def test_stdio_initialize_and_list_tools(tmp_path):
    async def check():
        parameters = StdioServerParameters(
            command=sys.executable, args=[str(ROOT / "mcp_server" / "server.py")], cwd=str(tmp_path),
        )
        async with asyncio.timeout(15):
            async with stdio_client(parameters) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = {tool.name: tool for tool in (await session.list_tools()).tools}
                    assert set(tools) == {
                        "comfy_generate_image", "comfy_list_resources", "comfy_set_endpoint", "comfy_wardrobe_prompt",
                    }
                    assert tools["comfy_generate_image"].inputSchema["properties"]["engine"]["default"] == "krea2"
                    style = tools["comfy_generate_image"].inputSchema["properties"]["style"]
                    assert style["default"] is None
                    assert set(style["anyOf"][0]["enum"]) == {
                        "anime_modern", "anime_cel", "anime_retro", "dnd_official", "fvtt_map", "dnd_item",
                    }
                    invalid = await session.call_tool(
                        "comfy_set_endpoint", {"mode": "colab", "url": "http://invalid.test", "token": "test"},
                    )
                    assert invalid.isError

    asyncio.run(check())


def test_krea2_pixel_upscale_and_style_ref_and_regions(api, tmp_path):
    service, backend = api
    ref_file = tmp_path / "ref.png"
    mask_file = tmp_path / "mask.png"
    ref_file.write_bytes(PNG)
    mask_file.write_bytes(PNG)

    res_up = generate(service, style="dnd_official", upscale_by=1.5)
    assert res_up["upscale"] == {"mode": "pixel", "model_name": "4x-UltraSharp.pth", "scale_by": 0.375}
    assert backend.graph["9"]["inputs"]["images"] == ["15", 0]

    from mcp_server.workflow import Region
    res_ref = generate(
        service,
        style="dnd_official",
        reference_images=[str(ref_file)],
        regions=[Region(prompt="blue ice orb", mask_image=str(mask_file), strength=1.0)],
        detail_face=True,
        detail_hand=True,
    )
    assert res_ref["reference_images"] == ["uploaded.png"]
    assert backend.graph["10"]["inputs"]["lora_name"] == "krea2_style_reference.safetensors"
    assert backend.graph["20"]["inputs"]["image"] == "uploaded.png"
    assert backend.graph["23"]["inputs"]["positive"] == ["103", 0]
    assert backend.graph["9"]["inputs"]["images"] == ["204", 0]


def test_anima_upscale_decoupled_cfg_and_painterly_preset(api):
    service, backend = api
    res = generate(service, engine="anima", cfg=5, upscale_by=1.5, upscale_preset="painterly")
    assert res["cfg"] == 5
    assert res["upscale"]["cfg"] == 4.0
    assert res["upscale"]["denoise"] == 0.12
    assert res["upscale"]["tile_padding"] == 128
    assert backend.graph["13"]["inputs"]["seam_fix_denoise"] == 0.08


def test_wardrobe_role_and_scene_pick_flags(api):
    service, backend = api
    asyncio.run(service.wardrobe("generate", "warm light", "sfw", 42, False, role_pick=False, scene_pick=False))
    assert backend.graph["1"]["inputs"]["role_pick"] is False
    assert backend.graph["1"]["inputs"]["scene_pick"] is False
