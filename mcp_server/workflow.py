"""Build a submitted graph from a local template and a small set of parameters."""

import json
from pathlib import Path
from secrets import randbits
from typing import Literal

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = {
    "krea2": "krea2_turbo_t2i.json",
    "krea2_style_ref": "krea2_style_ref.json",
    "anima": "anima_t2i.json",
}
WARDROBE_NODES = ("AnimaV5RandomPrompt", "AnimaV5PromptCheck")
MAX_SEED = (1 << 64) - 1
Style = Literal["anime_modern", "anime_cel", "anime_retro", "dnd_official", "fvtt_map", "dnd_item"]
UpscalePreset = Literal["anime", "painterly"]

STYLE_ANCHORS: dict[Style, str] = {
    "anime_modern": (
        "modern anime illustration, crisp clean lineart, cel shading, soft luminous shading, "
        "vibrant colors, dynamic angle, rim light"
    ),
    "anime_cel": (
        "modern 2D anime cel illustration, crisp clean ink lineart, flat color blocks, "
        "hard-edged cel shadows, vibrant colors"
    ),
    "anime_retro": "purple retro anime style, 90s anime cel shading",
    "dnd_official": (
        "Painterly fantasy realism in the tradition of Wizards of the Coast D&D 5e rulebook illustration "
        "and Magic: The Gathering card art, hand-painted oils with visible broken strokes, earth pigments, "
        "deep chiaroscuro, broad matte cheek planes, muted ochre and cool umber"
    ),
    "fvtt_map": (
        "strictly orthogonal top-down 2D VTT battlemap, gridless, camera pointing exactly 90 degrees down, "
        "floor-plan view, zero perspective, no horizon, clear walkable routes, no text"
    ),
    "dnd_item": (
        "realistic oil-painted magic item plate for a fifth-edition fantasy sourcebook, clean isolated item "
        "on dark velvet or aged parchment, tactile paint handling, no hand, no lettering"
    ),
}

USDU_PRESETS: dict[UpscalePreset, dict] = {
    "anime": {
        "steps": 18, "cfg": 4.0, "denoise": 0.18,
        "tile_width": 640, "tile_height": 640, "mask_blur": 8, "tile_padding": 96,
    },
    "painterly": {
        "steps": 22, "cfg": 4.0, "denoise": 0.12,
        "tile_width": 768, "tile_height": 768, "mask_blur": 14, "tile_padding": 128,
    },
}


class Lora(BaseModel):
    """The exact LoRA filename from comfy_list_resources and its model weight."""

    name: str = Field(min_length=1, description="Exact name listed by ComfyUI, including any subdirectory")
    strength: float = Field(default=0.8, ge=-4, le=4)


class Region(BaseModel):
    """A masked prompt region for Core Regional Conditioning."""

    prompt: str = Field(min_length=1, description="Prompt for this masked region")
    mask_image: str = Field(min_length=1, description="Local path or uploaded mask PNG (white=active, black=inactive)")
    strength: float = Field(default=1.0, ge=0.0, le=5.0)


def template(name):
    return json.loads((ROOT / "workflows" / name).read_text(encoding="utf-8"))


def input_schema(info, class_name):
    node = info.get(class_name, {})
    schema = node.get("input", {})
    return schema.get("required", {}), schema.get("optional", {})


def choices(spec):
    if spec and isinstance(spec[0], list):
        return spec[0]
    if len(spec) > 1 and spec[0] == "COMBO":
        return spec[1].get("options")
    return None


def validate_graph(graph, info):
    for node in graph.values():
        name = node["class_type"]
        if name not in info:
            raise ValueError(f"ComfyUI 缺少节点 {name}。请核对 ComfyUI 版本和扩展启动日志。")
        required, optional = input_schema(info, name)
        supplied = node["inputs"]
        missing = required.keys() - supplied.keys()
        extra = supplied.keys() - (required.keys() | optional.keys())
        if missing or extra:
            raise ValueError(f"{name} 的节点接口与模板不符。缺少 {sorted(missing)}，额外 {sorted(extra)}。")
        for field, value in supplied.items():
            spec = (required | optional)[field]
            options = choices(spec)
            if options is not None and not isinstance(value, list) and value not in options:
                raise ValueError(f"{name}.{field} 当前不可用：{value}。请先调用 comfy_list_resources。")
            if isinstance(value, (int, float)) and not isinstance(value, bool) and len(spec) > 1:
                limits = spec[1]
                if value < limits.get("min", float("-inf")) or value > limits.get("max", float("inf")):
                    raise ValueError(f"{name}.{field} 超出服务器允许的范围：{value}。")


def resources(info):
    select = {
        "diffusion_models": ("UNETLoader", "unet_name"),
        "checkpoints": ("CheckpointLoaderSimple", "ckpt_name"),
        "text_encoders": ("CLIPLoader", "clip_name"),
        "clip_types": ("CLIPLoader", "type"),
        "vaes": ("VAELoader", "vae_name"),
        "loras": ("LoraLoaderModelOnly", "lora_name"),
        "samplers": ("KSampler", "sampler_name"),
        "schedulers": ("KSampler", "scheduler"),
        "upscale_models": ("UpscaleModelLoader", "model_name"),
        "bbox_detectors": ("UltralyticsDetectorProvider", "model_name"),
        "sams": ("SAMLoader", "model_name"),
    }
    result = {}
    for label, (node, field) in select.items():
        required, optional = input_schema(info, node)
        result[label] = choices((required | optional).get(field, [])) or []
    result["wardrobe"] = {name: name in info for name in (*WARDROBE_NODES, "PreviewAny")}
    for node, field in zip(WARDROBE_NODES, ("nsfw_level", "level")):
        required, _ = input_schema(info, node)
        result["wardrobe"][field + "_choices"] = choices(required.get(field, [])) or []
    return result


def _apply_loras(graph, loras, default_lora=None):
    model = ["1", 0]
    active_loras = list(loras) if loras else ([default_lora] if default_lora else [])
    for node_id, lora in zip(("10", "11"), active_loras):
        graph[node_id]["inputs"].update(model=model, lora_name=lora.name, strength_model=lora.strength)
        model = [node_id, 0]
    for node_id in ("10", "11")[len(active_loras):]:
        del graph[node_id]
    return model, active_loras


def _apply_regions(graph, base_pos_ref, regions):
    """Attach Core ConditioningSetMask + ConditioningCombine + ConditioningSetDefaultCombine."""
    if not regions:
        return base_pos_ref
    next_id = 100
    combined_ref = None
    for region in regions:
        mask_id = str(next_id)
        enc_id = str(next_id + 1)
        set_id = str(next_id + 2)
        next_id += 3
        graph[mask_id] = {
            "class_type": "LoadImageMask",
            "inputs": {"image": region.mask_image, "channel": "red"},
        }
        graph[enc_id] = {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["2", 0], "text": region.prompt},
        }
        graph[set_id] = {
            "class_type": "ConditioningSetMask",
            "inputs": {
                "conditioning": [enc_id, 0],
                "mask": [mask_id, 0],
                "strength": region.strength,
                "set_cond_area": "default",
            },
        }
        if combined_ref is None:
            combined_ref = [set_id, 0]
        else:
            comb_id = str(next_id)
            next_id += 1
            graph[comb_id] = {
                "class_type": "ConditioningCombine",
                "inputs": {"conditioning_1": combined_ref, "conditioning_2": [set_id, 0]},
            }
            combined_ref = [comb_id, 0]

    def_comb_id = str(next_id)
    graph[def_comb_id] = {
        "class_type": "ConditioningSetDefaultCombine",
        "inputs": {"cond": combined_ref, "cond_DEFAULT": base_pos_ref},
    }
    return [def_comb_id, 0]


def _apply_detailers(graph, image_ref, model_ref, pos_ref, neg_ref, seed, engine, style, detail_face, detail_hand):
    """Attach FaceDetailer and/or Hand DetailerForEach before upscale/save."""
    if not detail_face and not detail_hand:
        return image_ref
    is_painterly = style in ("dnd_official", "dnd_item")
    is_krea = engine == "krea2"
    d_steps = 6 if is_krea else (22 if is_painterly else 16)
    d_cfg = 1.0 if is_krea else 4.0
    d_sampler = "euler" if is_krea else "er_sde"
    next_id = 200

    if detail_face:
        det_id, fd_id = str(next_id), str(next_id + 1)
        next_id += 2
        graph[det_id] = {
            "class_type": "UltralyticsDetectorProvider",
            "inputs": {"model_name": "bbox/anime_face_v1.4_s.pt"},
        }
        graph[fd_id] = {
            "class_type": "FaceDetailer",
            "inputs": {
                "image": image_ref,
                "model": model_ref,
                "clip": ["2", 0],
                "vae": ["3", 0],
                "positive": pos_ref,
                "negative": neg_ref,
                "bbox_detector": [det_id, 0],
                "guide_size": 640,
                "guide_size_for": True,
                "max_size": 1024 if is_painterly else 896,
                "seed": seed,
                "steps": d_steps,
                "cfg": d_cfg,
                "sampler_name": d_sampler,
                "scheduler": "simple",
                "denoise": 0.35 if is_painterly else (0.15 if is_krea else 0.20),
                "feather": 16 if is_painterly else 8,
                "noise_mask": True,
                "force_inpaint": True,
                "bbox_threshold": 0.34,
                "bbox_dilation": 6,
                "bbox_crop_factor": 2.3,
                "sam_detection_hint": "center-1",
                "sam_dilation": 0,
                "sam_threshold": 0.93,
                "sam_bbox_expansion": 0,
                "sam_mask_hint_threshold": 0.70,
                "sam_mask_hint_use_negative": "False",
                "drop_size": 14,
                "wildcard": "",
                "cycle": 1,
            },
        }
        image_ref = [fd_id, 0]

    if detail_hand:
        hdet_id, segs_id, df_id = str(next_id), str(next_id + 1), str(next_id + 2)
        graph[hdet_id] = {
            "class_type": "UltralyticsDetectorProvider",
            "inputs": {"model_name": "bbox/anime_hand_v1.0_s.pt"},
        }
        graph[segs_id] = {
            "class_type": "BboxDetectorSEGS",
            "inputs": {
                "bbox_detector": [hdet_id, 0],
                "image": image_ref,
                "threshold": 0.40,
                "dilation": 8,
                "crop_factor": 2.6,
                "drop_size": 10,
                "labels": "all",
            },
        }
        graph[df_id] = {
            "class_type": "DetailerForEach",
            "inputs": {
                "image": image_ref,
                "segs": [segs_id, 0],
                "model": model_ref,
                "clip": ["2", 0],
                "vae": ["3", 0],
                "positive": pos_ref,
                "negative": neg_ref,
                "guide_size": 512,
                "guide_size_for": True,
                "max_size": 896,
                "seed": seed,
                "steps": 6 if is_krea else 14,
                "cfg": 1.0 if is_krea else 3.5,
                "sampler_name": d_sampler,
                "scheduler": "simple",
                "denoise": 0.18 if is_krea else 0.22,
                "feather": 6,
                "noise_mask": True,
                "force_inpaint": True,
                "wildcard": "",
                "cycle": 1,
            },
        }
        image_ref = [df_id, 0]

    return image_ref


def image_graph(
    prompt, negative_prompt, engine, width, height, steps, cfg, seed, loras, upscale_by,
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
    if engine not in ("krea2", "anima"):
        raise ValueError("engine 须为 krea2 或 anima。")
    if not prompt.strip():
        raise ValueError("prompt 不能为空。")
    if style is not None:
        if style not in STYLE_ANCHORS:
            raise ValueError(f"未知的画风预设：{style}。")
        prompt = f"{STYLE_ANCHORS[style]}, {prompt}"
    if len(loras) > 2:
        raise ValueError("每次最多串接两个 LoRA。")
    if reference_images:
        if engine != "krea2":
            raise ValueError("reference_images 目前仅支持 krea2 引擎。")
        if len(reference_images) > 2:
            raise ValueError("reference_images 最多支持 2 张参考图。")
    if upscale_by is not None:
        max_scale = 4.0 if engine == "krea2" else 2.0
        if not 1.05 <= upscale_by <= max_scale:
            raise ValueError(f"upscale_by 须在 1.05–{max_scale:g} 之间。")

    use_style_ref = bool(reference_images)
    tpl_name = TEMPLATES["krea2_style_ref"] if use_style_ref else TEMPLATES[engine]
    graph = template(tpl_name)
    latent = graph["6"]["inputs"]
    latent["width"] = latent["width"] if width is None else width
    latent["height"] = latent["height"] if height is None else height
    if any(not 64 <= size <= 2048 or size % 8 for size in (latent["width"], latent["height"])):
        raise ValueError("width 和 height 须在 64–2048 之间，且为 8 的倍数。")

    resolved_seed = randbits(64) if seed is None else seed
    if not 0 <= resolved_seed <= MAX_SEED:
        raise ValueError("seed 须为无符号 64 位整数。")

    if use_style_ref:
        default_ref_lora = Lora(name="krea2_style_reference.safetensors", strength=1.0)
        model, active_loras = _apply_loras(graph, loras, default_lora=default_ref_lora)
        graph["16"]["inputs"].update(model=model, width=latent["width"], height=latent["height"])
        graph["20"]["inputs"]["image"] = reference_images[0]
        if len(reference_images) == 2:
            graph["21"]["inputs"]["image"] = reference_images[1]
            graph["4"]["inputs"]["image2"] = ["21", 0]
        else:
            del graph["21"]
        graph["4"]["inputs"]["prompt"] = prompt

        guider = graph["23"]["inputs"]
        sched = graph["26"]["inputs"]
        sel = graph["25"]["inputs"]
        sched["steps"] = sched["steps"] if steps is None else steps
        guider["cfg"] = guider["cfg"] if cfg is None else cfg
        if sampler_name is not None:
            sel["sampler_name"] = sampler_name
        if scheduler is not None:
            sched["scheduler"] = scheduler
        if not 1 <= sched["steps"] <= 150 or not 0 <= guider["cfg"] <= 30:
            raise ValueError("steps 须在 1–150、cfg 须在 0–30。")
        graph["24"]["inputs"]["noise_seed"] = resolved_seed

        pos_ref = _apply_regions(graph, ["22", 0], regions)
        guider["positive"] = pos_ref
        neg_ref = ["12", 0]
        negative = negative_prompt or ""
        if negative:
            graph["5"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": negative}}
            neg_ref = ["5", 0]
            guider["negative"] = neg_ref
            del graph["12"]

        sampler_meta = {
            "seed": resolved_seed, "steps": sched["steps"], "cfg": guider["cfg"],
            "sampler_name": sel["sampler_name"], "scheduler": sched["scheduler"],
        }
        model_for_detail = ["16", 0]
    else:
        sampler = graph["7"]["inputs"]
        sampler["steps"] = sampler["steps"] if steps is None else steps
        sampler["cfg"] = sampler["cfg"] if cfg is None else cfg
        sampler["seed"] = resolved_seed
        if sampler_name is not None:
            sampler["sampler_name"] = sampler_name
        if scheduler is not None:
            sampler["scheduler"] = scheduler
        if not 1 <= sampler["steps"] <= 150 or not 0 <= sampler["cfg"] <= 30:
            raise ValueError("steps 须在 1–150、cfg 须在 0–30。")

        graph["4"]["inputs"]["text"] = prompt
        pos_ref = _apply_regions(graph, ["4", 0], regions)
        sampler["positive"] = pos_ref

        negative = negative_prompt or ""
        if engine == "krea2" and not negative:
            del graph["5"]
            neg_ref = ["12", 0]
        else:
            graph["5"]["inputs"]["text"] = negative
            sampler["negative"] = ["5", 0]
            neg_ref = ["5", 0]
            if engine == "krea2":
                del graph["12"]

        model, active_loras = _apply_loras(graph, loras)
        sampler["model"] = model
        sampler_meta = {key: sampler[key] for key in ("seed", "steps", "cfg", "sampler_name", "scheduler")}
        model_for_detail = model

    image_ref = _apply_detailers(
        graph, ["8", 0], model_for_detail, pos_ref, neg_ref, resolved_seed, engine, style, detail_face, detail_hand,
    )

    upscale_meta = None
    if upscale_by is not None:
        if engine == "krea2":
            if upscale_model is not None:
                graph["13"]["inputs"]["model_name"] = upscale_model
            elif style in ("dnd_official", "dnd_item"):
                graph["13"]["inputs"]["model_name"] = "4x-UltraSharp.pth"
            graph["14"]["inputs"]["image"] = image_ref
            graph["15"]["inputs"]["scale_by"] = round(upscale_by / 4.0, 4)
            graph["9"]["inputs"]["images"] = ["15", 0]
            upscale_meta = {
                "mode": "pixel", "model_name": graph["13"]["inputs"]["model_name"],
                "scale_by": graph["15"]["inputs"]["scale_by"],
            }
        else:
            graph["12"]["inputs"]["image"] = image_ref
            graph["12"]["inputs"]["scale_by"] = upscale_by
            usdu = graph["13"]["inputs"]
            if upscale_preset is not None:
                usdu.update(USDU_PRESETS[upscale_preset])
            usdu.update(model=model, seed=resolved_seed)
            if upscale_steps is not None:
                usdu["steps"] = upscale_steps
            if upscale_cfg is not None:
                usdu["cfg"] = upscale_cfg
            if upscale_denoise is not None:
                usdu["denoise"] = upscale_denoise
            if upscale_tile is not None:
                usdu["tile_width"] = upscale_tile
                usdu["tile_height"] = upscale_tile
            if upscale_padding is not None:
                usdu["tile_padding"] = upscale_padding
            graph["9"]["inputs"]["images"] = ["13", 0]
            upscale_meta = {
                "steps": usdu["steps"], "cfg": usdu["cfg"], "denoise": usdu["denoise"],
                "sampler_name": usdu["sampler_name"], "scheduler": usdu["scheduler"],
                "tile_width": usdu["tile_width"], "tile_height": usdu["tile_height"],
                "tile_padding": usdu["tile_padding"], "seam_fix_mode": usdu["seam_fix_mode"],
            }
    else:
        if engine == "krea2":
            del graph["13"], graph["14"], graph["15"]
        else:
            del graph["12"], graph["13"]
        graph["9"]["inputs"]["images"] = image_ref

    actual = {
        **sampler_meta,
        "engine": engine, "prompt": prompt, "negative_prompt": negative,
        "width": latent["width"], "height": latent["height"],
        "diffusion_model": graph["1"]["inputs"]["unet_name"],
        "text_encoder": graph["2"]["inputs"]["clip_name"],
        "vae": graph["3"]["inputs"]["vae_name"],
        "loras": [lora.model_dump() for lora in active_loras],
        "upscale_by": upscale_by,
    }
    if style is not None:
        actual["style"] = style
    if reference_images:
        actual["reference_images"] = list(reference_images)
    if regions:
        actual["regions"] = [r.model_dump() for r in regions]
    if detail_face:
        actual["detail_face"] = True
    if detail_hand:
        actual["detail_hand"] = True
    if upscale_meta is not None:
        actual["upscale"] = upscale_meta
    return graph, actual


def wardrobe_graph(action, text, level, seed, auto_fix, role_pick=None, scene_pick=None):
    graph = template("wardrobe_prompt.json")
    if action == "check":
        if not text or not text.strip():
            raise ValueError("检查提示词时请提供 text。")
        graph = {k: graph[k] for k in ("5", "6", "7", "8", "9")}
        graph["5"]["inputs"].update(text=text, level=level, auto_fix=auto_fix)
        return graph, ("6", "7", "8", "9"), None

    if action != "generate":
        raise ValueError("action 须为 generate 或 check。")
    seed = randbits(31) if seed is None else seed
    if not 0 <= seed < (1 << 31):
        raise ValueError("Wardrobe seed 须在 0–2147483647 之间。")
    graph = {k: graph[k] for k in ("1", "2", "3", "4")}
    inputs = graph["1"]["inputs"]
    inputs.update(nsfw_level=level, seed=seed)
    inputs["extra_body"] = text or ""
    if role_pick is not None:
        inputs["role_pick"] = role_pick
    if scene_pick is not None:
        inputs["scene_pick"] = scene_pick
    return graph, ("2", "3", "4"), seed
