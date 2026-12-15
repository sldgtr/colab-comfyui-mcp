---
name: colab-comfyui
description: Run ComfyUI image generation on Google Colab through the colab-comfyui MCP tools. Use when the user asks to bind a Colab ComfyUI endpoint, list available models/LoRAs, generate or check anime prompts with Wardrobe, or generate images with the bundled Krea 2 and Anima workflows.
---

# Colab ComfyUI MCP

This MCP server bridges a local MCP client to ComfyUI running on Google Colab (or a local ComfyUI) and downloads generated PNGs to the local output folder.

## Workflow

1. Start the Colab runtime from the repository CLI if needed (`scripts/colab_up.py`, default L4 session `comfyui`; stop with `scripts/colab_down.py`). The notebook or CLI prints the endpoint URL and bearer token for tunnel mode.
2. Bind the endpoint with `comfy_set_endpoint`:
   - Colab tunnel: `{"mode":"colab","url":"https://<assigned>.trycloudflare.com","token":"<token from notebook/CLI>"}`
   - Local ComfyUI or SSH forward: `{"mode":"local"}` (or `{"mode":"local","url":"http://127.0.0.1:18188"}`)
3. Call `comfy_list_resources()` to see available diffusion models, encoders, VAEs, LoRAs, samplers, schedulers, and whether Wardrobe is installed. Use exact LoRA filenames from this list.
4. Generate images with `comfy_generate_image`:
   - Default engine is Krea 2 Turbo FP8 (`width`, `height`, `steps`, `cfg`, `loras`, `style`); Anima uses `{"engine":"anima","prompt":"...","upscale_by":1.5}`.
   - `style` options: `anime_modern`, `anime_cel`, `anime_retro`, `dnd_official`, `fvtt_map`, `dnd_item`, or omit for the raw prompt.
   - Up to 2 sequential LoRAs (`[{"name":"...","strength":0.8}]`).
5. Optionally use `comfy_wardrobe_prompt` with `action="generate"` or `action="check"` to produce or validate anime prompt tags.

## Notes

- Image jobs can take minutes; the server polls up to 900 seconds. If the MCP client times out, raise its tool timeout (for example `tool_timeout_sec = 960` in Codex).
- Treat the tunnel URL and token as short-lived credentials; never write real tokens into shared files or commits. Stop the Colab session when finished and re-bind after restarting.
- If `comfy_set_endpoint` rejects the URL, verify the Colab runtime is up, the proxy/tunnel is running, and the token matches.
