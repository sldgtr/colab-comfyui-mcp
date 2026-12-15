# Colab ComfyUI MCP

English | [中文](#中文说明)

A local stdio MCP server plus helper CLI/notebook for running **ComfyUI on Google Colab** and calling it from an MCP client. Two image engines share one bridge:

- **Krea 2 Turbo FP8** (default): fast text-to-image, optional style-reference LoRA, regional masks, Face/Hand detailers, and upscale.
- **Anima Base 2B**: anime-style prompt generation/checking through Wardrobe V6, LoRA support, and tile upscaling with Ultimate SD Upscale.

Generated PNGs are downloaded from ComfyUI's `/view` endpoint to your local machine.

## Features

- Start and stop a Colab VM, install pinned ComfyUI + extensions, download models, launch ComfyUI, and release the VM when done (`scripts/colab_up.py`, `scripts/colab_down.py`).
- Exposes ComfyUI via either an OpenSSH port forward (`127.0.0.1:18188 → 127.0.0.1:8188`) or an authenticated Cloudflare Quick Tunnel (bearer token enforced by a small local proxy). The endpoint is verified against `/system_stats` before it is saved.
- MCP tools: endpoint switching, resource discovery, Wardrobe prompt generation/check, and image generation with fixed, validated workflows.
- Alternative: run the bundled Jupyter notebook directly in Colab (Step 1–4) if you prefer not to use the CLI.

## Requirements

- Python 3.12 recommended.
- `google-colab-cli==0.8.1`, already logged in via OAuth (`colab login`).
- Optional: OpenSSH client (`ssh`, `ssh-keygen`) on `PATH` for the local port-forward path. Without it, the scripts fall back to a Cloudflare Quick Tunnel.
- The CLI scripts are primarily tested on Windows (PowerShell/WMI background SSH); the MCP server and notebook are cross-platform.
- For running the MCP server, any Python 3.10+ environment with `requirements.txt` installed.

## Install

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## MCP stdio configuration

Use any MCP host that supports stdio servers. Example (`mcpServers` format; adjust paths to your checkout and Python):

```json
{
  "mcpServers": {
    "colab-comfyui": {
      "command": "python",
      "args": ["C:\\path\\to\\colab-comfyui-mcp\\mcp_server\\server.py"],
      "env": {
        "COMFYUI_OUTPUT_DIR": "C:\\path\\to\\colab-comfyui-mcp\\output"
      }
    }
  }
}
```

On first launch the server connects to `http://127.0.0.1:8188`. Saving an endpoint creates `config.json` in the project root (see `config.example.json`); that file is git-ignored and may contain a Colab bearer token in plain text. `mode: "local"` accepts any valid `http://127.0.0.1:<port>` (including the SSH forward port 18188). Switching back to local removes the token.

Environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `COMFYUI_OUTPUT_DIR` | `./output` (current working directory) | Root directory for downloaded images; `colab/` and `local/` subfolders are created automatically. |
| `COMFYUI_CONFIG` | `<project>/config.json` | Optional config path override. |

## Harness adapters

Ready-made configurations live under [`adapters/`](adapters). Replace the placeholder checkout and Python paths with your own before use.

| Harness | Files | How to use |
| --- | --- | --- |
| DSH | [`adapters/dsh/`](adapters/dsh) | Configuration-only `@deepseek-ai/dsh-mcp-client` stdio bundle. Edit `cordis.patch.yml` (`command`, `args`, `env`) and install the folder with DSH `plugin_manager` (`install_bundle`). |
| Codex | [`adapters/codex/config.toml.example`](adapters/codex/config.toml.example), [`adapters/codex/SKILL.md`](adapters/codex/SKILL.md) | Merge `[mcp_servers.colab-comfyui]` into `~/.codex/config.toml`; copy `SKILL.md` to `~/.codex/skills/colab-comfyui/`. The example raises `tool_timeout_sec` for image jobs. |
| Claude Code | [`adapters/claude-code/`](adapters/claude-code) | Plugin folder containing `.mcp.json`, `.claude-plugin/plugin.json`, and `skills/colab-comfyui/SKILL.md`. Load it as a plugin or merge `.mcp.json` into your project. |
| OpenCode | [`adapters/opencode/opencode.example.json`](adapters/opencode/opencode.example.json), [`adapters/opencode/skills/colab-comfyui/SKILL.md`](adapters/opencode/skills/colab-comfyui/SKILL.md) | Merge `mcp.colab-comfyui` into `opencode.json`; copy the skill to your OpenCode skills directory. |
| Cursor | [`adapters/cursor/mcp.example.json`](adapters/cursor/mcp.example.json) | Merge `mcpServers.colab-comfyui` into `.cursor/mcp.json`. |

If the client applies a short tool-call timeout, raise it for image generation: the server polls jobs for up to 900 seconds.

## CLI: start and stop Colab

Run from the project root with the venv Python:

```powershell
# Default: L4 GPU, session "comfyui", Krea 2 engine, VM-local disk
.\.venv\Scripts\python.exe scripts\colab_up.py

# Custom GPU, session, engine, and Drive mount
.\.venv\Scripts\python.exe scripts\colab_up.py --gpu A100 --session art --engine both --mount-drive

# Stop the default session (pass the same --session for custom names)
.\.venv\Scripts\python.exe scripts\colab_down.py
```

- `--gpu` accepts `L4`, `T4`, or `A100` (subject to your account quota). Default `--engine krea2` downloads the Krea 2 FP8 trio and `krea2_retroanime` from Hugging Face. Use `--engine both` to add Anima (both engines share the VAE). By default models are downloaded to the VM directly and are released with it.
- `--mount-drive` calls `colab drivemount`. Weights go to `MyDrive/ComfyUI_Models` and remote outputs to `MyDrive/ComfyUI_Output`.
- The scripts prefer an OpenSSH background forward `127.0.0.1:18188 → 127.0.0.1:8188`. If OpenSSH is unavailable, the port is busy, or forward verification fails, they start a remote bearer-auth proxy and a Cloudflare Quick Tunnel. Both paths must pass `/system_stats` before `config.json` is written; the tunnel path also verifies that missing/wrong tokens are rejected.
- `colab_down.py` stops the remote services and local forward, then releases the specified VM. It returns success only when `colab sessions` is empty for that session and `colab usage` reports zero active assignments and `0.00/hr`. Other sessions in the account must be managed separately. If `config.json` still points at that VM endpoint, it is restored to the default local endpoint.

## Notebook: start ComfyUI in Colab

1. Upload [colab/ComfyUI_Anima_Krea2_Colab.ipynb](colab/ComfyUI_Anima_Krea2_Colab.ipynb) to Colab and choose a paid GPU runtime with positive compute-unit balance. Prefer L4 24 GB or A100 40 GB. On T4 16 GB, start Anima at 768×1024 with upscaling off; Krea 2 can start at 768×768 (the notebook enables low-VRAM flags).
2. Run Steps 1–4 in order. Step 1 mounts Drive, creates the six model folders under `ComfyUI_Models`, and links them into ComfyUI. Step 2 installs pinned core and four extensions. Step 3 checks/downloads weights (about 24 GB by default). Outputs go to `MyDrive/ComfyUI_Output`.
3. Step 4 verifies ComfyUI and extensions, checks the tunnel proxy authentication, and prints the URL and Token. Pass both to `comfy_set_endpoint`. Re-running Step 4 creates a new token/URL; just bind again. A stop cell at the end tears the session down. Clear Step 4 outputs before sharing the notebook.
4. The proxy forwards only the endpoints the MCP needs: system stats, object info, prompt submission, history, upload, and PNG view. ComfyUI and the proxy listen on Colab's `127.0.0.1:8188` and `127.0.0.1:8190`; `cloudflared` points to the proxy. Anyone with the token can submit ComfyUI API workflows, so treat it as session credential.

Notes on Krea 2 LoRAs: the notebook downloads `krea2_retroanime` by default (trigger **purple retro anime style**); `krea2_softwatercolor` can be enabled (trigger **art deco watercolor style**). Check the base model and trigger words when using community versions from Civitai. Krea 2 recommends RAW training and Turbo inference. Use LoRAs compatible with Anima Base for Anima. Put self-trained weights in Drive under `ComfyUI_Models/loras/krea2/` or `loras/anima/`, and pass the exact relative filename returned by `comfy_list_resources`.

## MCP tools

| Tool | Example arguments |
| --- | --- |
| `comfy_set_endpoint` | `{"mode":"colab","url":"https://example.trycloudflare.com","token":"token from the notebook"}` or `{"mode":"local"}` |
| `comfy_list_resources` | `{}` — list diffusion models, encoders, VAEs, LoRAs, samplers, schedulers, and Wardrobe availability |
| `comfy_wardrobe_prompt` | `{"action":"generate","level":"sfw","seed":42,"text":"Soft light falls across the meadow."}` |
| `comfy_wardrobe_prompt` | `{"action":"check","level":"sfw","text":"blue sky, clouds","auto_fix":false}` |
| `comfy_generate_image` | `{"prompt":"A hand-painted mountain town.","style":"anime_retro","width":832,"height":1216,"loras":[{"name":"krea2_retroanime.safetensors","strength":0.8}]}` |
| `comfy_generate_image` | `{"engine":"anima","prompt":"A cyclist crosses a meadow, cel shading, blue sky.","seed":42,"upscale_by":1.5}` |

## Workflows and parameters

| Engine | Defaults | Options |
| --- | --- | --- |
| Krea 2 Turbo FP8 | 1024×1024, 8 steps, CFG 1, euler / simple | Any size such as 832×1216. Up to 2 sequential LoRAs. At CFG 1 the negative prompt usually has no effect. |
| Anima Base 2B | 768×1024, 30 steps, CFG 5, euler_ancestral / simple | Up to 2 sequential LoRAs. `upscale_by` 1.05–2.0 uses Lanczos pre-resize followed by Ultimate SD Upscale tiled refinement. |

- Both engines use `LoraLoaderModelOnly`. Pass the exact filename from the resource list and a strength (default 0.8). Compatibility and trigger words depend on each weight's author.
- `style` optionally appends style/composition guidance; omitted means the raw prompt is submitted. When using LoRAs, still specify `loras`.
- [workflows/](workflows) holds the API-format templates. The server enables the relevant nodes, validates against `/object_info`, and returns base size, steps, CFG, seed, LoRA, actual image size, and saved path. Images save to `./output/colab` or `./output/local` by default, or a custom `save_dir`.
- Wardrobe uses the V6 aliases `AnimaV5RandomPrompt` and `AnimaV5PromptCheck`. `generate` returns tags plus optional natural-language additions; `text` appends an English sentence; `wardrobe_seed` makes the result reproducible. For `check`, `level` is the selected rating and `detected_level` is the node-reported numeric rating. Both read `text`, `level`, and `report` via `PreviewAny`.
- If your local MCP client has a tool-call timeout, allow enough time for queueing and sampling. The server polls image jobs for up to 900 seconds.

| `style` | Look or composition |
| --- | --- |
| `anime_modern` | Modern anime illustration, crisp lineart, cel shading, dynamic angle |
| `anime_cel` | Flat-color modern 2D anime cel illustration with crisp ink lineart |
| `anime_retro` | Purple 90s anime look with the Krea 2 Retro Anime LoRA trigger |
| `dnd_official` | Painterly fantasy realism in the D&D 5e / MTG tradition |
| `fvtt_map` | Strictly orthogonal top-down, gridless, perspective-free battlemap |
| `dnd_item` | Oil-painted magic item plate on dark velvet or aged parchment |

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

The suite mocks subprocesses and the HTTP API to cover start/stop, SSH fallback, bearer auth, account quota checks, prompt presets, and stdio tool schemas. Notebook JSON, code compilation, and the bearer proxy are tested too. Real Colab GPU allocation, SSH/Quick Tunnel connectivity, Drive mounting, and image generation still need a live Colab runtime for acceptance.

## Privacy and safety

Never commit `config.json` (may contain a Colab token), `.colab-runtime/` (SSH keys and session state), `research/`, `output/`, or logs. The `.gitignore` already excludes these. Temporary tunnel URLs and tokens should be treated as short-lived credentials: stop the session when finished and re-bind when Step 4 is re-run.

## License

MIT — see [LICENSE](LICENSE).

---

# 中文说明

[English](#colab-comfyui-mcp) | 中文

本地 stdio MCP 服务 + 辅助 CLI/Notebook：在 **Google Colab** 上运行 **ComfyUI**，并通过 MCP 客户端调用。两套出图引擎共用一套桥接：

- **Krea 2 Turbo FP8**（默认）：快速文生图，支持画风参考 LoRA、区域遮罩、Face/Hand Detailer 和高清放大。
- **Anima Base 2B**：通过 Wardrobe V6 生成/检查二次元提示词，支持 LoRA 和 Ultimate SD Upscale 分块放大。

生成的 PNG 由 ComfyUI 的 `/view` 接口下载到本机。

## 功能

- 一条命令完成 Colab VM 启停、固定版本 ComfyUI 与扩展安装、模型下载、启动 ComfyUI 和释放 VM（`scripts/colab_up.py`、`scripts/colab_down.py`）。
- 通过 OpenSSH 端口转发（`127.0.0.1:18188 → 127.0.0.1:8188`）或带 Bearer 鉴权的 Cloudflare Quick Tunnel（本地小代理校验 Token）暴露 ComfyUI。端点先通过 `/system_stats` 验证，再写入配置。
- MCP 工具：切换端点、列出资源、Wardrobe 提示词生成/检查，以及基于固定工作流校验后的出图。
- 也可以直接在 Colab 里运行自带 Notebook（Step 1–4），不依赖本地 CLI。

## 依赖

- 推荐 Python 3.12。
- `google-colab-cli==0.8.1`，且已完成 OAuth 登录（`colab login`）。
- 可选：`PATH` 中可用的 OpenSSH 客户端（`ssh`、`ssh-keygen`）。不可用时脚本自动回退到 Cloudflare Quick Tunnel。
- CLI 脚本主要在 Windows 上验证（PowerShell/WMI 后台 SSH）；MCP 服务端和 Notebook 跨平台。
- 仅运行 MCP 服务端时，任何安装了 `requirements.txt` 的 Python 3.10+ 环境均可。

## 安装

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## MCP stdio 配置

任何支持 stdio 服务的 MCP 宿主都可以接入。下面是通用的 `mcpServers` 格式示例（请把路径换成你的实际路径和 Python）：

```json
{
  "mcpServers": {
    "colab-comfyui": {
      "command": "python",
      "args": ["C:\\path\\to\\colab-comfyui-mcp\\mcp_server\\server.py"],
      "env": {
        "COMFYUI_OUTPUT_DIR": "C:\\path\\to\\colab-comfyui-mcp\\output"
      }
    }
  }
}
```

首次启动默认连接 `http://127.0.0.1:8188`。保存端点时会在项目根目录生成 `config.json`（模板见 `config.example.json`）；该文件已加入 `.gitignore`，其中可能以明文保存 Colab Token。`mode: "local"` 可指定任意有效的 `http://127.0.0.1:<port>`（包括 SSH 转发的 18188）。切回本地会移除 Token。

环境变量：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `COMFYUI_OUTPUT_DIR` | `./output`（当前工作目录） | 下载图片的根目录，自动创建 `colab/` 和 `local/` 子目录。 |
| `COMFYUI_CONFIG` | `<项目>/config.json` | 可选的配置文件路径覆盖。 |

## 各宿主适配配置

[`adapters/`](adapters) 下提供了各客户端的现成配置，使用前请把示例里的占位路径换成你自己的仓库和 Python 路径。

| 宿主 | 文件 | 用法 |
| --- | --- | --- |
| DSH | [`adapters/dsh/`](adapters/dsh) | 仅配置的 `@deepseek-ai/dsh-mcp-client` stdio bundle。修改 `cordis.patch.yml` 里的 `command`、`args`、`env`，再用 DSH 的 `plugin_manager`（`install_bundle`）安装该目录。 |
| Codex | [`adapters/codex/config.toml.example`](adapters/codex/config.toml.example)、[`adapters/codex/SKILL.md`](adapters/codex/SKILL.md) | 把 `[mcp_servers.colab-comfyui]` 合并进 `~/.codex/config.toml`；把 `SKILL.md` 复制到 `~/.codex/skills/colab-comfyui/`。示例已调高 `tool_timeout_sec` 以适配出图耗时。 |
| Claude Code | [`adapters/claude-code/`](adapters/claude-code) | 插件目录，包含 `.mcp.json`、`.claude-plugin/plugin.json` 和 `skills/colab-comfyui/SKILL.md`；按插件加载，或把 `.mcp.json` 合并到项目里。 |
| OpenCode | [`adapters/opencode/opencode.example.json`](adapters/opencode/opencode.example.json)、[`adapters/opencode/skills/colab-comfyui/SKILL.md`](adapters/opencode/skills/colab-comfyui/SKILL.md) | 把 `mcp.colab-comfyui` 合并进 `opencode.json`；把技能目录复制到 OpenCode 的 skills 目录。 |
| Cursor | [`adapters/cursor/mcp.example.json`](adapters/cursor/mcp.example.json) | 把 `mcpServers.colab-comfyui` 合并进 `.cursor/mcp.json`。 |

本地客户端若配置了较短的工具调用超时，出图前请先调大：服务端轮询图像任务最长 900 秒。

## 用 CLI 启停 Colab

在项目根目录用虚拟环境里的 Python 运行：

```powershell
# 默认：L4 GPU、会话 comfyui、Krea 2 引擎、VM 本地磁盘
.\.venv\Scripts\python.exe scripts\colab_up.py

# 指定显卡、会话、引擎，并挂载 Drive
.\.venv\Scripts\python.exe scripts\colab_up.py --gpu A100 --session art --engine both --mount-drive

# 停止默认会话（自定义会话传入同一个 --session）
.\.venv\Scripts\python.exe scripts\colab_down.py
```

- `--gpu` 可选 `L4`、`T4`、`A100`（取决于账号配额）。默认 `--engine krea2` 只从 Hugging Face 下载 Krea 2 FP8 三件套及 `krea2_retroanime`。需要 Anima 时传 `--engine both`（两引擎共用 VAE）。默认从 VM 直接下载，模型和远端成图随 VM 释放。
- `--mount-drive` 调用 `colab drivemount`。权重存于 `MyDrive/ComfyUI_Models`，远端成图存于 `MyDrive/ComfyUI_Output`。
- 脚本优先建立 OpenSSH 后台转发 `127.0.0.1:18188 → 127.0.0.1:8188`。OpenSSH 不可用、端口占用或转发验证失败时，会启动远端 Bearer 代理并开启 Cloudflare Quick Tunnel。两条路径都要通过 `/system_stats` 才会写 `config.json`；公网隧道还会验证其拒绝缺失或错误的 Token。
- `colab_down.py` 会停止远端服务和本地转发并释放指定 VM。只有该会话从 `colab sessions` 清空，且 `colab usage` 显示零活跃分配和 `0.00/hr` 才返回成功；账号里的其他会话需单独管理。若 `config.json` 仍绑定该 VM 端点，会恢复为默认本机端点。

## 用 Notebook 启动 Colab

1. 将 [colab/ComfyUI_Anima_Krea2_Colab.ipynb](colab/ComfyUI_Anima_Krea2_Colab.ipynb) 上传到 Colab，选择有正数计算单元余额的付费 GPU 运行时。优先 L4 24 GB 或 A100 40 GB；若是 T4 16 GB，先跑 Anima 768×1024 并关闭放大；试 Krea 2 可从 768×768 开始（Notebook 会启用低显存参数）。
2. 依次执行 Step 1–4。Step 1 挂载 Drive，建立 `ComfyUI_Models` 下的六个模型目录并连接到 ComfyUI；Step 2 安装固定版本核心与四个扩展；Step 3 检查并下载权重（默认约 24 GB），输出写到 `MyDrive/ComfyUI_Output`。
3. Step 4 先验证 ComfyUI 和扩展，再验证临时公网入口的鉴权，最后打印 URL 与 Token。把两项交给 `comfy_set_endpoint`。重跑 Step 4 会创建新 Token 和临时 URL，重新绑定即可。用完可启用末尾的停止单元；分享 Notebook 前请清除 Step 4 输出。
4. 代理只转发 MCP 所需的接口：系统信息、节点清单、提交、历史、上传和 PNG。ComfyUI 与代理分别监听 Colab 的 `127.0.0.1:8188` 和 `127.0.0.1:8190`，`cloudflared` 指向代理。Token 持有人可以提交 ComfyUI API 工作流，请按会话凭据保管。

Krea 2 LoRA 说明：Notebook 默认下载 `krea2_retroanime`（触发词 **purple retro anime style**），可启用 `krea2_softwatercolor`（触发词 **art deco watercolor style**）。从 Civitai 下载社区版本时请核对 Base Model 与触发词。Krea 2 官方建议 RAW 训练、Turbo 推理；Anima 请选择与 Anima Base 兼容的 LoRA。自训权重放在 Drive 的 `ComfyUI_Models/loras/krea2/` 或 `loras/anima/`，调用时复制 `comfy_list_resources` 返回的确切相对文件名。

## MCP 工具

| 工具 | 调用参数示例 |
| --- | --- |
| `comfy_set_endpoint` | `{"mode":"colab","url":"https://example.trycloudflare.com","token":"复制 Notebook 的 Token"}` 或 `{"mode":"local"}` |
| `comfy_list_resources` | `{}`，查看模型、编码器、VAE、LoRA、采样器、调度器和 Wardrobe 可用性 |
| `comfy_wardrobe_prompt` | `{"action":"generate","level":"sfw","seed":42,"text":"Soft light falls across the meadow."}` |
| `comfy_wardrobe_prompt` | `{"action":"check","level":"sfw","text":"blue sky, clouds","auto_fix":false}` |
| `comfy_generate_image` | `{"prompt":"A hand-painted mountain town.","style":"anime_retro","width":832,"height":1216,"loras":[{"name":"krea2_retroanime.safetensors","strength":0.8}]}` |
| `comfy_generate_image` | `{"engine":"anima","prompt":"A cyclist crosses a meadow, cel shading, blue sky.","seed":42,"upscale_by":1.5}` |

## 固定工作流与参数

| 引擎 | 默认采样 | 可选参数 |
| --- | --- | --- |
| Krea 2 Turbo FP8 | 1024×1024，8 步，CFG 1，euler / simple | 可指定 832×1216 或其他尺寸。支持 0–2 个串行 LoRA。CFG 1 时负向提示词通常不参与引导。 |
| Anima Base 2B | 768×1024，30 步，CFG 5，euler_ancestral / simple | 支持 0–2 个串行 LoRA。`upscale_by` 为 1.05–2.0 时先用 Lanczos 拉伸，再由 Ultimate SD Upscale 分块细化。 |

- 两个引擎都使用 `LoraLoaderModelOnly`。传入资源列表内的完整文件名，strength 默认 0.8；兼容性和触发词以各权重作者说明为准。
- `style` 可选，用于追加画风或构图描述；省略时按原文提交。使用 LoRA 时仍通过 `loras` 指定文件与强度。
- [workflows/](workflows) 存放 API 格式模板。服务按参数启用相应节点，通过 `/object_info` 校验后提交，并返回基础尺寸、采样步数、CFG、seed、LoRA、实际图片尺寸和保存路径。默认保存到 `./output/colab` 或 `./output/local`，也可传入自定义 `save_dir`。
- Wardrobe 使用 V6 保留的 `AnimaV5RandomPrompt` 和 `AnimaV5PromptCheck` 别名。`generate` 返回标签及适用的自然语言补充，`text` 可追加英文短句，`wardrobe_seed` 可复现随机结果。`check` 的 `level` 是所选分级，`detected_level` 是节点报告的实际分级编号；两个模式均通过 `PreviewAny` 读取 `text`、`level` 和 `report`。
- 本地客户端若配置了工具调用超时，出图时请给足排队和采样时间。服务的图像任务轮询上限为 900 秒。

| `style` | 画风或构图 |
| --- | --- |
| `anime_modern` | 现代动画插画，清晰线稿、赛璐璐阴影和有动势的视角 |
| `anime_cel` | 现代 2D 动画赛璐璐插画，清晰墨线、平涂色块 |
| `anime_retro` | 紫调九十年代动画，含 Krea 2 Retro Anime LoRA 触发词 |
| `dnd_official` | D&D 5e 与万智牌传统的写实奇幻油画 |
| `fvtt_map` | 严格 90° 正交俯视、无网格、无透视和文字的战斗地图 |
| `dnd_item` | 深色天鹅绒或旧羊皮纸背景上的单件魔法道具油画图版 |

## 测试

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

测试使用模拟子进程与 HTTP API 覆盖启停、SSH 回退、Bearer 鉴权、账号计费检查、提示词预设，并通过本地 stdio 客户端验证工具参数；Notebook 的 JSON、代码语法和 Bearer 代理也有测试。Colab GPU 分配、SSH 与 Quick Tunnel 公网连接、Drive 挂载和实际出图需在 Colab 运行时验收。

## 隐私与安全

不要提交 `config.json`（可能含 Colab Token）、`.colab-runtime/`（含 SSH 密钥与会话状态）、`research/`、`output/` 或日志，`.gitignore` 已排除这些内容。临时隧道 URL 和 Token 应视为短期凭据：结束后停止会话，重跑 Step 4 时重新绑定。

## 许可证

MIT，详见 [LICENSE](LICENSE)。
