# DSH bundle: Colab ComfyUI MCP

A configuration-only DSH bundle. It inserts the shipped `@deepseek-ai/dsh-mcp-client` plugin as a stdio MCP client for this repository's `mcp_server/server.py`; it ships no JavaScript of its own.

## 1. Install the Python environment

From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Point the bundle at your checkout

Edit `cordis.patch.yml` and replace the placeholders:

- `command`: absolute path to **your** Python interpreter in the local venv (`.venv\Scripts\python.exe` on Windows, `.venv/bin/python` elsewhere). Do not rely on a bare `python` on `PATH`.
- `args`: absolute path to `mcp_server/server.py` in your checkout. The server adds the project root to `sys.path` itself, so it can start from any working directory.
- `env.COMFYUI_OUTPUT_DIR`: absolute path to the root folder for downloaded images (optional; defaults to `./output` under the process working directory).
- Optional: add `COMFYUI_CONFIG` to point at a config file other than `<project>/config.json`. Never commit a real `config.json` or Colab token.

Keep `transport: stdio`, `serverName: colab-comfyui`, and `failOnStartupError: true`. `cwd` is optional.

## 3. Load it through the DSH plugin manager

Ask DSH to install the bundle from this directory:

```text
plugin_manager(action="install_bundle", target="<absolute path to this adapters/dsh directory>")
```

Or use the DSH Web UI: Plugin Manager → install a local bundle → select this `adapters/dsh` folder. The manager links the package and applies `cordis.patch.yml`; do not copy files into `$DSH_HOME` or run `pnpm` by hand.

## 4. Verify

After the bundle is active, the tools appear as `mcp__colab-comfyui__<tool>`:

```text
mcp__colab-comfyui__comfy_list_resources()
```

Other tools: `comfy_set_endpoint`, `comfy_wardrobe_prompt`, `comfy_generate_image`. Start the Colab session and bind the endpoint (`comfy_set_endpoint`) before generating; image jobs may take up to 900 seconds, so give the tool call enough time.

If startup fails, check the absolute path in `command`/`args` and that `.venv` has the packages from `requirements.txt` installed.
