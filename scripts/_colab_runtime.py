"""Python source executed by colab exec inside the selected VM."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import re
import secrets
from shutil import copyfile
import signal
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


COMFY_DIR = Path("/content/ComfyUI")
STATE_DIR = Path("/content/comfy-cli-runtime")
PROC_DIR = Path("/proc")
DRIVE_DIR = Path("/content/drive/MyDrive")
TUNNEL_FILE = STATE_DIR / "tunnel.json"
COMFY_ORIGIN = "http://127.0.0.1:8188"
PROXY_ORIGIN = "http://127.0.0.1:8190"
CORE_REVISION = "2a69947c1287aca40a9bb435daae9239f559e7ed"
KREA_EXTENSIONS = (
    ("lingdongbudong/Comfyui-Anima-Wardrobe-V6", "307ebc4b2b69f1acb0a9f215bbc8d7922ebd6493", False),
)
ANIMA_EXTENSIONS = (
    ("ssitu/ComfyUI_UltimateSDUpscale", "a5547db9e1d07d3318bb21e9e9c474f4c1e9c8df", True),
    ("ltdrdata/ComfyUI-Impact-Pack", "ae36fec6354d32a4d609e7b4c632646f0104ca2b", False),
    ("ltdrdata/ComfyUI-Impact-Subpack", "b4bf952cde06df01eb3deff27d6dc6a9fc9d464a", False),
)
KREA = ("Comfy-Org/Krea-2", "588feaf955b08b9ac4723eeb751752ab045dba71")
ANIMA = ("circlestone-labs/Anima", "1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101")
KREA_MODELS = (
    (KREA, "diffusion_models/krea2_turbo_fp8_scaled.safetensors", 13141730784),
    (KREA, "text_encoders/qwen3vl_4b_fp8_scaled.safetensors", 5242467968),
    (KREA, "vae/qwen_image_vae.safetensors", 253806246),
    (KREA, "loras/krea2_retroanime.safetensors", 469291992),
)
ANIMA_MODELS = (
    (ANIMA, "split_files/diffusion_models/anima-base-v1.0.safetensors", 4182218328),
    (ANIMA, "split_files/text_encoders/qwen_3_06b_base.safetensors", 1192135096),
)

# colab exec reuses the kernel. Model preparation passes its settings to startup.
launch_config = globals().get("launch_config")

DAEMON_EXEC = r"""
import os
from pathlib import Path
import sys

pid_file = Path(sys.argv[1])
pending = pid_file.with_suffix(".pid.tmp")
# /proc stat field 22 is the start time and stays the same across exec.
fields = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
pending.write_text(f"{os.getpid()} {fields[19]}\n", encoding="ascii")
pending.replace(pid_file)
os.execvp(sys.argv[2], sys.argv[2:])
"""


def run(*args, cwd=None):
    subprocess.run([str(arg) for arg in args], cwd=cwd, check=True, stdin=subprocess.DEVNULL)


def checkout(repo, revision, directory, submodules=False):
    remote = f"https://github.com/{repo}.git"
    if not directory.exists():
        run("git", "init", directory)
        run("git", "-C", directory, "remote", "add", "origin", remote)
    origin = subprocess.check_output(
        ["git", "-C", str(directory), "remote", "get-url", "origin"], text=True,
    ).strip()
    if origin != remote:
        raise RuntimeError(f"Unexpected Git origin for {directory}.")
    head = subprocess.run(
        ["git", "-C", str(directory), "rev-parse", "--verify", "HEAD"], capture_output=True, text=True,
    ).stdout.strip()
    if head and head != revision:
        raise RuntimeError(f"Unexpected Git revision for {directory}.")
    if not head:
        run("git", "-C", directory, "fetch", "--depth=1", "origin", revision)
        run("git", "-C", directory, "checkout", "--detach", revision)
    if submodules:
        run("git", "-C", directory, "submodule", "update", "--init", "--recursive", "--depth=1")


def install(engine):
    global launch_config
    launch_config = None
    stop_services()
    STATE_DIR.mkdir(mode=0o700, exist_ok=True)
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    checkout("Comfy-Org/ComfyUI", CORE_REVISION, COMFY_DIR)
    requirements = ["-r", str(COMFY_DIR / "requirements.txt")]
    extensions = KREA_EXTENSIONS + ANIMA_EXTENSIONS if engine == "both" else KREA_EXTENSIONS
    for repo, revision, submodules in extensions:
        directory = COMFY_DIR / "custom_nodes" / repo.split("/")[-1]
        checkout(repo, revision, directory, submodules)
        requirements_file = directory / "requirements.txt"
        if requirements_file.is_file():
            requirements.extend(("-r", str(requirements_file)))
    run(
        sys.executable, "-m", "pip", "install", "--no-input", "--disable-pip-version-check", "--prefer-binary",
        *requirements, "huggingface_hub", "aiohttp",
    )
    if engine == "both":
        impact = COMFY_DIR / "custom_nodes" / "ComfyUI-Impact-Pack"
        run(sys.executable, impact / "install.py", cwd=impact)
    run(sys.executable, "-c", "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable'")


def valid_model(path, size):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as handle:
        header_size = int.from_bytes(handle.read(8), "little")
        return 2 <= header_size <= min(size - 8, 100_000_000) and handle.read(1) == b"{"


def download_models(model_dir, engine):
    from huggingface_hub import hf_hub_download

    def download_one(model):
        (repo, revision), remote, size = model
        target = model_dir / remote.removeprefix("split_files/")
        if valid_model(target, size):
            print(f"Using {target.name}", flush=True)
            return
        print(f"Downloading {target.name}", flush=True)
        staged = Path(hf_hub_download(
            repo_id=repo, filename=remote, revision=revision, local_dir=STATE_DIR / "downloads" / repo,
        ))
        if not valid_model(staged, size):
            # Force a clean download if local HF metadata points to a corrupt file.
            staged.unlink(missing_ok=True)
            raise RuntimeError(f"Invalid model: {target.name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if model_dir == COMFY_DIR / "models":
            staged.replace(target)
        else:
            partial = target.with_name(target.name + ".colab-cli-download")
            try:
                copyfile(staged, partial)
                if not valid_model(partial, size):
                    raise RuntimeError(f"Invalid Drive copy: {target.name}")
                partial.replace(target)
            finally:
                partial.unlink(missing_ok=True)
            staged.unlink()

    models = KREA_MODELS + ANIMA_MODELS if engine == "both" else KREA_MODELS
    with ThreadPoolExecutor(max_workers=2) as executor:
        for _ in executor.map(download_one, models):
            pass


def running_pid(name):
    try:
        pid, started = map(int, (STATE_DIR / f"{name}.pid").read_text(encoding="ascii").split())
        if pid <= 1:
            return None
        fields = (PROC_DIR / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        # The session leader and its start time must match the detached service.
        if fields[0] not in {"Z", "X", "x"} and int(fields[3]) == pid and int(fields[19]) == started:
            return pid
    except (FileNotFoundError, ProcessLookupError, ValueError, IndexError):
        pass
    return None


def stop_services():
    for name in ("tunnel", "proxy", "comfyui"):
        pid = running_pid(name)
        if pid is not None:
            for signum in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.kill(pid, signum)
                except ProcessLookupError:
                    break
                deadline = time.monotonic() + 8
                while running_pid(name) == pid and time.monotonic() < deadline:
                    time.sleep(0.1)
                if running_pid(name) != pid:
                    break
            else:
                raise RuntimeError(f"{name} (PID {pid}) did not exit.")
        (STATE_DIR / f"{name}.pid").unlink(missing_ok=True)
    TUNNEL_FILE.unlink(missing_ok=True)


def launch(name, args, cwd=None, env=None):
    if running_pid(name) is not None:
        raise RuntimeError(f"{name} is already running.")
    pid_file = STATE_DIR / f"{name}.pid"
    pid_file.unlink(missing_ok=True)
    command = ["setsid", "-f", sys.executable, "-c", DAEMON_EXEC, str(pid_file), *map(str, args)]
    daemon_env = {**(os.environ if env is None else env), "PYTHONUNBUFFERED": "1"}
    # The launcher exits after forking; the service only inherits /dev/null and its log.
    try:
        with (STATE_DIR / f"{name}.log").open("wb") as log:
            subprocess.run(
                command, cwd=cwd, env=daemon_env, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, close_fds=True, check=True, timeout=5,
            )
    except (OSError, subprocess.SubprocessError) as error:
        raise service_error(name, "could not launch") from error
    deadline = time.monotonic() + 5
    while not pid_file.is_file():
        if time.monotonic() >= deadline:
            raise service_error(name, "did not publish its PID")
        time.sleep(0.05)
    require_running(name)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def probe(url, token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    opener = build_opener(ProxyHandler({}), NoRedirect())
    try:
        with opener.open(Request(url, headers=headers), timeout=5) as reply:
            return reply.status, json.load(reply)
    except HTTPError as exc:
        with exc:
            return exc.code, None
    except (URLError, OSError, ValueError):
        return 0, None


def service_error(name, reason):
    log_path = STATE_DIR / f"{name}.log"
    message = f"{name} {reason}. See {log_path}."
    try:
        with log_path.open(encoding="utf-8", errors="replace") as log:
            tail = "".join(deque(log, maxlen=25))
    except OSError:
        tail = ""
    return RuntimeError(f"{message}\n{tail.rstrip()}" if tail else message)


def require_running(name):
    if running_pid(name) is None:
        raise service_error(name, "exited")


def wait_stats(origin, name, seconds, token=None):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        require_running(name)
        status, stats = probe(origin + "/system_stats", token)
        if status == 200 and isinstance(stats, dict):
            if isinstance(stats.get("system"), dict) and isinstance(stats.get("devices"), list):
                return
        time.sleep(2)
    raise service_error(name, "startup timed out")


def download_models_step(engine, mount_drive):
    global launch_config
    launch_config = None
    model_dir = COMFY_DIR / "models"
    output_dir = COMFY_DIR / "output"
    model_config = None
    if mount_drive:
        if not DRIVE_DIR.is_dir():
            raise RuntimeError(f"Google Drive is not mounted at {DRIVE_DIR}.")
        model_dir = DRIVE_DIR / "ComfyUI_Models"
        output_dir = DRIVE_DIR / "ComfyUI_Output"
        folders = ("diffusion_models", "text_encoders", "vae", "loras", "upscale_models", "checkpoints")
        model_config = STATE_DIR / "drive-models.yaml"
        for folder in folders:
            (model_dir / folder).mkdir(parents=True, exist_ok=True)
        model_config.write_text(
            f"drive:\n  base_path: {model_dir}\n" + "".join(f"  {folder}: {folder}\n" for folder in folders),
            encoding="utf-8",
        )
    download_models(model_dir, engine)
    output_dir.mkdir(parents=True, exist_ok=True)
    launch_config = (engine, output_dir, model_config)


def launch_comfy_server(engine):
    if launch_config is None or launch_config[0] != engine:
        raise RuntimeError(f"Model preparation did not complete for {engine}.")
    _, output_dir, model_config = launch_config
    flags = []
    if model_config is not None:
        flags += ["--extra-model-paths-config", model_config]
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=15,
    )
    if "T4" in gpu:
        flags += ["--disable-dynamic-vram", "--lowvram"]
    launch("comfyui", [
        sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188",
        "--output-directory", output_dir, *flags,
    ], cwd=COMFY_DIR)
    wait_stats(COMFY_ORIGIN, "comfyui", 300)


def start_tunnel(proxy_source):
    proxy_file = STATE_DIR / "bearer_proxy.py"
    proxy_file.write_text(proxy_source, encoding="utf-8")
    cloudflared = STATE_DIR / "cloudflared"
    if not cloudflared.is_file():
        arch = {"x86_64": "amd64", "aarch64": "arm64"}.get(platform.machine())
        if not arch:
            raise RuntimeError("Unsupported cloudflared CPU architecture.")
        partial = cloudflared.with_suffix(".download")
        run(
            "curl", "-fL", "--retry", "3", "--max-time", "120", "-o", partial,
            f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{arch}",
        )
        partial.chmod(0o755)
        partial.replace(cloudflared)

    token = secrets.token_urlsafe(32)
    launch("proxy", [sys.executable, proxy_file], env={**os.environ, "COMFY_API_TOKEN": token})
    wait_stats(PROXY_ORIGIN, "proxy", 30, token)
    if any(probe(PROXY_ORIGIN + "/system_stats", value)[0] != 401 for value in (None, "wrong-token")):
        raise RuntimeError("Bearer proxy authentication failed.")
    launch("tunnel", [cloudflared, "tunnel", "--no-autoupdate", "--protocol", "http2", "--url", PROXY_ORIGIN])
    log_path = STATE_DIR / "tunnel.log"
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        require_running("tunnel")
        match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", log_path.read_text(errors="replace"))
        if match:
            with os.fdopen(os.open(TUNNEL_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as handle:
                json.dump({"url": match[0], "token": token}, handle)
            return
        time.sleep(1)
    raise RuntimeError(f"Quick Tunnel did not publish a URL. See {log_path}.")
