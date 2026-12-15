"""Shared CLI, process tracking, and endpoint checks for colab_up/colab_down."""

import argparse
import ast
import asyncio
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import subprocess
import tempfile
import time

from filelock import FileLock
import httpx
import psutil

from mcp_server.client import ComfyClient, Endpoint
from mcp_server.server import ComfyService
from mcp_server.workflow import ROOT


STATE_DIR = ROOT / ".colab-runtime"
RUNTIME_SOURCE = ROOT / "scripts" / "_colab_runtime.py"
NOTEBOOK = ROOT / "colab" / "ComfyUI_Anima_Krea2_Colab.ipynb"
SSH_PORT = 18188
SSH_ENDPOINT = Endpoint.from_args("local", f"http://127.0.0.1:{SSH_PORT}")
SESSION_LINE = re.compile(r"^\[([^\]]+)\] \S+ \| Hardware:", re.MULTILINE)
EMPTY_SESSIONS = "[colab] No active sessions found on server."


def session_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value):
        raise argparse.ArgumentTypeError("Use 1–64 letters, digits, underscores or hyphens, starting with a letter or digit.")
    return value


def state_lock():
    STATE_DIR.mkdir(mode=0o700, exist_ok=True)
    return FileLock(STATE_DIR / "lifecycle.lock", timeout=0)


def read_state():
    path = STATE_DIR / "state.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def save_state(state):
    temp = STATE_DIR / "state.tmp"
    try:
        temp.write_text(json.dumps(state), encoding="utf-8")
        temp.replace(STATE_DIR / "state.json")
    finally:
        temp.unlink(missing_ok=True)


def colab_executable():
    venv = ROOT / ".venv"
    bundled = venv / ("Scripts/colab.exe" if os.name == "nt" else "bin/colab")
    if bundled.is_file():
        return str(bundled)
    installed = shutil.which("colab")
    if not installed:
        raise RuntimeError("找不到 colab，先安装项目 requirements.txt。")
    return installed


def colab(*args, source=None, timeout=120, check=True, interactive=False):
    io = {} if interactive else {"capture_output": True}
    if not interactive:
        io.update({"input": source} if source is not None else {"stdin": subprocess.DEVNULL})
        if os.name == "nt":
            io["creationflags"] = subprocess.CREATE_NO_WINDOW
    completed = subprocess.run(
        [colab_executable(), *args], cwd=ROOT, text=True, encoding="utf-8",
        errors="replace", env={**os.environ, "PYTHONUTF8": "1", "NO_COLOR": "1"},
        timeout=timeout, check=False, **io,
    )
    if check and completed.returncode:
        detail = ""
        if not interactive and args[0] != "download":
            detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"colab {args[0]} 失败（退出码 {completed.returncode}）。{detail[-1400:]}")
    return completed


def remote_exec(session, action, timeout=180):
    source = RUNTIME_SOURCE.read_text(encoding="utf-8") + "\n\n" + action
    # Run the VM code in a namespace isolated from user-defined notebook variables.
    code = f"exec({source!r}, globals().setdefault('_comfy_cli_runtime', {{}}))\n"
    return colab("exec", "-s", session, "--timeout", "0", source=code, timeout=timeout)


def sessions():
    output = colab("sessions", timeout=20).stdout
    if EMPTY_SESSIONS in output.splitlines():
        return []
    names = SESSION_LINE.findall(output)
    if not names:
        raise RuntimeError("无法识别 colab sessions 的输出。")
    return names


def notebook_proxy():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cell = next(cell for cell in notebook["cells"] if cell.get("id") == "proxy-source")
    return ast.literal_eval(ast.parse("".join(cell["source"])).body[0].value)


def ssh_arguments(session):
    ssh = shutil.which("ssh")
    if not ssh:
        raise RuntimeError("未找到 OpenSSH 客户端。")
    key = STATE_DIR / "id_ed25519"
    if not key.is_file():
        keygen = shutil.which("ssh-keygen")
        if not keygen:
            raise RuntimeError("未找到 ssh-keygen。")
        subprocess.run(
            [keygen, "-q", "-t", "ed25519", "-N", "", "-C", "colab", "-f", str(key)],
            check=True, timeout=15, stdin=subprocess.DEVNULL, capture_output=True,
        )
    proxy_args = [colab_executable(), "ssh", "--proxy-mode", "-s", session, "-i", str(key)]
    if os.name == "nt":
        proxy = subprocess.list2cmdline([arg.replace("\\", "/") for arg in proxy_args])
    else:
        proxy = shlex.join(proxy_args)
    return [
        ssh, "-F", "none", "-N", "-T", "-i", str(key), "-L", f"127.0.0.1:{SSH_PORT}:127.0.0.1:8188",
        "-o", f"ProxyCommand={proxy.replace('%', '%%')}", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
        "-o", "StrictHostKeyChecking=no", "-o", f"UserKnownHostsFile={os.devnull}",
        "-o", "ExitOnForwardFailure=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=20",
        "-o", "ServerAliveCountMax=3", "root@colab-runtime",
    ]


class _WmiProcess:
    def __init__(self, pid):
        self.pid = pid
        self._proc = psutil.Process(pid)

    def poll(self):
        return None if self._proc.is_running() else 0

    def kill(self):
        self._proc.kill()

    def wait(self, timeout=None):
        self._proc.wait(timeout=timeout)


def _open_ssh_wmi(command):
    cmdline = subprocess.list2cmdline(command)
    ps = (
        "$s = New-CimInstance -ClassName Win32_ProcessStartup -Namespace root/cimv2 -ClientOnly "
        "-Property @{ ShowWindow = [uint16]0; CreateFlags = [uint32]0x08000200 }; "
        "$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create "
        "-Arguments @{ CommandLine = $env:COLAB_SSH_CMDLINE; CurrentDirectory = $env:COLAB_SSH_CWD; "
        "ProcessStartupInformation = $s }; "
        "if ($r.ReturnValue -ne 0) { exit $r.ReturnValue }; $r.ProcessId"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps],
        check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=15,
        env={**os.environ, "COLAB_SSH_CMDLINE": cmdline, "COLAB_SSH_CWD": str(ROOT)},
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return _WmiProcess(int(res.stdout.strip()))


def open_ssh(session):
    # An already running local service should never satisfy the SSH health check.
    with socket.socket() as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind(("127.0.0.1", SSH_PORT))
    command = ssh_arguments(session)
    with (STATE_DIR / "ssh.log").open("wb") as log:
        options = dict(
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
        )
        if os.name != "nt":
            return subprocess.Popen(command, start_new_session=True, **options)
        # Use CREATE_NO_WINDOW (not DETACHED_PROCESS) so ssh and its ProxyCommand inherit
        # an invisible console instead of popping up a visible Windows Terminal window.
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = subprocess.SW_HIDE
        try:
            return subprocess.Popen(
                command,
                creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB,
                startupinfo=startupinfo,
                **options,
            )
        except PermissionError:
            return _open_ssh_wmi(command)


def stop_ssh(record):
    if record is None:
        return
    try:
        parent = psutil.Process(record["pid"])
        if parent.create_time() != record["created"] or not parent.is_running():
            return
        tree = [*reversed(parent.children(recursive=True)), parent]
    except psutil.NoSuchProcess:
        return
    for process in tree:
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(tree, timeout=5)
    for process in alive:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    if alive and psutil.wait_procs(alive, timeout=5)[1]:
        raise RuntimeError("本地 SSH 转发进程未退出。")


async def probe_endpoint(endpoint):
    client = ComfyClient(endpoint)
    async with client.http:
        stats = await client.get_json("/system_stats")
        if not isinstance(stats.get("system"), dict) or not isinstance(stats.get("devices"), list):
            raise RuntimeError("端点未返回 ComfyUI 系统信息。")
        if endpoint.token:
            for headers in ({}, {"Authorization": "Bearer wrong-token"}):
                request = client.http.build_request("GET", "/system_stats")
                request.headers.pop("Authorization", None)
                request.headers.update(headers)
                try:
                    response = await client.http.send(request)
                except httpx.RequestError:
                    raise RuntimeError("无法验证公网隧道的 Bearer 鉴权。") from None
                if response.status_code != 401:
                    raise ValueError("公网隧道未拒绝缺失或错误的 Bearer Token。")


def wait_endpoint(endpoint, timeout, process=None):
    async def check():
        deadline = time.monotonic() + timeout
        while True:
            if process is not None and process.poll() is not None:
                raise RuntimeError("SSH 转发已退出，详见 .colab-runtime/ssh.log。")
            try:
                await asyncio.wait_for(probe_endpoint(endpoint), timeout=5)
            except (RuntimeError, TimeoutError) as error:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"/system_stats 验证超时。{error}") from None
                await asyncio.sleep(1)
            else:
                if process is None or process.poll() is None:
                    return
                raise RuntimeError("SSH 转发在验证期间退出。")

    asyncio.run(check())


def tunnel_endpoint(session):
    remote_exec(session, f"start_tunnel({notebook_proxy()!r})", timeout=300)
    # The CLI logs executed code and stdout. Transfer the secret as a file instead.
    with tempfile.TemporaryDirectory(dir=STATE_DIR) as temp_dir:
        path = Path(temp_dir) / "tunnel.json"
        colab("download", "-s", session, "comfy-cli-runtime/tunnel.json", str(path))
        data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(isinstance(data.get(key), str) for key in ("url", "token")):
        raise ValueError("Quick Tunnel 返回的连接信息格式无效。")
    endpoint = Endpoint.from_args("colab", data["url"], data["token"])
    if not re.fullmatch(r"https://[a-z0-9-]+\.trycloudflare\.com", endpoint.url):
        raise ValueError("无效的 Quick Tunnel 地址。")
    wait_endpoint(endpoint, timeout=90)
    return endpoint


def config_service():
    return ComfyService(ROOT / "config.json")
