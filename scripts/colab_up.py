"""Start a Colab ComfyUI session and bind the local MCP endpoint."""

import argparse
from collections import deque
from pathlib import Path
import subprocess
import sys
import tempfile

from filelock import Timeout as LockTimeout
import psutil

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import _colab as cli


def print_comfy_log(session):
    # File download uses the contents API, which can respond while the kernel is busy.
    try:
        with tempfile.TemporaryDirectory(dir=cli.STATE_DIR) as temp_dir:
            path = Path(temp_dir) / "comfyui.log"
            cli.colab("download", "-s", session, "comfy-cli-runtime/comfyui.log", str(path), timeout=15)
            with path.open(encoding="utf-8", errors="replace") as log:
                tail = "".join(deque(log, maxlen=25))
    except (OSError, RuntimeError, subprocess.SubprocessError):
        print("未能获取 comfyui.log，继续释放 Colab VM。", file=sys.stderr, flush=True)
    else:
        print(f"comfyui.log（最后 25 行）\n{tail.rstrip() or '日志为空。'}", file=sys.stderr, flush=True)


def connect_ssh(session, state):
    process = cli.open_ssh(session)
    try:
        record = {"pid": process.pid, "created": psutil.Process(process.pid).create_time()}
    except BaseException:
        process.kill()
        process.wait(timeout=5)
        raise
    state["ssh"] = record
    try:
        cli.save_state(state)
        cli.wait_endpoint(cli.SSH_ENDPOINT, timeout=25, process=process)
    except BaseException:
        cli.stop_ssh(record)
        del state["ssh"]
        cli.save_state(state)
        raise
    return cli.SSH_ENDPOINT


def start(args):
    with cli.state_lock():
        existing = cli.read_state()
        if existing:
            raise RuntimeError(f"已有未清理的会话 {existing['session']}，请先运行 colab_down.py。")
        if args.session in cli.sessions():
            raise RuntimeError(f"Colab 已有同名会话 {args.session}，请先停止它或使用其他名称。")
        state = {"session": args.session}
        cli.save_state(state)
        startup_attempted = False
        try:
            print(f"分配 Colab {args.gpu} 运行时（{args.session}）…", flush=True)
            cli.colab("new", "-s", args.session, "--gpu", args.gpu, timeout=300)
            if args.mount_drive:
                cli.colab("drivemount", "-s", args.session, "/content/drive", timeout=240, interactive=True)
            stages = (
                ("安装 ComfyUI", f"install({args.engine!r})", 600),
                ("准备模型权重", f"download_models_step({args.engine!r}, {args.mount_drive!r})", 900),
                ("启动 ComfyUI 服务", f"launch_comfy_server({args.engine!r})", 360),
            )
            for index, (label, action, timeout) in enumerate(stages, start=1):
                print(f"[{index}/{len(stages)}] {label}（{args.engine}，最多 {timeout} 秒）…", flush=True)
                startup_attempted = index == len(stages)
                try:
                    cli.remote_exec(args.session, action, timeout=timeout)
                except subprocess.TimeoutExpired as error:
                    raise RuntimeError(f"{label}超时（{timeout} 秒）。") from error
            try:
                endpoint = connect_ssh(args.session, state)
            except (OSError, RuntimeError, subprocess.SubprocessError, psutil.Error):
                if "ssh" in state:
                    raise
                print("SSH 转发不可用，尝试带 Bearer 鉴权的 Quick Tunnel。", flush=True)
                endpoint = cli.tunnel_endpoint(args.session)
            state["binding"] = {"mode": endpoint.mode, "url": endpoint.url}
            cli.save_state(state)
            cli.config_service().save_endpoint(endpoint)
        except BaseException:
            if startup_attempted:
                print_comfy_log(args.session)
            clean = True
            try:
                cli.stop_ssh(state.get("ssh"))
            except (OSError, RuntimeError, psutil.Error):
                clean = False
            try:
                stopped = cli.colab("stop", "-s", args.session, check=False)
                if stopped.returncode:
                    names = cli.sessions()
                    clean = clean and args.session not in names and "?" not in names
            except (OSError, RuntimeError, subprocess.SubprocessError):
                clean = False
            if clean:
                (cli.STATE_DIR / "state.json").unlink(missing_ok=True)
            else:
                print(f"未确认清理完成，请运行 colab_down.py --session {args.session}。", file=sys.stderr)
            raise
    return endpoint


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", choices=("L4", "T4", "A100"), default="L4")
    parser.add_argument("--session", type=cli.session_name, default="comfyui")
    parser.add_argument("--engine", choices=("krea2", "both"), default="krea2")
    parser.add_argument("--mount-drive", action="store_true")
    args = parser.parse_args(argv)
    try:
        endpoint = start(args)
    except LockTimeout:
        print("已有 Colab 启停脚本在运行。", file=sys.stderr)
        return 1
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, psutil.Error) as error:
        print(f"启动失败。{error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    print(f"ComfyUI 已通过 /system_stats 验证并写入 config.json。{endpoint.url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
