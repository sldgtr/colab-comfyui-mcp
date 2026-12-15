"""Stop a Colab ComfyUI session and verify that account usage has stopped."""

import argparse
from pathlib import Path
import re
import subprocess
import sys
import time

from filelock import Timeout as LockTimeout
import psutil

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp_server.client import Endpoint
from scripts import _colab as cli


ZERO_RATE = re.compile(r"^Usage rate: 0\.00/hr\s*$", re.MULTILINE)
ZERO_ASSIGNMENTS = re.compile(r"^Active assignments: 0\s*$", re.MULTILINE)
CLI_ERRORS = (OSError, RuntimeError, subprocess.SubprocessError)


def verify_shutdown(session, timeout=30):
    deadline = time.monotonic() + timeout
    target_gone = False
    while True:
        try:
            names = cli.sessions()
            target_gone = session not in names and "?" not in names
        except CLI_ERRORS:
            names = None
        try:
            usage = cli.colab("usage", timeout=20).stdout
            zero = bool(ZERO_RATE.search(usage) and ZERO_ASSIGNMENTS.search(usage))
        except CLI_ERRORS:
            zero = False
        if names == [] and zero:
            return True, True
        if time.monotonic() >= deadline:
            return False, target_gone
        time.sleep(2)


def clear_binding(state):
    binding = state.get("binding")
    if not binding:
        return
    service = cli.config_service()
    try:
        current = service.endpoint()
    except RuntimeError:
        return
    if binding == {"mode": current.mode, "url": current.url}:
        service.save_endpoint(Endpoint())


def stop(session):
    with cli.state_lock():
        state = cli.read_state() or {}
        if state.get("session") != session:
            state = {}
        try:
            cli.remote_exec(session, "stop_services()", timeout=60)
        except CLI_ERRORS:
            print("未确认远端进程单独退出，继续释放整个 VM。", file=sys.stderr)
        ssh_clean = True
        try:
            cli.stop_ssh(state.get("ssh"))
        except (*CLI_ERRORS, psutil.Error) as error:
            ssh_clean = False
            print(f"本地 SSH 转发清理失败。{error}", file=sys.stderr)
        try:
            cli.colab("stop", "-s", session, timeout=120)
        except CLI_ERRORS as error:
            print(f"停止命令未确认完成，将检查会话和计费状态。{error}", file=sys.stderr)
        verified, target_gone = verify_shutdown(session)
        if state and target_gone and ssh_clean:
            clear_binding(state)
            (cli.STATE_DIR / "state.json").unlink(missing_ok=True)
        if not verified:
            if target_gone:
                raise RuntimeError("目标会话已消失，但未确认账号会话清空且计费为 0.00/hr。")
            raise RuntimeError("未确认目标会话释放或计费归零，请检查 colab sessions 和 colab usage。")
        if not ssh_clean:
            raise RuntimeError("Colab 会话已清空且计费为 0.00/hr，仍需清理本地 SSH 转发。")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=cli.session_name, default="comfyui")
    args = parser.parse_args(argv)
    try:
        stop(args.session)
    except LockTimeout:
        print("已有 Colab 启停脚本在运行。", file=sys.stderr)
        return 1
    except (*CLI_ERRORS, ValueError) as error:
        print(f"停止未通过验证。{error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    print("Colab 会话已清空，计费为 0.00/hr。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
