import ast
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from mcp_server.client import ComfyClient, Endpoint, LOCAL_URL
from mcp_server.server import ComfyService
from scripts import _colab as cli, _colab_runtime as runtime, colab_down, colab_up


TUNNEL = "https://example.trycloudflare.com"
TOKEN = "test-secret"
NO_SESSIONS = cli.EMPTY_SESSIONS + "\n"
ZERO = "Current balance: 79.99 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n"
STARTUP_LOG = "".join(f"startup line {index:02d}\n" for index in range(1, 31))


@pytest.fixture
def machine(tmp_path, monkeypatch):
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "id_ed25519").touch()
    config = tmp_path / "config.json"
    monkeypatch.setattr(cli, "STATE_DIR", state_dir)
    monkeypatch.setattr(cli, "config_service", lambda: ComfyService(config))
    monkeypatch.setattr(cli, "colab_executable", lambda: "colab")
    monkeypatch.setattr(cli.shutil, "which", lambda name: name)
    monkeypatch.setattr(cli, "socket", SimpleNamespace(socket=MagicMock()))
    calls, requests = [], []
    vm = SimpleNamespace(
        sessions=NO_SESSIONS, usage=ZERO, remote_error=False, remote_timeout=None,
        remote_failure_at=None, log_timeout=False,
        ssh_available=True, ssh_healthy=True, tunnel_healthy=True, tunnel_secure=True,
    )

    def run(command, **kwargs):
        args = command[1:]
        calls.append((args, kwargs))
        assert command[0] == "colab"
        output = ""
        code = 0
        match args[0]:
            case "sessions":
                output = vm.sessions
                if isinstance(output, list):
                    output = output.pop(0)
            case "usage":
                output = vm.usage
                if isinstance(output, list):
                    output = output.pop(0)
            case "download":
                if args[-2] == "comfy-cli-runtime/comfyui.log":
                    if vm.log_timeout:
                        raise subprocess.TimeoutExpired(command, kwargs["timeout"])
                    Path(args[-1]).write_text(STARTUP_LOG, encoding="utf-8")
                else:
                    assert args[-2] == "comfy-cli-runtime/tunnel.json"
                    Path(args[-1]).write_text(json.dumps({"url": TUNNEL, "token": TOKEN}))
            case "exec":
                if kwargs["timeout"] == vm.remote_timeout:
                    raise subprocess.TimeoutExpired(command, kwargs["timeout"])
                code = int(vm.remote_error or kwargs["timeout"] == vm.remote_failure_at)
            case "new" | "drivemount" | "stop":
                pass
            case _:
                pytest.fail(f"Unexpected command: {command}")
        return subprocess.CompletedProcess(command, code, output, "")

    def popen(command, **kwargs):
        calls.append((command, kwargs))
        if not vm.ssh_available:
            raise OSError("SSH setup unavailable")
        return SimpleNamespace(pid=9274, poll=lambda: None)

    def handle(request):
        requests.append(request)
        assert request.url.path == "/system_stats"
        if request.url.host == "127.0.0.1":
            assert request.url.port == 18188 and "Authorization" not in request.headers
            return httpx.Response(200, json={"system": {}, "devices": []} if vm.ssh_healthy else {})
        assert request.url.host == "example.trycloudflare.com"
        if request.headers.get("Authorization") != f"Bearer {TOKEN}" and vm.tunnel_secure:
            return httpx.Response(401)
        return httpx.Response(200, json={"system": {}, "devices": []} if vm.tunnel_healthy else {})

    monkeypatch.setattr(cli.subprocess, "run", run)
    monkeypatch.setattr(cli.subprocess, "Popen", popen)
    process = MagicMock()
    process.create_time.return_value = 1234.0
    process.children.return_value = []
    monkeypatch.setattr(cli.psutil, "Process", lambda pid: process)
    monkeypatch.setattr(cli.psutil, "wait_procs", lambda processes, timeout: (processes, []))
    monkeypatch.setattr(cli, "ComfyClient", lambda endpoint: ComfyClient(endpoint, httpx.MockTransport(handle)))
    # End the polling window on the first failed probe unless a test sets its own clock.
    monkeypatch.setattr(cli, "time", SimpleNamespace(monotonic=iter(range(0, 2000, 100)).__next__))
    monkeypatch.setattr(colab_down, "time", SimpleNamespace(monotonic=iter(range(0, 2000, 30)).__next__))
    return SimpleNamespace(calls=calls, requests=requests, vm=vm, process=process, config=config)


def remote_action(call):
    source = ast.literal_eval(ast.parse(call[1]["input"]).body[0].value.args[0])
    compile(source, "colab-vm", "exec")
    return source.splitlines()[-1]


def test_up_defaults_to_ssh_and_local_disk(machine, capsys):
    assert colab_up.main([]) == 0
    calls = machine.calls
    assert [args[0] for args, _ in calls] == ["sessions", "new", "exec", "exec", "exec", "ssh"]
    assert calls[1][0] == ["new", "-s", "comfyui", "--gpu", "L4"]
    assert [(remote_action(call), call[1]["timeout"]) for call in calls[2:5]] == [
        ("install('krea2')", 600),
        ("download_models_step('krea2', False)", 900),
        ("launch_comfy_server('krea2')", 360),
    ]
    assert [line.split()[0] for line in capsys.readouterr().out.splitlines() if line.startswith("[")] == [
        "[1/3]", "[2/3]", "[3/3]",
    ]
    ssh = calls[5][0]
    assert "127.0.0.1:18188:127.0.0.1:8188" in ssh
    assert any("colab ssh --proxy-mode -s comfyui" in arg for arg in ssh)
    assert json.loads(machine.config.read_text()) == {"mode": "local", "url": "http://127.0.0.1:18188"}
    assert cli.read_state()["ssh"] == {"pid": 9274, "created": 1234.0}


@pytest.mark.parametrize("failure", ["start", "health"])
def test_up_falls_back_to_bearer_tunnel_and_mounts_drive(machine, capsys, failure):
    machine.vm.ssh_available = failure != "start"
    machine.vm.ssh_healthy = False
    assert colab_up.main(["--gpu", "A100", "--session", "test-run", "--engine", "both", "--mount-drive"]) == 0
    calls = machine.calls
    assert [args[0] for args, _ in calls] == [
        "sessions", "new", "drivemount", "exec", "exec", "exec", "ssh", "exec", "download",
    ]
    assert calls[1][0] == ["new", "-s", "test-run", "--gpu", "A100"]
    assert calls[2][0] == ["drivemount", "-s", "test-run", "/content/drive"]
    assert "stdin" not in calls[2][1] and "capture_output" not in calls[2][1]
    assert [remote_action(call) for call in calls[3:6]] == [
        "install('both')", "download_models_step('both', True)", "launch_comfy_server('both')",
    ]
    assert remote_action(calls[7]).startswith("start_tunnel(")
    assert [request.headers.get("Authorization") for request in machine.requests[-3:]] == [
        f"Bearer {TOKEN}", None, "Bearer wrong-token",
    ]
    assert json.loads(machine.config.read_text()) == {"mode": "colab", "url": TUNNEL, "token": TOKEN}
    assert TOKEN not in capsys.readouterr().out
    assert "ssh" not in cli.read_state()
    assert machine.process.terminate.call_count == int(failure == "health")


@pytest.mark.parametrize(("failure", "message"), [
    ("remote_error", "colab exec"), ("tunnel_insecure", "Bearer"),
    ("tunnel_unhealthy", "/system_stats"),
])
def test_failed_start_releases_vm_and_leaves_config_intact(machine, capsys, failure, message):
    machine.config.write_text('{"mode":"local","url":"http://127.0.0.1:12345"}')
    previous = machine.config.read_bytes()
    machine.vm.ssh_available = False
    machine.vm.remote_error = failure == "remote_error"
    machine.vm.tunnel_secure = failure != "tunnel_insecure"
    machine.vm.tunnel_healthy = failure != "tunnel_unhealthy"
    assert colab_up.main(["--gpu", "T4"]) == 1
    assert machine.calls[-1][0] == ["stop", "-s", "comfyui"]
    assert machine.config.read_bytes() == previous
    assert cli.read_state() is None
    err = capsys.readouterr().err
    assert message in err
    if failure == "remote_error":
        assert not any(args[0] == "download" for args, _ in machine.calls)
    else:
        assert_comfy_log_before_stop(machine, err)


def assert_comfy_log_before_stop(machine, err):
    args, options = machine.calls[-2]
    assert args[:4] == ["download", "-s", "comfyui", "comfy-cli-runtime/comfyui.log"]
    assert options["timeout"] <= 20
    assert "startup line 05" not in err
    assert all(line in err for line in STARTUP_LOG.splitlines()[5:])


@pytest.mark.parametrize(("timeouts", "label"), [
    ([600], "安装 ComfyUI"),
    ([600, 900], "准备模型权重"),
    ([600, 900, 360], "启动 ComfyUI 服务"),
])
def test_stage_timeout_stops_vm_before_binding(machine, capsys, timeouts, label):
    machine.vm.remote_timeout = timeouts[-1]
    assert colab_up.main([]) == 1
    commands = ["sessions", "new", *(["exec"] * len(timeouts))]
    if timeouts[-1] == 360:
        commands.append("download")
    assert [args[0] for args, _ in machine.calls] == [*commands, "stop"]
    assert [options["timeout"] for args, options in machine.calls if args[0] == "exec"] == timeouts
    assert machine.calls[-1][0] == ["stop", "-s", "comfyui"]
    assert cli.read_state() is None
    assert not machine.config.exists()
    err = capsys.readouterr().err
    assert f"{label}超时（{timeouts[-1]} 秒）" in err
    if timeouts[-1] == 360:
        assert_comfy_log_before_stop(machine, err)


@pytest.mark.parametrize("failure", ["server_error", "tunnel_timeout"])
def test_log_download_timeout_keeps_original_error_and_releases_vm(machine, capsys, failure):
    machine.vm.ssh_available = False
    machine.vm.log_timeout = True
    if failure == "server_error":
        machine.vm.remote_failure_at = 360
        expected = "colab exec 失败"
    else:
        machine.vm.remote_timeout = 300
        expected = "timed out after 300 seconds"
    assert colab_up.main([]) == 1
    assert machine.calls[-2][0][:4] == ["download", "-s", "comfyui", "comfy-cli-runtime/comfyui.log"]
    assert machine.calls[-1][0] == ["stop", "-s", "comfyui"]
    assert cli.read_state() is None
    err = capsys.readouterr().err
    assert "未能获取 comfyui.log" in err
    assert expected in err


def test_up_rejects_duplicate_named_vm(machine):
    machine.vm.sessions = "[comfyui] runtime | Hardware: L4 | Shape: highmem | Variant: GPU\n"
    assert colab_up.main([]) == 1
    assert [args for args, _ in machine.calls] == [["sessions"]]
    assert not machine.config.exists()


@pytest.mark.parametrize("argv", [["--gpu", "CPU"], ["--engine", "anima"], ["--session", "invalid session"]])
def test_up_rejects_invalid_arguments_before_any_subprocess(machine, argv):
    with pytest.raises(SystemExit, match="2"):
        colab_up.main(argv)
    assert machine.calls == []


def test_down_stops_remote_and_local_before_release_and_checks_billing(machine, capsys):
    assert colab_up.main([]) == 0
    machine.calls.clear()
    machine.vm.remote_error = True
    assert colab_down.main([]) == 0
    assert [args for args, _ in machine.calls] == [
        ["exec", "-s", "comfyui", "--timeout", "0"], ["stop", "-s", "comfyui"], ["sessions"], ["usage"],
    ]
    assert remote_action(machine.calls[0]) == "stop_services()"
    machine.process.terminate.assert_called_once()
    assert cli.read_state() is None
    assert json.loads(machine.config.read_text()) == {"mode": "local", "url": LOCAL_URL}
    assert "0.00/hr" in capsys.readouterr().out


@pytest.mark.parametrize(("names", "usage"), [
    ("[other] x | Hardware: T4 | Shape: standard | Variant: GPU\n", ZERO),
    (NO_SESSIONS, "Current balance: 0.00/hr\nUsage rate: 1.50/hr\nActive assignments: 1\n"),
    (NO_SESSIONS, "Usage rate: 0.00/hr\nActive assignments: 1\n"),
])
def test_down_refuses_to_confirm_nonzero_or_unknown_usage(machine, capsys, names, usage):
    machine.vm.sessions = names
    machine.vm.usage = usage
    assert colab_down.main(["--session", "work"]) == 1
    assert ["stop", "-s", "work"] in [args for args, _ in machine.calls]
    assert "0.00/hr" not in capsys.readouterr().out


def test_verify_shutdown_waits_for_account_usage_to_refresh(machine, monkeypatch):
    machine.vm.sessions = [NO_SESSIONS, NO_SESSIONS]
    machine.vm.usage = ["Usage rate: 1.00/hr\nActive assignments: 1\n", ZERO]
    clock = SimpleNamespace(monotonic=iter([0, 1]).__next__, sleep=MagicMock())
    monkeypatch.setattr(colab_down, "time", clock)
    assert colab_down.verify_shutdown("comfyui") == (True, True)
    clock.sleep.assert_called_once_with(2)


def test_down_preserves_manual_rebinding_and_ignores_reused_pid(machine):
    assert colab_up.main([]) == 0
    cli.config_service().save_endpoint(Endpoint.from_args("local", "http://127.0.0.1:23456"))
    machine.process.create_time.return_value = 9999.0
    assert colab_down.main([]) == 0
    machine.process.terminate.assert_not_called()
    assert cli.config_service().endpoint().url == "http://127.0.0.1:23456"


@pytest.mark.parametrize("engine", ["krea2", "both"])
def test_vm_install_selects_extensions_and_disables_prompts(tmp_path, monkeypatch, engine):
    comfy_dir = tmp_path / "ComfyUI"
    monkeypatch.setattr(runtime, "COMFY_DIR", comfy_dir)
    monkeypatch.setattr(runtime, "STATE_DIR", tmp_path / "runtime")
    monkeypatch.setattr(runtime, "launch_config", None)
    monkeypatch.setattr(runtime, "stop_services", MagicMock())
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "1")
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "0")
    repos = []

    def checkout(repo, revision, directory, submodules=False):
        assert os.environ["GIT_TERMINAL_PROMPT"] == "0"
        repos.append(repo)
        directory.mkdir(parents=True)
        (directory / "requirements.txt").touch()

    commands = MagicMock()
    monkeypatch.setattr(runtime, "checkout", checkout)
    monkeypatch.setattr(runtime.subprocess, "run", commands)
    runtime.install(engine)
    expected = ["Comfy-Org/ComfyUI", "lingdongbudong/Comfyui-Anima-Wardrobe-V6"]
    if engine == "both":
        expected += ["ssitu/ComfyUI_UltimateSDUpscale", "ltdrdata/ComfyUI-Impact-Pack", "ltdrdata/ComfyUI-Impact-Subpack"]
    assert repos == expected
    runtime.stop_services.assert_called_once()
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
    pip = commands.call_args_list[0].args[0]
    assert pip[:6] == [sys.executable, "-m", "pip", "install", "--no-input", "--disable-pip-version-check"]
    node_dirs = [comfy_dir / "custom_nodes" / repo.split("/")[-1] for repo in expected[1:]]
    assert [arg for arg in pip if arg.endswith("requirements.txt")] == [
        str(directory / "requirements.txt") for directory in [comfy_dir, *node_dirs]
    ]
    hooks = [call for call in commands.call_args_list if call.args[0][1].endswith("install.py")]
    if engine == "both":
        impact = comfy_dir / "custom_nodes" / "ComfyUI-Impact-Pack"
        assert len(hooks) == 1
        assert hooks[0].args[0] == [sys.executable, str(impact / "install.py")]
        assert hooks[0].kwargs["cwd"] == impact
        assert hooks[0].kwargs["stdin"] == subprocess.DEVNULL
    else:
        assert hooks == []


@pytest.mark.parametrize(("engine", "mounted", "gpu"), [("krea2", False, "L4"), ("both", True, "Tesla T4")])
def test_vm_downloads_models_and_launches_across_separate_execs(tmp_path, monkeypatch, engine, mounted, gpu):
    comfy_dir = tmp_path / "ComfyUI"
    state_dir = tmp_path / "runtime"
    drive = tmp_path / "MyDrive"
    state_dir.mkdir()
    if mounted:
        drive.mkdir()
    monkeypatch.setattr(runtime.subprocess, "check_output", lambda *args, **kwargs: gpu)
    downloaded = []

    def hf_hub_download(*, repo_id, filename, revision, local_dir):
        downloaded.append(filename)
        path = local_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=hf_hub_download))
    vm = {}
    launch, wait = MagicMock(), MagicMock()
    source = cli.RUNTIME_SOURCE.read_text(encoding="utf-8")

    def exec_step(action):
        exec(source, vm)
        vm.update(COMFY_DIR=comfy_dir, STATE_DIR=state_dir, DRIVE_DIR=drive,
                  valid_model=lambda path, size: path.is_file(), launch=launch, wait_stats=wait)
        exec(action, vm)

    download = f"download_models_step({engine!r}, {mounted!r})"
    exec_step(download)
    launch.assert_not_called()
    filenames = [
        "diffusion_models/krea2_turbo_fp8_scaled.safetensors", "text_encoders/qwen3vl_4b_fp8_scaled.safetensors",
        "vae/qwen_image_vae.safetensors", "loras/krea2_retroanime.safetensors",
    ]
    if engine == "both":
        filenames += [
            "split_files/diffusion_models/anima-base-v1.0.safetensors",
            "split_files/text_encoders/qwen_3_06b_base.safetensors",
        ]
    assert sorted(downloaded) == sorted(filenames)
    model_dir = drive / "ComfyUI_Models" if mounted else comfy_dir / "models"
    assert all((model_dir / name.removeprefix("split_files/")).is_file() for name in downloaded)
    exec_step(download)
    assert len(downloaded) == len(filenames)

    exec_step(f"launch_comfy_server({engine!r})")
    launch.assert_called_once()
    name, args = launch.call_args.args
    assert name == "comfyui" and launch.call_args.kwargs["cwd"] == comfy_dir
    output_dir = drive / "ComfyUI_Output" if mounted else comfy_dir / "output"
    assert output_dir.is_dir()
    assert args[args.index("--output-directory") + 1] == output_dir
    if mounted:
        model_config = args[args.index("--extra-model-paths-config") + 1]
        assert f"  base_path: {model_dir}\n" in model_config.read_text(encoding="utf-8")
        assert args[-2:] == ["--disable-dynamic-vram", "--lowvram"]
    else:
        assert "--extra-model-paths-config" not in args and "--lowvram" not in args
    wait.assert_called_once_with(runtime.COMFY_ORIGIN, "comfyui", 300)


@pytest.mark.parametrize("running", [True, False])
def test_vm_startup_error_includes_last_25_log_lines(tmp_path, monkeypatch, running):
    monkeypatch.setattr(runtime, "STATE_DIR", tmp_path)
    monkeypatch.setattr(runtime, "running_pid", lambda name: 42 if running else None)
    monkeypatch.setattr(runtime, "probe", lambda *args: (0, None))
    monkeypatch.setattr(runtime, "time", SimpleNamespace(
        monotonic=iter([0, 1, 3]).__next__, sleep=lambda seconds: None,
    ))
    (tmp_path / "comfyui.log").write_text(STARTUP_LOG, encoding="utf-8")
    with pytest.raises(RuntimeError, match="startup timed out" if running else "exited") as exc:
        runtime.wait_stats(runtime.COMFY_ORIGIN, "comfyui", 2)
    assert str(exc.value).splitlines()[-25:] == STARTUP_LOG.splitlines()[-25:]


def fake_proc(tmp_path, monkeypatch, *, started=5678, state="S"):
    monkeypatch.setattr(runtime, "STATE_DIR", tmp_path)
    monkeypatch.setattr(runtime, "TUNNEL_FILE", tmp_path / "tunnel.json")
    monkeypatch.setattr(runtime, "PROC_DIR", tmp_path / "proc")
    stat = runtime.PROC_DIR / "4321" / "stat"
    stat.parent.mkdir(parents=True)
    # Use a process name containing a space and ')' to verify the stat parser.
    fields = [state, "1", "4321", "4321", *(["0"] * 15), str(started)]
    stat.write_text("4321 (some ) program) " + " ".join(fields), encoding="ascii")
    return stat


def test_vm_launch_uses_forked_session_and_records_daemon_pid(tmp_path, monkeypatch):
    fake_proc(tmp_path, monkeypatch)
    pid_file = tmp_path / "comfyui.pid"
    pid_file.write_text("9999 123\n", encoding="ascii")

    def run(command, **options):
        assert not pid_file.exists()
        assert command[:4] == ["setsid", "-f", sys.executable, "-c"]
        assert command[5:] == [str(pid_file), sys.executable, "main.py"]
        assert options["cwd"] == tmp_path
        assert options["env"] == {"CUSTOM": "value", "PYTHONUNBUFFERED": "1"}
        assert options["close_fds"] and options["check"]
        assert options["stdin"] == subprocess.DEVNULL
        assert options["stderr"] == subprocess.STDOUT
        options["stdout"].write(b"recorded output\n")
        pid_file.write_text("4321 5678\n", encoding="ascii")

    monkeypatch.setattr(runtime.subprocess, "run", run)
    runtime.launch("comfyui", [sys.executable, Path("main.py")], cwd=tmp_path, env={"CUSTOM": "value"})
    assert runtime.running_pid("comfyui") == 4321
    assert (tmp_path / "comfyui.log").read_text(encoding="utf-8") == "recorded output\n"
    with pytest.raises(RuntimeError, match="already running"):
        runtime.launch("comfyui", [sys.executable, "main.py"])


@pytest.mark.parametrize(("started", "state"), [(5678, "S"), (7777, "S"), (5678, "Z")])
def test_vm_stop_uses_pid_file_and_ignores_stale_or_zombie_pid(tmp_path, monkeypatch, started, state):
    stat = fake_proc(tmp_path, monkeypatch, started=started, state=state)
    pid_file = tmp_path / "comfyui.pid"
    pid_file.write_text("4321 5678\n", encoding="ascii")
    runtime.TUNNEL_FILE.touch()
    kill = MagicMock(side_effect=lambda *_: stat.unlink())
    monkeypatch.setattr(runtime.os, "kill", kill)
    monkeypatch.setattr(runtime.signal, "SIGKILL", 9, raising=False)
    runtime.stop_services()
    if started == 5678 and state == "S":
        kill.assert_called_once_with(4321, signal.SIGTERM)
    else:
        kill.assert_not_called()
    assert not pid_file.exists()
    assert not runtime.TUNNEL_FILE.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows console hiding flags")
def test_open_ssh_windows_hides_console_and_wmi_fallback(machine, monkeypatch):
    proc = cli.open_ssh("comfyui")
    assert proc.pid == 9274
    _, kwargs = machine.calls[-1]
    flags = kwargs["creationflags"]
    assert flags & subprocess.CREATE_NO_WINDOW
    assert flags & subprocess.CREATE_NEW_PROCESS_GROUP
    assert flags & subprocess.CREATE_BREAKAWAY_FROM_JOB
    assert not (flags & subprocess.DETACHED_PROCESS)
    assert kwargs["startupinfo"].dwFlags & subprocess.STARTF_USESHOWWINDOW
    assert kwargs["startupinfo"].wShowWindow == subprocess.SW_HIDE

    # Verify WMI fallback passes hidden Win32_ProcessStartup and runs powershell silently.
    wmi_calls = []

    def deny_popen(*args, **kwargs):
        raise PermissionError("breakaway denied")

    def fake_wmi_run(command, **kwargs):
        wmi_calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, "43210\n", "")

    monkeypatch.setattr(cli.subprocess, "Popen", deny_popen)
    monkeypatch.setattr(cli.subprocess, "run", fake_wmi_run)
    wmi_proc = cli.open_ssh("comfyui")
    assert wmi_proc.pid == 43210
    assert len(wmi_calls) == 1
    ps_cmd, ps_kwargs = wmi_calls[0]
    assert ps_cmd[0] == "powershell"
    assert "Win32_ProcessStartup" in ps_cmd[-1]
    assert "ShowWindow = [uint16]0" in ps_cmd[-1]
    assert "0x08000200" in ps_cmd[-1]
    assert ps_kwargs["creationflags"] == subprocess.CREATE_NO_WINDOW
    assert "COLAB_SSH_CMDLINE" in ps_kwargs["env"]
    assert "COLAB_SSH_CWD" in ps_kwargs["env"]
