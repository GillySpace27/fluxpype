"""Run Plumber like an app on macOS: a launchd agent or launcher .app keeps it one click away.

`flux-plumb --install` writes ~/Library/LaunchAgents/<LABEL>.plist and loads it. launchd does not read
shell profiles, so the agent records the PATH and PERL5LIB of the shell that ran --install (the one in
which FLUX works). <home>/install.json keeps what was installed, for --status and --uninstall.
`flux-plumb --install-app` builds ~/Applications/Plumber.app, which starts the backend (if needed) and
opens the frontend in one click, and registers the `plumber://start` URL scheme so the offline page can
start the server directly.
"""

import json
import os
import plistlib
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional

LABEL = "com.gillyspace27.fluxpype.plumber"
APP_BUNDLE_ID = "com.gillyspace27.fluxpype.plumber.launcher"
APP_NAME = "Plumber"
URL_SCHEME = "plumber"
CAPTURED_ENV = ("PATH", "PERL5LIB", "PDLLIB", "FLUX_PLUMBER_PYTHON", "LANG")


def plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def app_bundle_path() -> Path:
    return Path.home() / "Applications" / f"{APP_NAME}.app"


def chrome_pwa_path() -> Path:
    return Path.home() / "Applications" / "Chrome Apps.localized" / "Fluxpype Plumber.app"


def install_record_path(home: Path) -> Path:
    return Path(home) / "install.json"


def app_record_path(home: Path) -> Path:
    return Path(home) / "app.json"


def _read_json_record(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_install_record(home: Path) -> Optional[Dict[str, Any]]:
    return _read_json_record(install_record_path(home))


def read_app_record(home: Path) -> Optional[Dict[str, Any]]:
    return _read_json_record(app_record_path(home))


def installed_python(home: Path) -> Optional[str]:
    """The job interpreter recorded by --install or --install-app, so a hand-started Plumber matches."""
    for rec in (read_install_record(home), read_app_record(home)):
        py = rec.get("python") if rec else None
        if isinstance(py, str) and os.access(py, os.X_OK):
            return py
    return None


def agent_argv(python: str, home: Path, port: int, job_python: Optional[str], config: Optional[str]) -> List[str]:
    argv = [python, "-m", "fluxpype.plumber.cli", "--headless", "--home", str(home), "--port", str(port)]
    if job_python:
        argv += ["--python", job_python]
    if config:
        argv += ["--config", config]
    return argv


def build_plist(argv: List[str], env: Dict[str, str], workdir: str, home: Path) -> bytes:
    return plistlib.dumps(
        {
            "Label": LABEL,
            "ProgramArguments": argv,
            "EnvironmentVariables": env,
            "WorkingDirectory": workdir,
            "RunAtLoad": True,
            # restart after a crash, not after a clean stop (flux-plumb --stop) or "already running" (exit 3)
            "KeepAlive": {"SuccessfulExit": False},
            "ThrottleInterval": 30,
            "ProcessType": "Interactive",
            "StandardOutPath": str(Path(home) / "launchd.log"),
            "StandardErrorPath": str(Path(home) / "launchd.log"),
        }
    )


def _launchctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True)


def _domain() -> str:
    return f"gui/{os.getuid()}"


def _wait_for_server(home: Path, timeout: float = 20.0) -> Optional[dict]:
    from .cli import read_server_json
    from .launcher import process_alive

    end = time.time() + timeout
    while time.time() < end:
        info = read_server_json(home)
        if info and process_alive(info.get("pid"), info.get("pid_start")):
            return info
        time.sleep(0.3)
    return None


def install(args, home: Path) -> int:
    from . import paths
    from .cli import DEMO_PORT, REAL_PORT, browser_url, lock_is_held, stop_running

    if sys.platform != "darwin":
        print("--install sets up a macOS launchd agent; on Linux use a systemd user service", file=sys.stderr)
        return 2
    if args.demo:
        print("the demo is not installed as a login item; start it by hand with flux-plumb --demo", file=sys.stderr)
        return 2
    port = args.port or REAL_PORT
    if port == DEMO_PORT:
        print(f"port {DEMO_PORT} is the demo's default; pick another", file=sys.stderr)
        return 2
    job_python = args.python or os.environ.get("FLUX_PLUMBER_PYTHON")
    if job_python:
        # keep virtualenv symlinks intact: Path.resolve() follows bin/python to the base interpreter and drops pyvenv.cfg
        job_python = os.path.abspath(os.path.expanduser(job_python))
        if not os.access(job_python, os.X_OK):
            print(f"--python {job_python} is not an executable file", file=sys.stderr)
            return 2
    else:
        print(
            "note: no --python given, so FLUX jobs will run on this interpreter "
            f"({sys.executable}); it needs the science stack",
            file=sys.stderr,
        )
    config = str(Path(args.config).expanduser().resolve()) if args.config else None
    env = {k: os.environ[k] for k in CAPTURED_ENV if os.environ.get(k)}
    env["FLUX_PLUMBER_HOME"] = str(home)
    argv = agent_argv(sys.executable, home, port, job_python, config)
    workdir = str(paths.checkout_root())

    # one Plumber per home: hand over from a hand-started one (its detached jobs keep running)
    if lock_is_held(home):
        print("stopping the Plumber that is running now; the agent takes over")
        if stop_running(home) != 0:
            print("could not stop it; stop it yourself and run --install again", file=sys.stderr)
            return 1
    _launchctl("bootout", f"{_domain()}/{LABEL}")  # an older version of the agent, if any
    target = plist_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(build_plist(argv, env, workdir, home))
    r = _launchctl("bootstrap", _domain(), str(target))
    if r.returncode != 0:
        print(f"launchctl bootstrap failed: {(r.stderr or r.stdout).strip()}", file=sys.stderr)
        return 1
    record = {
        "label": LABEL,
        "plist": str(target),
        "argv": argv,
        "python": job_python,
        "port": port,
        "env": env,
        "installed": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    install_record_path(home).write_text(json.dumps(record, indent=2), encoding="utf-8")
    info = _wait_for_server(home)
    if not info:
        print(f"the agent is loaded but Plumber did not come up; see {home}/launchd.log and {home}/server.log")
        return 1
    print(f"Plumber runs at {browser_url(info)} and starts at login.")
    print("Add it to the Dock: open that address, then Safari > File > Add to Dock, or Chrome > Install app.")
    print("Sign this browser in once with: flux-plumb --open")
    return 0


def uninstall(home: Path) -> int:
    if sys.platform != "darwin":
        print("--uninstall removes the macOS launchd agent; nothing to do here", file=sys.stderr)
        return 2
    r = _launchctl("bootout", f"{_domain()}/{LABEL}")
    removed = False
    if plist_path().exists():
        plist_path().unlink()
        removed = True
    try:
        install_record_path(home).unlink()
    except OSError:
        pass
    if r.returncode != 0 and not removed:
        print("no Plumber agent was installed")
        return 1
    print("removed the Plumber agent; Plumber has stopped (running jobs keep running)")
    return 0


def _applescript_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def build_applescript(python: str, home: Path) -> str:
    """AppleScript source for Plumber.app: click starts backend + opens UI; plumber://start starts backend only."""
    log = shlex.quote(str(Path(home) / "launcher-app.log"))
    base = f"{shlex.quote(python)} -m fluxpype.plumber.cli --launch --home {shlex.quote(str(home))}"
    cmd_run = _applescript_escape(f"{base} </dev/null >>{log} 2>&1")
    cmd_url = _applescript_escape(f"{base} --no-browser </dev/null >>{log} 2>&1 &")
    return (
        "on run\n"
        f'    do shell script "{cmd_run}"\n'
        "end run\n"
        "\n"
        "on open location theURL\n"
        f'    if theURL is "{URL_SCHEME}://start" or theURL starts with "{URL_SCHEME}://start?" '
        f'or theURL starts with "{URL_SCHEME}://start/" then\n'
        f'        do shell script "{cmd_url}"\n'
        "    end if\n"
        "end open location\n"
    )


def _icon_png_path() -> Optional[Path]:
    here = Path(__file__).resolve().parent
    for rel in ("web/public/icons/icon-512.png", "web/dist/icons/icon-512.png"):
        cand = here / rel
        if cand.is_file():
            return cand
    return None


def _build_icns(src_png: Path, dst_icns: Path) -> bool:
    """Build a multi-resolution macOS .icns from a 512px PNG using built-in sips and iconutil."""
    with tempfile.TemporaryDirectory() as tmp:
        iconset = Path(tmp) / "Plumber.iconset"
        iconset.mkdir()
        sizes = [
            ("icon_16x16.png", 16),
            ("icon_16x16@2x.png", 32),
            ("icon_32x32.png", 32),
            ("icon_32x32@2x.png", 64),
            ("icon_128x128.png", 128),
            ("icon_128x128@2x.png", 256),
            ("icon_256x256.png", 256),
            ("icon_256x256@2x.png", 512),
            ("icon_512x512.png", 512),
        ]
        for name, px in sizes:
            r = subprocess.run(
                ["sips", "-z", str(px), str(px), str(src_png), "--out", str(iconset / name)],
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                return False
        r = subprocess.run(
            ["iconutil", "-c", "icns", str(iconset), "-o", str(dst_icns)], capture_output=True, text=True
        )
        return r.returncode == 0


def _patch_app_plist(plist_file: Path) -> None:
    data = plistlib.loads(plist_file.read_bytes())
    data["CFBundleIdentifier"] = APP_BUNDLE_ID
    data["CFBundleName"] = APP_NAME
    data["CFBundleDisplayName"] = APP_NAME
    data["LSUIElement"] = True
    # osacompile writes CFBundleIconName=applet + Assets.car, which override applet.icns on modern macOS
    data.pop("CFBundleIconName", None)
    data["CFBundleIconFile"] = "applet"
    data["CFBundleURLTypes"] = [
        {
            "CFBundleURLName": "Fluxpype Plumber Launcher",
            "CFBundleURLSchemes": [URL_SCHEME],
        }
    ]
    plist_file.write_bytes(plistlib.dumps(data))


def _register_app_bundle(bundle: Path) -> None:
    lsreg = "/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
    if os.access(lsreg, os.X_OK):
        subprocess.run([lsreg, "-f", str(bundle)], capture_output=True, text=True)


def install_app(args, home: Path) -> int:
    """Create ~/Applications/Plumber.app to launch backend+frontend and handle plumber://start."""
    from . import paths
    from .cli import DEMO_PORT, REAL_PORT

    if sys.platform != "darwin":
        print("--install-app creates a macOS .app launcher; nothing to do off macOS", file=sys.stderr)
        return 2
    if args.demo:
        print("the demo is not installed as a launcher app; start it with flux-plumb --demo", file=sys.stderr)
        return 2
    port = args.port or REAL_PORT
    if port == DEMO_PORT:
        print(f"port {DEMO_PORT} is the demo's default; pick another", file=sys.stderr)
        return 2
    job_python = args.python or os.environ.get("FLUX_PLUMBER_PYTHON") or installed_python(home)
    if job_python:
        # keep virtualenv symlinks intact: Path.resolve() follows bin/python to the base interpreter and drops pyvenv.cfg
        job_python = os.path.abspath(os.path.expanduser(job_python))
        if not os.access(job_python, os.X_OK):
            print(f"--python {job_python} is not an executable file", file=sys.stderr)
            return 2
    config = str(Path(args.config).expanduser().resolve()) if args.config else None
    env = {k: os.environ[k] for k in CAPTURED_ENV if os.environ.get(k)}
    env["FLUX_PLUMBER_HOME"] = str(home)
    argv = agent_argv(sys.executable, home, port, job_python, config)
    workdir = str(paths.checkout_root())

    bundle = app_bundle_path()
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / bundle.name
        script_path = Path(tmp) / "launcher.applescript"
        script_path.write_text(build_applescript(sys.executable, home), encoding="utf-8")
        r = subprocess.run(["osacompile", "-o", str(staged), str(script_path)], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"osacompile failed: {(r.stderr or r.stdout).strip()}", file=sys.stderr)
            return 1
        _patch_app_plist(staged / "Contents" / "Info.plist")
        icon_png = _icon_png_path()
        if icon_png and _build_icns(icon_png, staged / "Contents" / "Resources" / "applet.icns"):
            assets_car = staged / "Contents" / "Resources" / "Assets.car"
            if assets_car.exists():
                assets_car.unlink()
        subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(staged)], capture_output=True, text=True)
        if bundle.exists():
            shutil.rmtree(bundle)
        shutil.move(str(staged), str(bundle))

    _register_app_bundle(bundle)
    record = {
        "bundle": str(bundle),
        "bundle_id": APP_BUNDLE_ID,
        "scheme": f"{URL_SCHEME}://start",
        "argv": argv,
        "python": job_python,
        "port": port,
        "workdir": workdir,
        "env": env,
        "installed": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    home.mkdir(parents=True, exist_ok=True)
    app_record_path(home).write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Installed launcher app at {bundle}")
    print(f"Registered {URL_SCHEME}://start so the offline page can start Plumber directly.")
    return 0


def uninstall_app(home: Path) -> int:
    if sys.platform != "darwin":
        print("--uninstall-app removes the macOS launcher app; nothing to do here", file=sys.stderr)
        return 2
    removed = False
    bundle = app_bundle_path()
    if bundle.exists():
        shutil.rmtree(bundle)
        removed = True
    try:
        app_record_path(home).unlink()
        removed = True
    except OSError:
        pass
    if not removed:
        print("no Plumber launcher app was installed")
        return 1
    print(f"removed {bundle}")
    return 0


def _open_frontend(home: Path, info: dict) -> None:
    from .cli import REAL_PORT, browser_url

    pwa = chrome_pwa_path()
    if sys.platform == "darwin" and pwa.exists() and info.get("port") == REAL_PORT:
        r = subprocess.run(["open", "-a", str(pwa)], capture_output=True, text=True)
        if r.returncode == 0:
            return
    token = None
    try:
        token = (Path(home) / "token").read_text(encoding="utf-8").strip()
    except OSError:
        pass
    webbrowser.open(browser_url(info, token))


def launch(args, home: Path) -> int:
    """Ensure the Plumber backend is running for `home`, then open the frontend unless --no-browser."""
    from . import paths
    from .cli import REAL_PORT, lock_is_held, read_server_json
    from .launcher import process_alive

    home.mkdir(parents=True, exist_ok=True)
    info = read_server_json(home)
    if not (info and process_alive(info.get("pid"), info.get("pid_start"))):
        if not lock_is_held(home):
            rec = read_app_record(home) or read_install_record(home) or {}
            argv = rec.get("argv")
            if not (isinstance(argv, list) and argv and os.access(argv[0], os.X_OK)):
                port = args.port or rec.get("port") or REAL_PORT
                job_python = args.python or os.environ.get("FLUX_PLUMBER_PYTHON") or installed_python(home)
                config = str(Path(args.config).expanduser().resolve()) if args.config else None
                argv = agent_argv(sys.executable, home, port, job_python, config)
            env = dict(os.environ)
            for k, v in (rec.get("env") or {}).items():
                if isinstance(k, str) and isinstance(v, str):
                    env[k] = v
            env["FLUX_PLUMBER_HOME"] = str(home)
            workdir = (
                rec.get("workdir")
                if isinstance(rec.get("workdir"), str) and os.path.isdir(rec["workdir"])
                else str(paths.checkout_root())
            )
            with open(home / "server.log", "ab") as log:
                subprocess.Popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    start_new_session=True,
                    cwd=workdir,
                    env=env,
                )
        info = _wait_for_server(home, timeout=20.0)
        if not info:
            print(f"Plumber did not come up within 20 s; see {home}/server.log", file=sys.stderr)
            return 1

    if not args.no_browser:
        _open_frontend(home, info)
    return 0


def status_lines(home: Path) -> List[str]:
    from .cli import browser_url, read_server_json
    from .launcher import process_alive

    out = []
    info = read_server_json(home)
    if info and process_alive(info.get("pid"), info.get("pid_start")):
        kind = "demo" if info.get("demo") else "real"
        out.append(f"running: {browser_url(info)} ({kind}, pid {info.get('pid')}, since {info.get('started')})")
    else:
        out.append(f"not running for {home}")
    rec = read_install_record(home)
    if sys.platform == "darwin":
        loaded = _launchctl("print", f"{_domain()}/{LABEL}").returncode == 0
        out.append(f"launchd agent: {'loaded' if loaded else 'not loaded'} ({plist_path()})")
        bundle = app_bundle_path()
        if bundle.exists():
            out.append(f"launcher app: {bundle} ({URL_SCHEME}://start)")
    if rec:
        out.append(f"installed {rec.get('installed')}: jobs run {rec.get('python') or 'on the Plumber interpreter'}")
        missing = [p for p in [rec.get("argv", [None])[0], rec.get("python")] if p and not os.access(p, os.X_OK)]
        for p in missing:
            out.append(f"WARNING: {p} no longer exists; rerun flux-plumb --install")
        path_dirs = (rec.get("env") or {}).get("PATH", "").split(os.pathsep)
        perl = next((str(Path(d) / "perl") for d in path_dirs if d and (Path(d) / "perl").is_file()), None)
        out.append(f"perl for jobs: {perl or 'not found on the recorded PATH'}")
    else:
        out.append("not installed as a login item (flux-plumb --install)")
    return out


def print_status(home: Path) -> int:
    for line in status_lines(home):
        print(line)
    return 0
