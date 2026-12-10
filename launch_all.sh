#!/usr/bin/env bash
# Run as the normal desktop user on the Pi (not sudo).
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "$0")")"
export YARDS_METRICS_DB="${YARDS_METRICS_DB:-$PWD/inspections.db}"
export YARDS_HEF="${YARDS_HEF:-$PWD/can_grading_model.hef}"
PY="$PWD/.venv/bin/python"
[[ -x "$PY" ]] || { echo 'Run ./setup.sh first.' >&2; exit 1; }
# Python supervisor owns the lock; subprocesses never inherit it.
exec "$PY" -c '
import fcntl, os, pathlib, signal, socket, subprocess, sys, time
root = pathlib.Path.cwd()
lockpath = root / "shared_data" / "launch.lock"
lockpath.parent.mkdir(parents=True, exist_ok=True)
lock = open(lockpath, "a+")
args = sys.argv[1:]

def identity(pid):
    try:
        return pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None

if args == ["--stop"]:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.seek(0)
        fields = lock.read().split()
        if len(fields) != 2 or not fields[0].isdigit() or identity(int(fields[0])) != fields[1]:
            sys.exit("Cannot identify launcher safely. Check: pgrep -af launch_all.sh")
        pid = int(fields[0])
        os.kill(pid, signal.SIGTERM)
        print(f"Shutdown requested (launcher PID {pid}).", flush=True)
        for _ in range(250):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                print("All launcher-managed processes stopped.")
                sys.exit(0)
            except BlockingIOError:
                time.sleep(0.1)
        sys.exit("Shutdown still in progress; check remaining processes.")
    else:
        print("No active launcher.")
        sys.exit(0)

try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit("Another launcher is already running. Use ./launch_all.sh --stop")
lock.seek(0); lock.truncate(); lock.write(f"{os.getpid()} {identity(os.getpid())}\n"); lock.flush()
children = []
requested = None

def request_stop(sig, frame):
    global requested
    requested = sig

for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    signal.signal(sig, request_stop)

def start(name, arguments):
    if requested is not None:
        raise SystemExit(128 + requested)
    p = subprocess.Popen([sys.executable, *arguments], start_new_session=True, close_fds=True)
    children.append((name, p))
    return p

def send(p, sig):
    if p.poll() is None:
        try: os.killpg(p.pid, sig)
        except ProcessLookupError: pass

def wait_until(seconds):
    deadline = time.monotonic() + seconds
    while any(p.poll() is None for _, p in children) and time.monotonic() < deadline:
        time.sleep(0.1)

try:
    dashboards_only = "--dashboards-only" in args
    if dashboards_only: args = [arg for arg in args if arg != "--dashboards-only"]
    no_streamlit = "--no-streamlit" in args
    if dashboards_only and no_streamlit:
        sys.exit("--dashboards-only and --no-streamlit cannot be combined.")
    if not no_streamlit:
        import streamlit, pandas, pyarrow
    if sys.version_info[:2] != (3,12):
        sys.exit("Python 3.12 required. Run ./setup.sh.")
    if not dashboards_only:
        if not pathlib.Path(os.environ["YARDS_HEF"]).is_file():
            sys.exit("Missing six-class HEF: " + os.environ["YARDS_HEF"])
        import cv2, numpy, lgpio, hailo_platform
    if not no_streamlit:
        for port in (8501,):
            with socket.socket() as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                try: s.bind(("0.0.0.0",port))
                except OSError as exc: sys.exit(f"Port {port} unavailable: {exc}")
        common = ["--server.address", "0.0.0.0", "--server.headless", "true"]
        start("Unified dashboard", ["-m", "streamlit", "run", "streamlit_app.py", *common, "--server.port", "8501"])
        print("Unified dashboard: http://localhost:8501", flush=True)
        print("LAN IP(s): " + subprocess.getoutput("hostname -I"), flush=True)
    else:
        print("Streamlit disabled; running inspection only.", flush=True)
    print("Stop: Ctrl+C, touch EXIT or Q in inspection window, or ./launch_all.sh --stop", flush=True)
    if not dashboards_only:
        start("Inspection", ["can_inspector.py", *args])
    while requested is None:
        ended = next(((name,p) for name,p in children if p.poll() is not None), None)
        if ended:
            name,p = ended
            print(f"{name} exited ({p.returncode}).", flush=True)
            sys.exit(p.returncode if p.returncode >= 0 else 128-p.returncode)
        time.sleep(0.1)
    sys.exit(128 + requested)
except ImportError as exc:
    sys.exit(f"Dependency check failed: {exc}. Check .venv and requirements.txt.")
finally:
    if children:
        print("Stopping inspection and dashboards...", flush=True)
        for name,p in children:
            send(p, signal.SIGINT if name == "Inspection" else signal.SIGTERM)
        wait_until(15)
        for _,p in children: send(p, signal.SIGTERM)
        wait_until(3)
        for name,p in children:
            if p.poll() is None:
                print(f"Force-stopping {name} after timeout.", flush=True)
                send(p, signal.SIGKILL)
        wait_until(3)
        if any(p.poll() is None for _,p in children):
            print("Warning: a process could not be stopped; check before restarting.", file=sys.stderr)
        else:
            print("Shutdown complete.", flush=True)
    lock.seek(0); lock.truncate(); lock.flush(); lock.close()
' "$@"
