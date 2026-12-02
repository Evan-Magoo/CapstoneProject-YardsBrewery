"""Launch the inspection station and its optional browser dashboard."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Start can inspection. Camera and inspection options are forwarded."
    )
    parser.add_argument("--dashboard", action="store_true", help="Also start Streamlit.")
    options, inspection_args = parser.parse_known_args()

    root = Path(__file__).resolve().parent
    inspection = root / "can_inspection_dual_rim_capture.py"
    dashboard_app = root / "streamlit_app.py"
    if not inspection.is_file() or (options.dashboard and not dashboard_app.is_file()):
        parser.error("Place the Poetry setup files in the original capstone project folder.")

    # Use the interpreter paired with the Pi's native HailoRT installation.
    pi_python = os.environ.get("YARDS_PI_PYTHON", "/usr/bin/python3")
    try:
        subprocess.run(
            [pi_python, "-c", "import cv2; import numpy; import hailo_platform"],
            cwd=root,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        parser.exit(1, f"Check that {pi_python} can import OpenCV, NumPy, and HailoRT.\n")

    dashboard = None
    try:
        if options.dashboard:
            dashboard = subprocess.Popen(
                [sys.executable, "-m", "streamlit", "run", str(dashboard_app),
                 "--server.address=127.0.0.1", "--server.headless=true"],
                cwd=root,
                start_new_session=True,
            )
        return subprocess.call([pi_python, str(inspection), *inspection_args], cwd=root)
    except KeyboardInterrupt:
        return 130
    finally:
        if dashboard is not None and dashboard.poll() is None:
            dashboard.terminate()
            try:
                dashboard.wait(timeout=5)
            except subprocess.TimeoutExpired:
                dashboard.kill()
                dashboard.wait()
