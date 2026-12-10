#!/usr/bin/env bash
# One environment for Hailo inspection and both Streamlit dashboards.
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "$0")")"
BASE_PY="${YARDS_BASE_PY:-python3.12}"
PY="$PWD/.venv/bin/python"
command -v "$BASE_PY" >/dev/null || { echo 'Python 3.12 is required.' >&2; exit 1; }
"$BASE_PY" -c 'import sys; assert sys.version_info[:2] == (3,12)'
# Keep native HailoRT/driver packages intact and expose system Python bindings.
if [[ ! -x "$PY" ]]; then
  "$BASE_PY" -m venv --system-site-packages .venv || {
    echo 'Install Ubuntu python3.12-venv and retry: sudo apt install python3.12-venv' >&2; exit 1;
  }
fi
"$PY" -c 'import sys; assert sys.version_info[:2] == (3,12) and sys.prefix != sys.base_prefix'
if ! grep -qi '^include-system-site-packages *= *true' .venv/pyvenv.cfg; then
  "$BASE_PY" -m venv --system-site-packages .venv
fi
# Native Hailo bindings may be installed globally or supplied as a matching wheel.
if [[ -n ${YARDS_HAILORT_WHEEL:-} ]]; then
  "$PY" -m pip install --no-deps "$YARDS_HAILORT_WHEEL"
fi
"$PY" -m pip install -r requirements.txt
"$PY" - <<'PY'
import sys
import numpy, cv2, lgpio, streamlit, pandas, streamlit_autorefresh
try:
    from hailo_platform import (HEF, VDevice, HailoStreamInterface, InferVStreams,
                                ConfigureParams, InputVStreamParams, OutputVStreamParams, FormatType)
except ImportError as exc:
    raise SystemExit(f'HailoRT Python bindings unavailable: {exc}\nInstall the Python 3.12 ARM64 HailoRT wheel matching your installed runtime, then rerun:\nYARDS_HAILORT_WHEEL=/absolute/path/to/hailort.whl ./setup.sh')
print('All application imports OK:', sys.executable)
print('NumPy:', numpy.__version__, 'OpenCV:', cv2.__version__)
PY
if [[ ! -e /dev/hailo0 ]]; then
  echo 'WARNING: /dev/hailo0 not found; check installed Hailo-8 driver before inspection.' >&2
fi
echo 'Setup complete. Run ./launch_all.sh'
