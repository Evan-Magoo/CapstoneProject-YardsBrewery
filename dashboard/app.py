"""Compatibility entry point; launch only streamlit_app.py in normal use."""
from pathlib import Path
import runpy
import sys
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
runpy.run_path(str(root / "streamlit_app.py"), run_name="__main__")

