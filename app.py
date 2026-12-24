"""Cloud-ready root Streamlit entrypoint for Kinesis AI — Body Language Analysis.

Delegates execution cleanly to `app/streamlit_app.py` so both of these work
identically on local machines (Windows/macOS/Linux) and Streamlit Community Cloud:
    streamlit run app.py
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TARGET_SCRIPT = PROJECT_ROOT / "app" / "streamlit_app.py"
if not TARGET_SCRIPT.is_file():
    raise FileNotFoundError(f"Streamlit dashboard script not found: {TARGET_SCRIPT}")

runpy.run_path(str(TARGET_SCRIPT), run_name="__main__")
