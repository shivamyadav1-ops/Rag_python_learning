import os
import sys
from pathlib import Path

VENV_STREAMLIT = Path(__file__).resolve().parent.parent / ".venv" / "bin" / "streamlit"
VENV_PY = Path(__file__).resolve().parent.parent / ".venv" / "bin" / "python"

if VENV_PY.is_file() and sys.executable != str(VENV_PY) and VENV_STREAMLIT.is_file():
    print(f"[Auto-Redirect] Switching from {sys.executable} to {VENV_STREAMLIT}...")
    os.execv(str(VENV_STREAMLIT), [str(VENV_STREAMLIT), "run"] + sys.argv)

import streamlit as st
print(f"[Running App] Successfully running under: {sys.executable}")
st.write("Hello from correct python!")
