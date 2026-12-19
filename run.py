"""Run the Streamlit application from the repository root."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    raise SystemExit(subprocess.call(
        [sys.executable, "-m", "streamlit", "run", str(root / "app" / "main.py"), *sys.argv[1:]],
        cwd=root,
    ))
