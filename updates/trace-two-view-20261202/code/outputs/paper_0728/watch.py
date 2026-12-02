"""Refresh summary cells while the local experiment queue is active."""
from pathlib import Path
import subprocess
import sys
import time

out = Path(__file__).resolve().parent
while True:
    subprocess.run([sys.executable, str(out/"table1.py")], check=True)
    if (out/"queue_outcome.json").exists():
        break
    time.sleep(45)
