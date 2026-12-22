"""Draws all paper figures into ../Figures."""
import re
import runpy
from pathlib import Path

for script in sorted(Path(__file__).resolve().parent.glob("figure*.py"), key=lambda p: int(re.findall(r"\d+", p.name)[0])):
    runpy.run_path(str(script), run_name="__main__")
