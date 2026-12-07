"""Ponto de entrada: ``python run.py <comando>`` (ver ``python run.py -h``)."""
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from cavegraph.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
