"""Rebuild glass_points Cycles references and CLI fixtures. Use --export to reuse matching references."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scene
from glass_regenerate import regenerate

if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--export"]):
        sys.exit(__doc__)
    regenerate(scene, Path(__file__).resolve().parent, sys.argv[1:] == ["--export"])
