"""Fixed-seed panel blocker regression. Run with --renderer 'build/br-metal' or another CLI."""
import argparse
import math
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import residue_controls as R


def scenes():
    # Keep the M4 failing frame exactly, including its diagonal and CLI seed.
    src = R.scene(next(c for c in R.cases() if c["kind"] == "far"))
    yield "far", src
    lines = src.splitlines()[:-2]
    y, z = math.sqrt(.96), .2
    def v(x,h):
        return R.P.fmt((x, 2.49*y-z*h, 2.49*z+y*h))
    def emit(*tris):
        return "\n".join(lines + ["tri screen " + " ".join(t) for t in tris])+"\n"
    def rect(lo,hi):
        a,b,c,d = v(lo,-.1),v(hi,-.1),v(hi,.1),v(lo,.1)
        return [(a,b,c),(a,c,d)]
    a,b,c,d = v(-.1,-.1),v(.1,-.1),v(.1,.1),v(-.1,.1)
    yield "rebase", emit((b,c,a),(d,a,c))
    yield "flip", emit((a,b,d),(b,c,d))
    yield "one", emit((v(-.2,-.1),v(.2,-.1),v(0,.2)))
    yield "overlap", emit((a,b,c),(a,c,d),(a,b,d),(b,c,d))
    for gap in (0., .00001, .0001, .001, .01):
        yield f"gap-{gap:g}", emit(*rect(-.1,-gap/2), *rect(gap/2,.1))
    yield "clear", "\n".join(lines[:-1])+"\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--renderer", required=True)
    ap.add_argument("--seed", type=int, default=507344227)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        scene, frame = Path(td)/"input.br", Path(td)/"output.pfm"
        for name, text in scenes():
            scene.write_text(text)
            subprocess.run([*shlex.split(args.renderer),str(scene),str(frame),"192","256","128","2",str(args.seed)],
                           check=True, stdout=subprocess.DEVNULL)
            px = R.C.D.read_pfm(frame)
            E = R.P.stats([R.P.half_profiles(px)])["E"][0]
            print(f"{name} {E:.12g} {max(max(p) for p in px):.8g}", flush=True)
