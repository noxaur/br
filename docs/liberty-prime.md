# Private scene comparisons

Keep Stillwater and Ascendant, references and logs local. Set `SCENES` to the folder containing both Liberty Prime blends.
Use Blender with Cycles, Python with NumPy and Pillow, and fresh output directories.

```sh
OUT=$(mktemp -d)
python3 tests/liberty_prime.py --scenes-dir "$SCENES" --work "$OUT/baseline" \
    --br build/br-metal --cycles-device CPU
```

```sh
python3 tests/liberty_prime.py --scenes-dir "$SCENES" --work "$OUT/replay" \
    --br build/br-metal --baseline "$OUT/baseline" --max-regression 0
```

Freeze the reference once. Match camera, aspect, exposure and bounce limits. CLI depth counts the first shaded hit.
The regression threshold applies to each scene's increase in relative L2. Inspect MAE and regional errors too. A single bright pixel can dominate L2.
