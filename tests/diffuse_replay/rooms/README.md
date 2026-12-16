# Rooms pack (public, synthetic)

Frozen Cycles references for the rooms cases: `metrics.json` (masks, reference statistics and Cycles' own measured
errors and seconds per spp), `CASE.br` exports and the reference seed frames `seeds/CASE/SEED-16384.pfm`.
No Blender is needed to score.

```sh
python3 rooms_check.py . path/to/br --report rooms.json      # from this directory, inside a br checkout
```

`rooms_check.py` needs the repo's `tests/cycles_parity.py` (found in an enclosing `tests/`, or set `BR_TESTS`). It
checks `SHA256SUMS` first, then reports per case and ROI the bias against the reference and br's raw error and
measured wall time at each ladder spp, with Cycles' frozen values beside them at the same spp only. Nothing is
interpolated or extrapolated; times are wall-clock CLI calls on whatever machine runs the check.
