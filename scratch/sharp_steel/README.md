# Sharp steel cand2 (scratch, not for merge)

Base: b5b800b. src/ holds cand2 for CPU and CUDA:
- Stable GGX D: `nh^2*a2 + |n x h|^2`.
- Alpha floored at FLT_EPSILON (a2 = eps^2) on every backend.
- Ellipses go through the existing rect_mis estimator (area sample + VNDF sample).
- The GPU half-vector sampler computes sin^2 directly.

Grouped lights, continuation and sampling dimensions are unchanged. Metal compiles the same shared
helpers but is untested.

Scripts read public CLI images only. The scenes are generated public text. References are not included;
check them against refs.sha256 (`steel-8e9b49d-cycles-{original,edges}.json`, Mac Cycles CPU, 2 x 1024 spp).

Mac replay (from a checkout of this commit; outputs go to out/):

    make build/br build/br-metal && mkdir -p out && D=scratch/sharp_steel
    R=0,0.001,0.05,0.08,0.099,0.1,0.101,0.12,0.2
    # nine-point strip vs Cycles
    for b in br br-metal; do python3 -I $D/steel_roughness_diag.py render out/strip-$b.json --renderer build/$b --label $b --spp 1024 --seeds 2 --seed 20261217 --rough $R; done
    python3 -I $D/steel_roughness_diag.py compare steel-8e9b49d-cycles-original.json out/strip-br.json out/strip-br-metal.json
    python3 -I $D/steel_roughness_diag.py compare steel-8e9b49d-cycles-edges.json out/strip-br.json out/strip-br-metal.json
    # optional fresh Cycles CPU of the same nine points (independent of br)
    python3 -I $D/steel_roughness_diag.py cycles out/strip-cycles.json --spp 1024 --seeds 2 --seed 20261218 --rough $R
    # properties: Cycles grid + twins, ellipse, depth 1/3, media, shadow, small lamps, broad, multi
    python3 -I $D/vndf_props.py render out/p-cyc-br.json --renderer build/br --label br --only cycles --spp 1024 --seeds 2 --seed 20261217
    python3 -I $D/vndf_props.py render out/p-br.json --renderer build/br --label br --only ellipse,depth,media,shadow,thresh,broad,multi --seed 20261217
    python3 -I $D/vndf_props.py render out/p-metal.json --renderer build/br-metal --label metal --only ellipse,depth,media,shadow,thresh,broad,multi --seed 20261217
    python3 -I $D/vndf_props.py render out/p-metal-grouped.json --renderer "build/br-metal --grouped-lights" --label metal-grouped --match '^(cycles/rect/r0.(000|001|050|100)|ellipse/ellipse|thresh/rect|multi|broad)' --seed 20261217
    python3 -I $D/vndf_props.py check out/p-cyc-br.json --cycles steel-8e9b49d-cycles-original.json steel-8e9b49d-cycles-edges.json
    for f in p-br p-metal; do python3 -I $D/vndf_props.py check out/$f.json; done
    python3 -I $D/vndf_props.py compare out/p-br.json out/p-metal.json
    python3 -I $D/vndf_props.py compare out/p-metal.json out/p-metal-grouped.json

Known test-scene limits:
- The mesh-twin backing can leak at grazing angles (broad/panel and depth r .2, rows 0-3).
- The 256-triangle ellipse fan mesh twin is unreliable in f32 (about 0.2 % low on CUDA, base and candidate alike).

## Independent Cycles controls and grouped-light properties (added on top of cand2)

`cycles_controls.py` generates one public scene per case. It renders the scene in br (`render`), and also
builds the same scene directly in Cycles CPU with bpy, without going through the exporter (`cycles`). Both
write vndf_props-format JSON. The groups are:
- **mat:** metal, tint37 (metallic .37), dielectric, ms_metal and ms_tint37 (multiscatter), at r 0, .001,
  .05, .08, .1 and .2.
- **tiny:** squares at k .5, 1 and 2 x the bypass area, at r .001, .05 and .1.
- **mixed:** points, a spot, rectangles and an ellipse.

`grouped_props.py` builds mixed-light scenes (two full groups, and a partial third), plus occlusion and
1e30-power scale cases. It counts non-finite pixels. The sum of single-light renders serves as an
independent additive reference.

Mac (from a checkout of this commit):

    D=scratch/sharp_steel; mkdir -p out
    python3 -I $D/cycles_controls.py cycles out/cc-cycles.json --spp 1024 --seeds 2 --seed 20261219
    for b in br br-metal; do python3 -I $D/cycles_controls.py render out/cc-$b.json --renderer build/$b --label $b --spp 1024 --seeds 2 --seed 20261217; done
    python3 -I $D/cycles_controls.py render out/cc-metal-grouped.json --renderer "build/br-metal --grouped-lights" --label metal-grouped --only mixed,tiny --spp 1024 --seeds 2 --seed 20261217
    for f in br br-metal metal-grouped; do python3 -I $D/vndf_props.py compare out/cc-cycles.json out/cc-$f.json; done
    python3 -I $D/grouped_props.py render out/g-br.json --renderer build/br --label br --singles --seed 20261217
    python3 -I $D/grouped_props.py render out/g-metal-grouped.json --renderer "build/br-metal --grouped-lights" --label metal-grouped --seed 20261217
    python3 -I $D/grouped_props.py check out/g-br.json
    python3 -I $D/grouped_props.py additive out/g-br.json out/g-metal-grouped.json

Selection options: `--only GROUP[,..]`, `--match REGEX`, `cycles_controls.py list`.

## cand4: grouped extraction, Metal ellipse, f32 overflow (on top of the controls)

- **Grouped (CUDA and Metal):** an eligible rectangle or ellipse on a principled hit uses the same per-hit
  `principledRectMis` test as exhaustive rendering. It leaves the group's candidate set and gets the
  exhaustive area+VNDF term once, from the same area pair (dim, +128) and bounce pair. It is never picked or
  traced again. The remaining lights in the group are picked as before. The sample sequence and dispatch
  are unchanged.
- **Metal exhaustive:** ellipses (light.w 2) now get the area+VNDF term, with area pi/4 |u x v| and the
  ellipse intersection test. One macro, `BR_RECT_TERM`, serves both the exhaustive and grouped loops.
  Metal is not built or tested on pc4.
- **f32 overflow:**
  - Area and VNDF terms, and the exhaustive standard principled term, keep their old product for normal
    inputs.
  - CUDA: when that product reaches 2^115 or is non-finite (`hugeTerm`), the exact product of T*f, power,
    geometry and media T is added to L instead.
  - Metal: the same is decided by `hugeFactors` on the factors and added through `lightTermInto`.
  - Terminal accumulation (the per-pixel sum and mean of samples) is untouched.
- **Diagnostics:** profiles keep 9 significant digits instead of 7 decimals. `overflow_props.py` adds a
  raw-pixel fixed-seed proportionality check: never NaN, finite within 1e-4 relative when x * pixel(power
  1) fits in f32, +inf when it does not. Each case runs at spp 1 and spp 16, and pass or failure is reported
  for each sample count separately. A standalone spp 1 render uses a different sample mask from an spp 16
  render, so a pass at spp 1 does not attribute an spp 16 failure to any particular stage. An unexpected
  +inf at spp 16 has two possible mechanisms. Both were seen in M4 `--sample-range` replays:
  - **A single sample beyond float32 range, with a representable mean.** This covered all 1,152 failing
    channels on exhaustive rect r .001, and 27,707 of the 29,640 on grouped rect r .1.
  - **Only finite samples whose per-pixel sum exceeds FLT_MAX, with a representable mean.** This covered
    the other 1,933 grouped channels.

  The final-pixel check cannot tell these apart; per-sample replays can.

M4 replay (Metal; from a checkout of this commit):

    make build/br build/br-metal && D=scratch/sharp_steel && mkdir -p out && S=20261217
    # the reported M4 failure: exhaustive mirror ellipse (was E .0003 vs CPU 137.184)
    for b in br br-metal; do python3 -I $D/vndf_props.py render out/ell-$b.json --renderer build/$b --label $b --match '^ellipse/ellipse/r0.(000|050|100)|^cycles/rect/r0.(000|001)' --spp 128 --seeds 4 --seed $S; done
    python3 -I $D/vndf_props.py render out/ell-metal-grouped.json --renderer "build/br-metal --grouped-lights" --label metal-grouped --match '^ellipse/ellipse/r0.(000|050|100)|^cycles/rect/r0.(000|001)' --spp 128 --seeds 4 --seed $S
    python3 -I $D/vndf_props.py compare out/ell-br.json out/ell-br-metal.json
    python3 -I $D/vndf_props.py compare out/ell-br.json out/ell-metal-grouped.json
    # overflow regression (raw pixels), exhaustive and grouped
    for r in "build/br-metal" "build/br-metal --grouped-lights" "build/br"; do python3 -I $D/overflow_props.py render "out/ovf-$(echo $r | tr ' /' '__').json" --renderer "$r" --label "$r" --seed $S; done
    for f in out/ovf-*.json; do python3 -I $D/overflow_props.py check $f; done
    # mixed grouped lights vs exhaustive and the CPU additive reference
    python3 -I $D/grouped_props.py render out/g-cpu.json --renderer build/br --label cpu --singles --match '^(mix/steel/r0.(001|100)|mix/tint37/r0.100|mix9/steel/r0.050|occl/steel/r0.001|huge)' --spp 128 --seed $S
    for r in "build/br-metal" "build/br-metal --grouped-lights"; do python3 -I $D/grouped_props.py render "out/g-$(echo $r | tr ' /' '__').json" --renderer "$r" --label "$r" --spp 128 --seed $S; done
    python3 -I $D/grouped_props.py check out/g-build_br-metal_--grouped-lights.json
    python3 -I $D/vndf_props.py compare out/g-build_br-metal.json out/g-build_br-metal_--grouped-lights.json
    python3 -I $D/grouped_props.py additive out/g-cpu.json out/g-build_br-metal_--grouped-lights.json

Read the FLAG and FAIL lines, not exit codes; the scripts always exit 0. overflow `check` ends with one
line per case and power giving pass or FAIL at each sample count; the thresholds and every failure are
reported unchanged.
