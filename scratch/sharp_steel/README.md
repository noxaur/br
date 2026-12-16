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
