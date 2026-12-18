# Local compatibility corpus

Use the [pinned catalog](../corpus/sources.json) with Blender 5.3 and Python 3.10+. Review asset terms first.
Keep scenes, sidecars, images and reports local. Blender may load linked libraries before path checks.
Isolate untrusted files at the OS level even with auto-execution disabled.
Blender records pasted materials’ source files as provenance. Only exclusively weak references and fully embedded library archives bypass external file checks.

```sh
make build/br
python3 tools/corpus_catalog.py fetch blender/shader/blackbody
python3 tools/corpus.py preflight blender/shader/blackbody
python3 tools/corpus.py run blender/shader/blackbody --aux
```

Fetch dependencies with `--dependencies`. Only acquisition and pin updates need the network.
Open the printed run's `index.html` for logs and replay commands. Use `--mutation both --reduce` to isolate exposure and shift changes.

## Expanded set

[104 pinned IDs](../corpus/expanded.txt) include the pilot and additional Blender regression scenes.
After caching inputs, use `python3 tools/corpus.py run --expanded --backend cpu --backend metal`.
Add `--aux` only when checking data passes. Missing EXR depth channels previously prevented valid RGB comparisons.

At 64 px, 32 spp, depth 9 and seed 237, CPU and Metal agreed on all 104 inputs.
Clean passes rose from **40 to 70**. All 30 gains also passed on CPU at 128 spp and seed 5731.
Of 94 comparable images, 76 met the RGB threshold. Six retained omissions.
The remaining classifications were 12 omissions in total, 12 image failures, six unsupported and four skipped.
Both dicing wireframes improved but missed the threshold again at seed 5731 and 128 spp.
The ribbon close-up still lacks Principled Hair.

## Original pilot

With the [pilot inputs](../corpus/pilot.txt) cached and both binaries built, run

```sh
python3 tools/corpus.py run --pilot --backend cpu --backend metal --aux --timeout 60
```

Blender 5.3.0, 64 px, 32 spp, depth 9, seed 237. Each backend had **4 clean passes, 10 omissions, 2 image failures and 3 unsupported inputs**.
Nine of 16 compared images met the exploratory linear RGB threshold (RMSE ≤ 0.02 + 0.20 × reference RMS). Five of those still lost features.

- Four scenes rejected Generated coordinates after topology changes. Only autosmooth had no other omission category.
- At 256 spp, seed 841, hair still exported no surface geometry. Light linking narrowly missed (0.0967 vs 0.0922). Isolate receiver masks before assigning a cause.
- Equidistant fisheye and two native LuxCore configurations were unsupported. LuxCore blends test Blender's interpretation. Native scores need matched camera, materials, lighting, transport and linear film.

Cycles uses box filtering and one fewer bounce than br depth. Compare fresh scene-linear RGB. Auxiliary passes and upstream display PNGs are diagnostic only.
