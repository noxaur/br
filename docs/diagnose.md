# Reducing a Cycles discrepancy

Build the local renderer and install the pinned Blender 5.3. The command runs offline, with Cycles on the CPU and br on the selected local backend. It uses the shared compute queue. It never runs a report's shell command.

```sh
make build/br
./br diagnose scene.blend -o build/case --size 32 --spp 16 --budget 20
./br diagnose scene.blend -o build/case --size 32 --spp 16 --budget 60 --resume
./br diagnose build/case/replay.json
```

For a private file with relative dependencies, pass `--asset-root DIR` containing the blend and its sidecars. Keep output outside that directory. Only use trusted assets. Auto-execution and network access in Blender are disabled, but Blender can open libraries before its path audit. Use OS isolation for untrusted files. The staged copy is limited to 256 MiB and 4096 entries. Symlinks, missing dependencies, paths outside the staged root, unresolved libraries, external caches that cannot be packed and unsupported corpus configurations can prevent a standalone case. The script leaves linked data read-only and attempts to pack libraries and files before reopening. It never unpacks over an original.

For public inputs, populate the pinned cache first. Use `--cache DIR` to point to a different existing corpus directory. Repository Blender IDs use offline verification. Archive and native configuration IDs require a staged Blender file instead.

```sh
./br diagnose blender/mesh/texture_space_mesh_modifier --size 24 --spp 16 --budget 14
./br diagnose build/corpus/runs/matrix-EXAMPLE/report.json --backend cpu --id blender/opengl/converter_backbody
./br diagnose build/corpus/runs/run-EXAMPLE --backend metal --id blender/opengl/input_light_pass_ray_length
```

Select one row by backend and ID. Old sibling run directories, flat matrix directories, single rows and JSON row lists work. A row needs an ID or a blend path relative to the report. A recorded input hash must match. Numeric replay flags can supply missing settings. A same-sized saved pair must agree with the fresh witness. Absent frames or changed dimensions are marked in the report. The new run cannot establish the identity of a historical mismatch without those frames. Mutated corpus rows are refused. The experiment uses the corpus camera, film and sampling protocol, including box filtering, disabled denoising, zero clamps and the selected bounce budget. It does not reproduce arbitrary production settings, ingestion or display transforms.

## Evidence and limits

The printed folder contains `report.json`. Original, packed and final folders contain compatibility reports, logs, the export, linear PFMs and first-pair previews. Successful probes retain an export digest in place of another mesh copy. The signed quantity is **br minus Cycles**. Positive means br is brighter. Depth and normal probes use the corresponding public passes. Absolute depth can differ even on matching geometry because of ray distance versus camera Z. Emission replaces active material surface outputs with white emission. Material inputs disconnect linked closure inputs. Lighting removes lamps and the world. Interventions can affect multiple light paths.

- By default two independent seed pairs select the strongest same-sign channel mean among a 4 by 4 grid. Use `--region X,Y,W,H` in bottom-left pixel coordinates to fix the area. Only channels that clear the local floor and agree spatially are preferred for discovery. A third pair checks agreement. Repeating the first pair checks each renderer for same-seed variation. The final case and its replay also run a fourth pair withheld from the search. If validation rejects the reduced case, the debugger records the rejection and tests the initial packed scene once. Check `selected` to see which case survived.
- Every accepted change needs the original region, channel, sign, at least half the original two-seed mean magnitude and at least 0.02 plus 20% of local mean absolute reference. Residual cosine similarity must reach 0.55. Seed range cannot exceed absolute mean. Both images must retain signal. A consistent whole-frame failure must still exceed the corpus limit and the smallest original limit. These are exploratory screens. A noisy miss is inconclusive. The corpus score is unchanged.
- Export omissions retain their own status and must keep the warning and unsupported issues. Same-seed variation, load, pack, export, Cycles and renderer failures are recorded separately. Only persistent pixel evidence enters reduction. A renderer crash cannot substitute for a pixel error.
- The search tries whole levels, partitions and complements. It reopens each saved proposal and renders both sides. Levels cover collections, objects, lights, shader nodes, links, image sampling and decoding, settings, light energy and socket values. Complexity counts editable operations as well as objects, nodes and links. A budget limit or an earlier dependency can leave further reductions possible. There is no global minimality guarantee.
- Suspects are ranked by the decrease in absolute signed effect across paired seeds. Each entry names a probe or a single rejected edit and its trial number. The parent and intervention must retain comparable signal and omission groups. Object and collection removal are excluded from the ranking because they can simply hide the subject. An empty ranking means there was no qualifying intervention. The ranking measures sensitivity. It cannot establish an internal path or prove a cause.

The budget counts reduction proposals cumulatively. The original, packing, validation, optional fallback and five diagnostic trials are separate. Each process has a timeout, plus the corpus runner's file, memory and disk guards. Queue wait is outside the timeout. Resume uses an atomic checkpoint after packing and each trial. Use the original arguments and increase the budget. An interruption before the first checkpoint requires a new output directory.

Copy only `case.blend` and `replay.json` into a clean directory and run `./br diagnose /path/to/replay.json`. A replay returns zero only when the signature reproduces. A fresh diagnosis can exit successfully with inconclusive evidence. The report identifies the renderer hash. An alternative executable must be supplied explicitly via `--renderer PATH` each time, including on replay.

Run `python3 tests/diagnose.py build/diagnose-check` for the live control and injected failure. The optional new directory retains the generated inputs, test renderer and replays.

## Recorded examples

[CPU measurements and replay commands](../tests/diagnose/failures.json) use Blender 5.3 build `02f0899d78e3` and br `101ae17` at 24 pixels, 16 samples and depth 9. Each clean replay used only the two portable files. The last column shows the signed regional effect of the withheld pair on that replay.

| Public input | Objects | Shader nodes | Links | Channel | Original first pair | Clean holdout |
| --- | --- | --- | --- | --- | --- | --- |
| opengl/input_light_pass_ray_length | 3 → 3 | 7 → 6 | 4 → 3 | B | −0.5417 | −0.2823 |
| mesh/texture_space_mesh_modifier | 4 → 2 | 6 → 3 | 3 → 1 | R | −1.1605 | −1.1743 |
| opengl/converter_backbody | 3 → 3 | 7 → 6 | 4 → 3 | R | −0.3384 | −0.3279 |
| principled_bsdf/principled_bsdf_thin_subsurface | 7 → 5 | 24 → 19 | 16 → 13 | R | −0.5333 | −0.5289 |

Removing the world background left the first and third errors. Disconnecting their material inputs nearly eliminated both. The mesh case retained its discrepancy after removing the other object, the lamp, the background node and three bounce settings. White emission reduced its first-pair effect to −0.0035. The thin subsurface error persisted with the input links disconnected. Its root cause remains open. Different scenes can share an underlying cause.

Run `python3 tests/diagnose_corpus.py build/diagnose-public` with the four inputs cached, or select a row with `./br diagnose tests/diagnose/failures.json --id blender/mesh/texture_space_mesh_modifier`. The study records discrepancies on one renderer revision. It is intentionally separate from the regression gate so that fixing the renderer can retire a case.
