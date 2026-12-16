# Steel roughness diagnostic and panel_parity gating plan (scratch, not committed)

## 1. Standalone steel roughness diagnostic

`~/.cache/br-panel-e8/diag/steel_roughness_diag.py`. Standard-library Python, scratch only, nothing run yet.

What it renders:
- **Scene:** a public scene generated as text. It reuses the frozen `steel_r05_mirror` camera position and panel
  orientation. The panel is narrowed to a 2 x 0.05 strip with the same radiance (5 W). The camera is zoomed to an
  8° vertical field at 192x256.
- **Floor:** Principled metal, Metallic 1, GGX, base 0.56 0.57 0.58.
- **Depth:** 2, black world, so only direct lighting.
- **Roughness:** 0.02 0.04 0.06 0.08 0.09 0.10 0.11 0.12 0.15 0.20 0.30, below, at and above 0.1.

What it measures, as mean ± standard error over K fresh seeds (master seed printed and replayable):
- **Profile:** the column-mean vertical profile over the central half of the columns.
- **E:** integrated band energy.
- **Peak:** peak value and peak row.
- **Widths:** FWHM in px, plus w50 and w90 (the rows holding the central 50% and 90% of E).
- **Core and tail:** core is the share of E within ±3 rows of the peak; tail = 1 - core.
- **mirror_px:** the strip's analytic height in a perfect mirror, as a baseline. Degrees per pixel are recorded.

It asserts nothing and never passes or fails. There are no checks on representation, code paths or sample
sequences.

Commands, to run only once a slot is released:

```sh
D=~/.cache/br-panel-e8/diag
# br, any backend; the command prefix takes "scene frame w h spp depth seed"
python3 -I $D/steel_roughness_diag.py render $D/br-cpu.json  --renderer "./br cpu"  --label cpu
python3 -I $D/steel_roughness_diag.py render $D/br-cuda.json --renderer "./br cuda" --label cuda
# independent Cycles CPU, built directly with bpy (no exporter); needs Blender 5.3+, so Mac or Omarchy only
python3 -I $D/steel_roughness_diag.py cycles $D/cycles.json --threads 8
# table of ratios against the first file
python3 -I $D/steel_roughness_diag.py compare $D/cycles.json $D/br-cpu.json $D/br-cuda.json
```

Defaults are 4 seeds x 256 spp, so 11 roughnesses x 4 frames. Use `--keep DIR` to keep the scenes and frames
and `--seed N` to replay.

Expected signal:
- **Healthy:** FWHM and w90 grow smoothly with roughness from about mirror_px. E stays nearly flat. Core falls
  and tail rises gradually through 0.1.
- **Defective:** a step at or near 0.1, an energy jump, or a width that does not track Cycles points to a
  defect. The cross-backend comparison is CPU vs CUDA vs Metal from the same JSON fields.

Limitation: `br run` can render a generated, uncommitted scene only on the local or Mac-initiated worker.
Direct SSH workers (render-pcN, via=wsl) need a committed scene. For pc4 there are two options:
- **Option a:** run the script on pc4 itself against its build, with Python on pc4 and the script copied there.
- **Option b:** commit the eleven generated `.br` files to a throwaway scratch branch, not the feature branch,
  and use `./br run --commit SHA` with in-repo paths.

## 2. Reporting all absolute failures while gating properties separately (proposal for tests/panel_parity.py)

This is a proposal only; I haven't edited anything. Thresholds stay unchanged (REL 2%, TILE_REL 5%,
RMS_FACTOR 3, TAIL_FACTOR 4, Z 5/8).

1. **Gates.** Every check gets a gate:
   - **energy:** ROI channel means.
   - **bias:** 8x8 tiles.
   - **noise:** variance only (new; see 3).
   - **absolute:** the existing RMS and p99 error against the Cycles reference, which mixes bias and variance.

   Add `--gate LIST` with the default `energy,bias,noise,absolute`. The default is the current strictness plus
   the new variance check, so nothing is relaxed. Every failure is printed and written to `--report` whether or
   not it is gated, tagged `[gated]` or `[report-only]`. Exit status is a bitmask of the gates that failed
   (1 energy, 2 bias, 4 noise, 8 absolute), so one run separates "biased" from "noisy".
2. **Absolute magnitudes always.** Print and report br vs Cycles values, the bound and value/bound for every
   case, ROI and property, including passing ones. That gives the hillclimb a full table, not just failures.
   End with one line of at most 400 characters for `br run --fixture`: per gate, the failure count and the worst
   case, ROI and value/bound ratio. Example: `energy 2/30 worst s05m panel 1.07/1.02 | bias 5/159 ... | noise
   9/30 worst g10m panel 11.8x | absolute 14/60 ...`. Today `br run` would show only the failure count.
3. **Variance-only noise.** rms_self is the RMS of br's per-seed deviation from br's own seed mean, times
   sqrt(K/(K-1)); tail_self is the same for p99. Compare them with the same frozen Cycles noise statistics and
   the same factors (Cycles' bias against its own 32k-spp reference is negligible, so its frozen numbers are
   essentially variance). Bias is gated independently by energy and bias, and the original absolute RMS and p99
   stay as their own gate. A noisy but unbiased fix therefore shows as noise failing while energy and bias pass,
   and a quiet but biased one shows the reverse.
4. **Validity before trusting verdicts.** Once compute is allowed, check these, scored on pc4 or the Mac only:
   - fresh-seed Cycles through the scratch `cycles-as-renderer` must pass every gate;
   - the all-black `black-renderer` must fail energy;
   - the br controls (diffuse panel, small lamp) are expected to pass energy, bias and noise.

   If a control fails a noise gate, report it rather than loosen the threshold. Cycles' 64-spp QMC advantage
   is the known risk.
5. **Scope.** Edits limited to `tests/panel_parity.py`. Frozen refs, `scene.py` and `regenerate.py` are
   untouched. This needs a go-ahead before I edit or commit.
