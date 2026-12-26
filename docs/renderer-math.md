# Where br repeats expensive mathematics

The inventory describes 64 candidates identified in `6457b1f`. **This change addresses 21**. It fixes two [sphere-light sampling errors](#sphere-light-replay) and reuses results of existing calculations. The counts below describe the original source operations under the stated conditions. They do not predict elapsed time, compiler output, GPU occupancy or how frequently a scene reaches a path.

## Implemented scope

| Area | IDs | Behavior and limits |
| --- | --- | --- |
| [Lighting](#lighting-visibility-and-multiple-importance-sampling) | L5, L9 | Grouped CUDA lighting keeps the sampled projection through MIS. CPU and GPU samplers use the full sphere even at its center. The host decodes each sky texel once and keeps three filtered rows, preserving wrap, pole replication and CDF order. |
| [Volumes](#volume-transport) | V1, V3, V5, V8, V9 | CPU and device code integrate emission and attenuation together on matching segments. World escape through an open sheet retains two integrals. CPU shares sparse corners, uses the sampled field density and prepares phase constants before inversion. Device code reuses interval membership for the first 32 media, retaining the general path beyond them. |
| [Geometry](#geometry-motion-and-intersections) | G1, G2, G3, G9 | CPU rays originating exactly at the camera eye share the initial medium mask within one render. Other origins keep their own containment test. Host geometry uses sliding patch rows, transforms deformed vertices once and reuses strand angles across rings. |
| [Material graphs](#procedural-shading-and-material-graphs) | S2, S3, S6 | CPU shading shares splat RGB, skips inactive tangent texture reads and reuses the last Voronoi result for identical dimension, mode and input registers within one evaluation. Bump offsets start fresh. Device surface shaders retain separate searches. |
| [Scattering](#surface-subsurface-and-hair-scattering) | B6 | A dynamic CPU glass closure reads the average and two adjacent directional energies on its incident side. Static tables and the GPU data layout stay intact. |
| [Camera and film](#camera-sampling-and-film) | F1, F3, F4, F6, F7, F11 | CPU camera sampling shares jitter across pixels, prepares blade endpoints and computes one lane for scalar Cycles dimensions. The launchers share a film table per job. Static CPU renders keep the BVH and reordered triangles together across passes and adaptive batches. Moving scenes prepare each snapshot separately. Fog glow mirrors its kernel before summing the energy. |

The remaining 43 candidates stay in the inventory. In particular, replacing volume quadrature, transmitting cached values between distinct ray segments or changing the light estimator would require new evidence. The renderer keeps the current sampling grids, draw sequence and estimator.

## How to read the inventory

The inventory records the work the original renderer did. The table above identifies where the current implementation differs. Code links point to the corresponding locations in the current tree.

- **Reuse** (42) means the same inputs reach the same calculation. Keep the original evaluation order and precision unless a separate argument justifies a change.
- **Algebra** (6) means a real-arithmetic identity, with numerical equivalence still open.
- **Design** (16) means a change to the algorithm or representation. It needs a correctness argument, including cases where it must fall back.

Each last column gives a way to reject a bad change through the public renderer. Some are proposed extensions to the linked suites. The [saved scenes](../tests/renderer_math/) have CPU and CUDA baseline measurements. Follow the [research checklist](research-checklist.md) before adopting a reduction, including its Lean proof and floating-point requirements. The behavior checks here provide no formal proof of a new mathematical identity or floating-point approximation. Keep the [black-box rules](blackbox.md), record seeds and check held-out scenes. Keep the current renderer and Cycles as separate references. Preserving a known approximation and improving physical accuracy are different experiments.

## Volume transport

A ray can ask for emitted light, attenuation and the probability of scattering. The first two can share the same integration grid. The last uses an independent distance proposal, including a uniform tail. The [media contract](medium-fields.md) also distinguishes a finite endpoint from world escape.

| ID and source | Work and proposed reduction | What could falsify it |
| --- | --- | --- |
| V1 · [Emission and attenuation](../src/cpu/render.rs#L2998) · Reuse | On identical segments the [emission march](../src/medium.rs#L536) already updates RGB transmittance. Return both outputs. Two traversals become one, and three coefficient requests per active medium-step become two. [CUDA](../src/gpu/cuda/cuda_trace.cuh#L1356) and [Metal](../src/gpu/metal/trace.metal.inc#L1524) have paired calls too. | Run the ramp below, then an open sheet in front of a finite emitter and an unbounded world. Separate the queries when their endpoints differ. Clamp emitted radiance separately. |
| V2 · [Distance probabilities](../src/medium.rs#L202) · Design | For P proposal bins and Q queries on the **same** medium and chord, keep rates, prefix depths and total depth. Replace Q scans of P field values with P evaluations and Q binary searches, using O(P) storage. Preserve the 2× grid, separate from 4× transport. | Two opposing density ramps, a vacuum gap and two off-axis point lights. Check the uniform tail in the gap, endpoint ownership and clamped images. A new chord needs a new distribution. |
| V3 · [Selected sample](../src/cpu/render.rs#L1614) · Reuse | The [draw](../src/medium.rs#L678) returns a joint density. For field draws reuse that value at the selected point and retain the union interval for competing lights. Remove one full proposal evaluation even when there is only one light. | Compare overlapping media of unequal weights. Check that the selected medium probability is included once. Audit homogeneous paths separately because their multiplication order differs. |
| V4 · [Trilinear extinction](../src/medium.rs#L58) · Algebra | Along one cell a trilinear field restricts to a cubic. Sum equally spaced midpoints by their moments, once per cell run. Applicable to extinction. Emission also needs attenuation **in front of** each source. | The cubic replay below separates discrete and continuous integration. Preserve the original sample lattice across cell faces and split at clamp boundaries. |
| V5 · [Sparse interpolation](../src/medium.rs#L64) · Reuse | Eight corner indices are searched separately per coefficient lane. Resolve the stencil once for extinction, emission and other requested lanes. Two sparse lanes at one point need eight searches instead of sixteen. Scalar density needs only one interpolation before scaling. | Use a missing corner adjacent to a stored zero, a nonuniform transform and different RGB emission and extinction. A missing site is vacuum. Do not interpolate phase parameters without their scattering weights. |
| V6 · [Shell crossings](../src/medium.rs#L91) · Design | Each successive interval scans F shell faces. On a single line, collect H ordered intersections once, then advance a cursor. Replace repeated scans with one face pass and an O(H log H) sort. | [Partitioned caps and disconnected shells](../tests/medium_fields.py) in both directions. Keep events behind an inside origin, stable ties on shared edges and consecutive entries. A parity toggle is insufficient. |
| V7 · [Point volumes](../src/medium.rs#L264) · Design | A clip visits every point. Cull disjoint point bounds conservatively. Among survivors retain the two nearest nonnegative fronts, the first front’s back and the farthest enclosing exit. | Move the camera through two overlapping spheres, then send a shadow ray from the same point. Keep input order for ties, the culling flag and the actual finite endpoint. |
| V8 · [GPU interval membership](../src/gpu/shared/density.inc#L319) · Reuse | The midpoint loop repeats clipping for M media at each of N steps. Save membership for the fixed interval after finding its end. O(M) clip decisions can serve N steps. Coefficient evaluation still scales with active media × N. | Use 33 placements and a shell with a gap. The existing first-32 shell mask does not cover later media. Keep the step-count rule separate from occupied membership. |
| V9 · [Fournier–Forand inversion](../src/medium.rs#L372) · Reuse | During 32 bisections the phase parameters and their logarithmic transforms are fixed. Compute the constants once per phase and evaluate just the requested cone probability. Check generated code before attributing any savings. | [Sediment](medium-fields.md) with spatially varying phase. Exercise both near-singular branches and forward/backward limits. CPU and [GPU](../src/gpu/shared/density.inc#L191) have different thresholds. |
| V10 · [Repeated phase draws](../src/medium.rs#L412) · Design | For one constant phase, cache the first d levels of the bisection tree. Spend up to 2^d − 1 cone evaluations once, then d comparisons and 32 − d cone evaluations per CPU draw. This preserves branch choices without an interpolated inverse CDF. | Compare seed-matched narrow forward lobes at several sample counts. Keep the original precision and strict comparison. Spatially varying parameters can make every table single-use. |
| V11 · [Sparse field expansion](../src/scene/field.rs#L123) · Reuse | Adjacent refined sites in one coarse voxel use the same eight sparse indices. Resolve those corners once per voxel and change only the weights. Keep output order and the evaluation of nonlinear shaders at refined sites. | The [nonlinear density case](../tests/medium_fields.py#L99) has zero values at every original corner and a nonzero integral. Preserve partial coverage and the maximum lattice face. |
| V12 · [Vacuum shader](../src/scene/field.rs#L190) · Reuse | Partially covered sites evaluate a second graph on empty attributes. Share its result across sites only after proving independence from position and all varying inputs. | Compare a constant source with one driven by Generated coordinates at a sparse border. A constant vacuum correction would erase the spatial variation. |

For V1, a segment maps background radiance L to E + T L. Front and back segments compose as
`(T₁T₂, E₁ + T₁E₂)` componentwise. At zero extinction the local source integral is emission times length. Keep the existing stable small-extinction arithmetic.

For V2, within the selected field's chord [a,b], let r be the scalar midpoint rate, τ its cumulative depth, and w/W the [medium selection probability](../src/medium.rs#L568). The joint density is

```text
(w/W) × [0.98 r(t) exp(−τ(t)) + (0.02 + 0.98 exp(−τ(b))) / (b−a)].
```

The exponential component integrates to 0.98 times the fraction removed by extinction. The uniform component supplies the rest, including the probability of escape. Keeping only a cumulative RGB transport depth loses this information.

### Volume replays

Use the [ramp](../tests/renderer_math/ramp.br) and [cubic](../tests/renderer_math/cubic.br) scenes. Substitute `build/br-cuda` to check CUDA. With the RTX 5060 build described below, the CPU and CUDA results differed by less than 2 × 10⁻⁷ per channel in both scenes.

```sh
build/br tests/renderer_math/ramp.br build/ramp.pfm 4 4 4 2 89053
build/br tests/renderer_math/cubic.br build/cubic.pfm 1 1 1 1 89053
```

**A shortened chord.** The red lamp is 3/8 of the way through a unit ramp with extinction 4t. The green world traverses the full slab. Blue emission balances extinction. All 16 CPU pixels returned **(0.75483960, 0.13533528, 1)**, matching (exp(−9/32), exp(−2), 1). Truncating a cached four-step march keeps the wrong second midpoint. Its depth is 5/16 and its red value would be 0.73161563. Reuse only complete intervals whose sampling grids still match.

**A cubic on a diagonal.** Only the origin corner is populated. Along the diagonal, normalized distance u gives density u³ over length √3. The CPU returned **(0.65738785, 0.43215883, 1)**. The four-midpoint average is 31/128. The continuous average is 1/4 and would give red 0.64855225. This is a useful negative control for a claim of identical pixels. It does not establish which quadrature Cycles uses.

For a cubic K, m equally spaced midpoints with mean position c and spacing h have zero odd central moments and second moment (m²−1)h²/12. Their discrete depth is therefore

```text
m h [K(c) + (m²−1) h² K″(c) / 24].
```

A run of one sample offers no reduction. Even for long runs, replacing a product of exponentials by the exponential of a sum changes floating-point rounding.

## Procedural shading and material graphs

The [exporter](../tools/export_blender.py#L622) already interns identical operations. These cases involve different output sockets, shifted evaluations or operations that are only partly identical.

| ID and source | Work and proposed reduction | What could falsify it |
| --- | --- | --- |
| S1 · [Nested bump](../src/shader/mod.rs#L1286) · Design | Re-evaluate only displaced ancestors of height. With L ordinary nested bumps, an early field can run 1 + 2L + 4 times the number of inner/outer pairs. At L = 4 that is 33 evaluations, or nine with `center_normals`. A common independent height with identical offsets needs only center, x and y. | [Curvature controls](../tests/shader_bump.py#L65), seed 32017. Displaced inner normals, barycentrics, UVs, width and ray query minimum can all change. Keep distinct displaced values when they do. |
| S2 · [Spherical harmonics](../src/shader/context.rs#L155) · Reuse | [Three scalar instructions](../src/shader/mod.rs#L832) can rebuild the full degree-three splat color three times. Return RGB together. One incoming-direction transform and 16 vector contributions replace three transforms and 48 contributions. | [Rotated splat](../tests/camera_film.py#L150), seed 6203. Vary RGB coefficients separately and change the incoming direction. |
| S3 · [Tangent normals](../src/cpu/render.rs#L3785) · Reuse | Check zero tangent strength before the image fetch that [returns the original normal](../src/cpu/texture.rs#L101). In a graph, skip only dependencies exclusive to that output. | Test zero and varying strength with the same RGB also driving emission. Object-space strength is interpolated and follows different rules. |
| S4 · [Fractal noise](../src/shader/procedural.rs#L219) · Reuse | Matching general Fac and Color requests duplicate distortion and the red octave series. With D distortion samples and K samples per octave series, 2D + 4K becomes D + 3K. | [Distorted noise](../tests/blackbox_shader.py#L423), seed 61217. Fractional detail and roughness above one distinguish the [legacy normalized path](../tools/export_blender.py#L1666). |
| S5 · [Perlin gradients](../src/noise.rs#L26) · Reuse | When three displaced samples occupy one 3D lattice cell, compute eight corner gradient selectors instead of 24. Keep separate offsets, dot products and fades. | Render normal passes across negative cells and around ±100000 and ±1000000. Key on the corrected, wrapped lattice. |
| S6 · [Voronoi projections](../src/shader/procedural.rs#L496) · Reuse | [Distance, Color, Position and W](../tools/export_blender.py#L1700) can share a search per octave. For positive smoothing in 4D, four searches of 5⁴ cells become one, reducing 2,500 candidates to 625. | Compare a jointly consumed graph with four separate emission views using [procedural tiles](../tests/shader_procedural.py#L166), seed 32941. Preserve visitation order and each output’s [own recurrence](../src/shader/procedural.rs#L625). |
| S7 · [Gabor support](../src/shader/procedural.rs#L355) · Design | Cull a cell before generating its eight impulse centers if the minimum squared distance to its box is safely above one. At local (⅛,⅛,⅛), seven of 27 cells have at least two +1 offsets, giving a lower bound 2(⅞)² > 1. That leaves 160 of 216 candidate centers. | Check boundary-adjacent 2D and 3D tiles and phases near cancellation. Round the lower bound conservatively and keep ambiguous cells. |
| S8 · [Cubic image filtering](../src/gpu/shared/shader.inc#L43) · Reuse | Matching Color and Alpha reads need the same four x and four y addresses and weights. Interior GPU loops express 2 × (4 + 16) axis calculations. Prepare eight and retain both sets of texels. | [One-texel edges](../tests/blackbox_shader.py#L201), seed 61217. Require matching extent, UV, filter and extension. Preserve per-tap clipping, alpha unassociation and decoding order. |
| S9 · [Raycast fields](../src/shader/raycast.rs#L418) · Reuse | Hit flags and distance already share one result. Keep the winning primitive and coordinates for position, normal, color and alpha too. Five queries can become one traversal and five projections. | [Local and hidden targets](../tests/blackbox_render.py#L927), seed 595211. Query flags, origin, minimum distance, reach and object must match. Preserve miss values. |
| S10 · [Packed UDIMs](../tools/export_blender.py#L2592) · Design | The exported graph can sample all T tiles per channel and mix by masks. Dispatch on the integer UV cell and filter only that tile, or return the missing-tile color. | Replay `image_mapping_udim_packed`, seed 237, with unequal resolutions, negative UV and a dark tile beside a bright one. Floating-point mix cancellation can make direct dispatch a visible behavior change. Compare to Cycles. |

### Four-output Voronoi replay

The [saved graph](../tests/renderer_math/voronoi.br) adds Distance, Color, Position and W. It uses positive input coordinates, smooth F1 and fractional detail. Render the combined graph, then replace the final `emission_color total` binding with each of `b0`, `a1`, `a2` and `b3` in separate copies. Compare the combined image with the sum of the four linear images before any display transform.

```sh
build/br tests/renderer_math/voronoi.br build/voronoi.pfm 8 8 1 1 32941
```

The maximum absolute difference was 4.18 × 10⁻⁷ or less on both CPU and CUDA. This checks the observable relationship between outputs. The CPU interpreter now shares the search. The [procedural checks](../tests/shader_procedural.py) remove the other searches from each independent view and vary the mode and the scale in a second graph.

## Surface, subsurface and hair scattering

Q counts directional evaluations at one shaded vertex. A different shading normal, wavelength, roughness, view or path-dependent filter can invalidate a shared value. A change to the evaluated lobe must not silently change the density used for sampling.

| ID and source | Work and proposed reduction | What could falsify it |
| --- | --- | --- |
| B1 · [Oren–Nayar](../src/cpu/render.rs#L585) · Reuse | Prepare the view factor and RGB multiple-scattering coefficient once. For Q contributing directions, 2Q angular functions become Q + 1 and three channel-specific divisions per direction become three per vertex. | [Rough diffuse](../tests/cycles_live.py#L1502), seed 361. Include grazing views, zero roughness and roughness 10⁻⁷. |
| B2 · [Coated Principled](../src/cpu/principled.rs#L394) · Reuse | A CPU [visibility split](../src/cpu/principled.rs#L546) with coat can normalize view + light up to three times. Share the half-vector and compatible projections while keeping the individual normal distributions. GPU already shares some of this work. | [Coated plastic](../tests/coat_blender.py#L41) at grazing angles with diffuse or glossy visibility hidden. Distinguish anisotropic, delta and continuous cases. |
| B3 · [Thin-film interference](../src/materials/coat.rs#L132) · Reuse | Both polarizations use the same four phase cosines and Gaussian attenuation terms per band. Compute 12 cosine/exponential pairs in place of 24 for three transmitting bands. Keep the polarization amplitudes separate. | [Quarter-wave film](../tests/surface_optics.py#L117), seed 4703. Check complementary transmission, the green minimum and very thick films. |
| B4 · [Rough glass](../src/cpu/render.rs#L213) · Reuse | The [directional evaluation](../src/cpu/render.rs#L314) repeats view Fresnel after calculating mixture weights. Retain view Fresnels, tint moments and mixture weights across evaluation and sampling, up to 3Q + 2 view Fresnels down to two. | [Partial transmission](../tests/transmission.py#L343), seed 361. Exiting glass can have different opaque and transmitted indices. Keep proposal weights when visibility masks suppress terms. |
| B5 · [Refractive facets](../src/cpu/render.rs#L474) · Algebra | Carry the sampled facet and Fresnel into [evaluation](../src/cpu/render.rs#L333) on accepted ordinary transmission. Remove one reconstruction and normalization. See the Jacobian below. | [Grazing glass](../tests/transmission.py#L203) just to either side of index matching. Preserve normal orientation, total internal reflection and the finite singular-density branch. |
| B6 · [Dynamic glass energy](../src/cpu/render.rs#L3405) · Reuse | A graph hit creates a [two-sided table](../src/materials/glass.rs#L55) with 2 × (32 + 1) bilinear interpolations. One compensation reads the average and two neighboring rows for one side. Evaluate just those three. Static glass already has prepared tables. | [Graph versus constant glass](../tests/shader_layers.py#L56), seed 1951. Test entry and exit, original roughness before filtering, and f32 interpolation order. |
| B7 · [Skin inversion](../src/cpu/render.rs#L838) · Reuse | Three 12-step RGB bisections start on the same interval. Evaluate common midpoints once until channels diverge. Equal colors need 12 probes, and even maximally diverging colors need at most 1 + 2 + 10 × 3 = 33. Prepare the [anisotropy fit](../src/cpu/render.rs#L859) once per g. | [Skin across slots](../tests/surface_optics.py#L310), seed 4703. Include nearly equal channels, the 0.995 override, the last midpoint and negative anisotropy. |
| B8 · [Random-walk free flight](../src/cpu/render.rs#L2557) · Algebra | A collision at t = −r log q has exp(−t/r) = q for the chosen radius. With D distinct positive radii, only D − 1 exponentials are required for a balanced interior collision. Equal radii already bypass balancing. | Backlight a [slab](../tests/surface_optics.py#L90) with radii (1,.4,.4) and (1,.4,.1). Escapes use the real exit distance. Keep the clamped conditional residual and the collision density’s division by radius. |
| B9 · [Chiang hair](../src/cpu/hair.rs#L281) · Reuse | Keep incoming lobe geometry across [evaluation and sampling](../src/cpu/hair.rs#L320). Share the logistic truncation normalizer across three lobes and Q directions. The four longitudinal terms have at most three distinct evaluation widths. | [Hair furnace and absorption](../tests/hair.py#L227), seed 5309. Preserve different primary sampling and evaluation variances and the narrow-lobe branch. |
| B10 · [Huang hair](../src/gpu/shared/huang.inc#L104) · Design | For K Simpson nodes and Q outgoing directions, GPU incoming sections, facets and internal transport can be evaluated K times instead of KQ. Exit terms remain directional. [CPU random draws](../src/cpu/huang.rs#L90) depend on the outgoing direction, restricting sharing there to deterministic geometry. | [Tilted elliptical hair](../tests/hair.py#L299), seed 5309, with transmitted and internally reflected paths. Compare the sum of separate sources against two together without clamps. Keep sampling draws independent. |

For B5 let v and l be unit view and transmitted directions, h the sampled facet normal, c = v·h > 0 and k = √(η² + c² − 1). Away from critical and singular cases, Snell sampling gives ηl = (c − k)h − v. Thus the squared length of v + ηl is (c − k)², and the magnitude of l·h is k/η. Substitution in the current Jacobian gives ηck/(c − k)². Recover the sign of the reconstructed half-vector. Near η = 1, cancellation and the renderer’s singular branch require special treatment.

## Geometry, motion and intersections

These opportunities are specific to the indicated backend or input route. For example, the uniform `.br` patch and Blender’s adaptive dicing have different contracts.

| ID and source | Work and proposed reduction | What could falsify it |
| --- | --- | --- |
| G1 · [Camera inside glass](../src/cpu/transport.rs#L24) · Reuse | When closed interiors exist, [each camera sample](../src/cpu/render.rs#L2645) scans all triangles to establish occupancy. A pinhole camera with a fixed, unclipped origin needs one scan per snapshot. With R rays and F faces this replaces RF face visits with F plus R mask reads. | Move the camera across a closed shell. A straddling lens, orthographic projection, stereo offset or near-plane shift can change the actual ray origin. Never assume one occupancy mask for those. |
| G2 · [Patch subdivision](../src/scene/geometry.rs#L770) · Reuse | Each of n² quads requests four corners, each requiring five displaced points. Compute (n+1)² points and their finite-difference normals once, retaining a sliding row window. At level 8 this changes 1,310,720 point requests to 66,049. | [Patch and blocker](../tests/geometry_assets.py#L87), seed 8261. Sweep nonplanar displacement, compare normal and depth, preserve the clamped one-sided edge differences, UVs and triangle order. |
| G3 · [Native shape keys](../src/scene/blend/deform.rs#L255) · Reuse | Subdivision already acts once per basis. After combining keys, transform each used vertex once per shutter sample instead of once per triangle corner. For F faces and U used vertices this is 3F transforms down to U. Normalize accumulated smooth normals once per used smooth vertex. | [Deforming mesh](../tests/blend_features.py#L91). Keep Generated bounds in local space and preserve which triangles contribute to each normal, including smooth/flat boundaries. |
| G4 · [BVH construction](../src/cpu/bvh.rs#L79) · Reuse | Bounds and centroids are recomputed during extent, bin and partition passes at successive levels. Prepare one record per primitive and carry it through the same partition swaps. O(F) geometric evaluations, still O(F × tree depth) potential bin visits. | Compare overlapping faces and mixed ribbons/spheres. Preserve bin rounding, tie breaking and primitive order, which also determines the emitter distribution. Account for the extra storage. |
| G5 · [Shared triangle edges](../src/cpu/bvh.rs#L325) · Algebra | Adjacent triangles test the same ray-relative edge with reversed orientation. A coherent leaf with F tested triangles and E distinct edges can evaluate E signed sides instead of 3F. Only use it when adjacency and exact endpoint identity are known. | [Boundary controls](../tests/cpu_boundaries.py) and both diagonals of a glass slab. Compare edge pixels including signed zeros and grazing rays. Do not weld nearly equal coordinates. |
| G6 · [Object-restricted walks](../src/cpu/render.rs#L2572) · Design | Each subsurface step asks the global BVH for hits on one object. [Filtering happens at leaves](../src/cpu/bvh.rs#L302). Add a conservative object summary to each node so whole unrelated subtrees can be skipped, for up to 256 steps per walk. | [Textured Skin](../tests/surface_optics.py#L310) touching a different object. A missing or mixed object identifier must keep traversal conservative. Keep the exclusion of the entry triangle on step zero. |
| G7 · [Ribbon seams](../src/scene/geometry.rs#L214) · Reuse | R contiguous spans tested against one ray construct 2R normalized cross products for the facing widths. Where endpoint tangents are identical, R + 1 directions suffice. Share only within that ray and a coherent group of spans. | [Bent ribbons](../tests/ribbons.py) with taper, nearly parallel rays and seam hits. Preserve the split diagonal, per-key radii and each endpoint’s encoded tangent. |
| G8 · [Gaussian splats](../src/gpu/shared/triangle.inc#L52) · Reuse | Each GPU candidate decodes two axes, orthogonalizes and normalizes the second, builds a third and evaluates a logarithmic cutoff. Prepare those quantities once per packed splat if the larger representation is justified. | Repeat rotated, highly anisotropic splats at seed 6203. World hit position determines a stochastic opacity decision, so even rounding in a precomputed frame can change coverage. |
| G9 · [Tessellated strands](../src/scene/geometry.rs#L726) · Reuse | For K rings with s sides, K(s+1) sine/cosine pairs depend on only s angles. Use a table by side count and keep the per-key transported frame. | [Strand U and attributes](../tests/geometry_assets.py#L95). Equal seam positions can have UVs of zero and one. Preserve distinct corner attributes. |
| G10 · [Bézier shutter time](../src/scene/blend/animation.rs#L33) · Reuse | Channels with identical effective time, corrected x handles and key interval repeat the same 40 bisections. Solve the shared parameter once and evaluate each y polynomial separately. | Render synchronized XYZ keys, then vary one time handle, offset or interpolation mode. Sharing on key times alone breaks easing. Test constrained and changing motion against Cycles separately. |

## Camera sampling and film

Frame-wide calculations can recur for every pixel, pass, adaptive batch or snapshot. Whole-frame setup costs and per-ray costs have different multipliers.

| ID and source | Work and proposed reduction | What could falsify it |
| --- | --- | --- |
| F1 · [Shared pixel jitter](../src/cpu/camera.rs#L139) · Reuse | The CPU recomputes two [radical inverses](../src/scene/mod.rs#L2619) per pixel and sample in shared jitter mode. Calculate them once per distinct update index as a frame input. The [GPU](../src/gpu/main.rs#L1053) already packs offsets per sample. | [Frozen coverage](../tests/pixel_jitter.py), seed 9541. Preserve global indices through splits and adaptive holes, custom offsets, the guided four-sample schedule and the y flip. |
| F2 · [Panoramic rays](../src/cpu/camera.rs#L159) · Reuse | For equirectangular rays with **frame-shared** jitter, yaw depends only on x and pitch only on y. Calculate W + H sine/cosine pairs instead of 2WH per distinct jitter. Keep per-ray lens and stereo operations downstream. | [Camera film](../tests/camera_film.py#L277). Probe shifted poles and seams, a clipped panorama, then independent per-pixel jitter where separability no longer holds. |
| F3 · [Polygonal lenses](../src/cpu/camera.rs#L231) · Reuse | Each lens draw uses four trigonometric values from just the selected blade sector. Store both endpoint pairs per sector for a fixed aperture. Keep the radial draw and interpolation per ray. | [Aperture orientation](../tests/cycles_correctness.py) with odd blade count, rotation and anamorphic ratio. Evaluate each endpoint using the original angle arithmetic. |
| F4 · [Cycles dimensions](../src/cpu/cycles_sampling.rs#L40) · Reuse | A scalar [wavelength draw](../src/cpu/render.rs#L3242) only consumes lane zero. Avoid up to 32 direction-column iterations and two extra lane permutations for scalar-only callers. The [GPU](../src/gpu/shared/cycles_sampling.inc#L51) already has a scalar path. | [Frozen Cycles subsets](../tests/cycles_sampling.py#L272), seed 129, plus dispersive glass. Preserve the scalar family salts. Truncating a triplet drawn from a different family changes the sequence. |
| F5 · [Sobol direction columns](../src/cpu/sampling.rs#L16) · Algebra | Before scrambling the digital map is XOR-linear in the index bits. Tabulate the four independent byte contributions, then XOR four words instead of iterating up to 32 bit positions. Keep separate tables for the [Cycles recurrence](../src/cpu/cycles_sampling.rs#L60). | [Split sequence](../tests/split_sequence.py) with non-power-of-two totals and a range crossing a byte boundary. Do not move the nonlinear permutation through the XOR. |
| F6 · [Tabulated film](../src/tabulated.rs#L12) · Reuse | Each [CPU render invocation](../src/cpu/render.rs#L4515) can regenerate 256 × n points, up to 2,097,152 pairs. Reuse the same table for passes and shutter bins with the same rounded n. | Compare global and split renders with totals immediately above and below 256 and 8192. Keep the full sample total for indexing even when the table size is capped. |
| F7 · [Adaptive batches](../src/film/mod.rs#L452) · Reuse | Each nonempty sample class invokes integration separately. [CPU setup](../src/cpu/main.rs#L25) rebuilds the BVH even for a static scene. With 64 batches and two populated classes this can mean 128 builds for one combined pass. Reuse immutable acceleration data for identical geometry. | [Production film](../tests/production_film.py#L190), seed 4787. Compare sample counts and RGB on a rare emitter. Invalidate on motion, topology and ordering changes. Keep the original per-class accumulation. |
| F8 · [Rolling shutter](../src/film/mod.rs#L321) · Design | The row assignment is monotone in row number. Encode runs of equal snapshot IDs and intersect them with adaptive masks. Avoid sweeping a full W × H mask per selected snapshot. [Shading already skips masked pixels](../src/cpu/render.rs#L4568). | [Shutter](../tests/shutter.py#L19), seed 4573. Cover both scan directions in image coordinates, duration zero and one, missing bins and a split inside an interval. Preserve absolute pixel and sample coordinates. |
| F9 · [Denoising guides](../src/film/mod.rs#L621) · Design | Albedo and shading normal launch separate full integrations. Share the common camera ray, visibility and shading prefix, then return both guides where [pass behavior](../src/cpu/render.rs#L2716) agrees. | Compare each multilayer EXR plane to its own CLI pass through glass, transparency and holdouts. First-sample depth and the normal data pass have different rules. |
| F10 · [Shadow catchers](../src/film/catcher.rs#L31) · Design | Matte, matte alpha, reference, coverage and sometimes background replay the scene. Share common camera intersections up to the first differing visibility or [catcher branch](../src/cpu/render.rs#L3037). Keep the per-plane sums independent. | [Shadow catcher](../tests/shadow_catcher.py) with transparent film, motion and colored shadows. The ratio of integrated layers is not the average of per-path ratios. Preserve zero-denominator behavior. |
| F11 · [Fog glow](../src/film/glow.rs#L89) · Reuse | The radial kernel uses reflected integer distances on both axes. Evaluate at most (⌊w/2⌋+1)(⌊h/2⌋+1) expensive kernel entries on the padded grid, then mirror. Keep the current energy sum order. The two-channel FFT packing already exists. | Render a colored impulse in the center and at each corner on odd and even frames. Check energy, center lines, Nyquist bins and wrapped borders. |
| F12 · [Bilateral denoising](../src/film/mod.rs#L888) · Reuse | In the 5×5 neighborhood, squared color distance, spatial distance and alpha rejection are symmetric in the pixel pair. Compute each unordered pair once. Evaluate both directional weights using their own center scales. | Compare `--denoise` at a bright/dark edge and alpha differences just above and below .05. Reusing the complete weight would incorrectly symmetrize the filter. Keep summation order. |

## Lighting, visibility and multiple importance sampling

A light sample has both a radiometric contribution and a probability in a specified measure. Keep the inverse directional density paired with its sampling rule. An unchanged shadow ray does not establish that the estimator is unchanged.

| ID and source | Work and proposed reduction | What could falsify it |
| --- | --- | --- |
| L1 · [Shadow linking](../src/cpu/render.rs#L2105) · Reuse | During one continuation segment, [Suns](../src/cpu/render.rs#L2239), local lamps and [linked mesh emitters](../src/cpu/render.rs#L2913) can repeat the same filtered trace to infinity. Keep the first hit or miss per distinct blocker mask, including distance and barycentrics. | [Linking](../tests/transport.py#L259), seed 2297. Duplicate lamps sharing a group, add a different group, then insert a transparent crossing. Changed origins, filters or reach invalidate the result. |
| L2 · [Opaque shadow rays](../src/gpu/cuda/cuda_trace.cuh#L2110) · Design | [Linking alone](../src/gpu/main.rs#L694) can set the glass flag. Separate the need for ordered tint evaluation from linking. An unlinked, clear ray in a wholly opaque scene could avoid a second traversal. | Add an unrelated linked lamp and compare the unlinked contribution. [Transparent blockers](../tests/transparent.py#L76), seed 517, and interior attenuation still need the ordered path. |
| L3 · [Area-light coordinates](../src/cpu/domains.rs#L85) · Algebra | For edges u,v and n = u × v, precompute area and dual axes (v × n)/(n·n) and (n × u)/(n·n). Two dots recover plane coordinates from an offset. Share the area with spread and MIS. | [Rectangles](../tests/rectangle_light_parity.py#L347), seed 57283. Check skew, ellipse edges and narrow spread. Preserve separately defined shader UVs. Recompute borderline containment with the original arithmetic. |
| L4 · [Rectangle reverse density](../src/cpu/render.rs#L2194) · Reuse | Reverse MIS requests a dummy center sample to obtain solid angle. Stop after eligibility and solid angle, before the inverse map. On [CUDA](../src/gpu/cuda/cuda_trace.cuh#L1059) this also avoids three normalized crosses and two angles. | [Filtered glass](../tests/transmission.py#L305), seed 361. Straddle the orthogonality and plane thresholds of 10⁻⁵ and the 0.01 sr cutoff. Keep each backend’s solid-angle formula. |
| L5 · [Sphere light projection](../src/gpu/cuda/cuda_trace.cuh#L2147) · Design | Pass the [sampled projection](../src/gpu/shared/lamp.inc#L69) through grouped CUDA lighting, as [Metal](../src/gpu/metal/trace.metal.inc#L2290) does. Avoid reconstructing center distance. The original reconstruction used a disk formula for spheres. The replay below shows the resulting image discrepancy. | Compare one sphere over a Principled floor with and without `--grouped-lights`. Controls replace the sphere with a disk, turn off MIS or use plain diffuse. See the replay below. |
| L6 · [Sun disk](../src/cpu/render.rs#L102) · Reuse | Each draw constructs a tangent frame and evaluates the half-angle cosine. Keep the frame, cosine, solid angle, normalization and [axis elevation](../src/scene/mod.rs#L368) per Sun. Evaluate the actual sampled limb and horizon per direction. | [Sky](../tests/sky.py#L136) and [visibility](../tests/sun_visibility.py#L106). Probe zero and small angles, grazing disk edges, camera-hidden Suns and horizon cuts. Preserve the original tangent orientation. |
| L7 · [Reverse emitter lookup](../src/emitters.rs#L453) · Design | H reverse hits on E emitters use O(H log E) comparisons. Build a primitive-to-density map beside the forward distribution. H direct reads cost extra memory, so use pages for sparse sets. | [Masked mesh lights](../tests/masked_mesh_lights.py#L420), seeds 37–40. Store actual quantized probabilities, zero for omissions, selection mass for curves and area density for triangles. Keep volume and surface distributions distinct. |
| L8 · [Mesh connections](../src/cpu/render.rs#L1156) · Reuse | The emitter sample, emission shader, solid-angle conversion and [visibility](../src/cpu/render.rs#L1227) request the same length and unit direction. Carry them together. Reject self-samples before evaluating emission when rejection is unconditional. | [Mesh endpoints](../tests/mesh_light_endpoint.py#L103), seed 37, and [curves](../tests/emitter_geometry.py#L215), seed 52718. Preserve sampled position, barycentrics, path length, hair visibility and endpoint exclusions. |
| L9 · [Sky distribution](../src/scene/sampling.rs#L102) · Reuse | The separable [1,6,1]² stencil calls luminance nine times per output texel. Decode once per source texel and retain three horizontally filtered rows. 9WH requests become WH with O(W) extra storage. | [Single bright texel](../tests/environment.py#L146), seed 361, also at the seam and poles. Retain longitude wrap, latitude replication and rounded probability increments. Leave the radiance texture unchanged. |
| L10 · [Many point lights](../src/cpu/render.rs#L4098) · Design | For larger, unclamped delta-only sets, choose one lamp with nonzero probability for every contributing lamp before evaluating geometry, then divide by its probability. The [grouped path](../src/gpu/cuda/cuda_trace.cuh#L2137) currently evaluates every candidate before choosing a shadow ray. | This changes the estimator. Use independent seeds with [split point lights](../tests/cuda_grouped.py#L8), a near dim source and a bright occluded source. Reject if variance at fixed samples harms parity. Exclude clamps and the existing Cycles two-point strategy. |

### Sphere light replay

For radius R, center distance D > R and endpoint distance t, the cone occupies Ω = 2π(1 − √(1 − R²/D²)) steradians. The sampled projection is P = (Ω/π)t²/R². The [MIS weight](../src/gpu/shared/transport.inc#L89) therefore receives inverse density πR²P/t² = Ω, independent of the sampled endpoint. Inside a sphere the sampler uses 4π, including at D = 0. At the center t = R and P = 4. Any fixed unit axis gives a uniform distribution over directions.

At D = 2R on the centerline, t = R. The sphere projection is 2 − √3. Reconstructing D/t gives 2, which makes the inverse density about 7.46 times as large. This factor describes the density at one direction. The image changes through a nonlinear weight and contributions from other paths.

Run the [single-lamp scene](../tests/renderer_math/sphere.br) with identical seeds. A group with one lamp has no random choice among contributors. The [existing grouped-light test](../tests/cuda_grouped.py#L254) uses a relative L2 limit of 10⁻⁴ for such scenes.

```sh
NVCCFLAGS='-arch=sm_120 -Ofc=max' make build/br-cuda
build/br-cuda tests/renderer_math/sphere.br build/exhaustive.pfm 16 16 64 2 37
build/br-cuda --grouped-lights tests/renderer_math/sphere.br build/grouped.pfm 16 16 64 2 37
```

The following measurements used the original renderer on a GeForce RTX 5060 at 16 × 16, 64 spp and depth 2. The means pool all linear RGB values over seeds 37, 38, 39 and 40. The last column reports the largest per-seed Euclidean norm of the difference divided by the norm of the exhaustive image.

| Scene and single change | Exhaustive mean | Grouped mean | Max relative L2 |
| --- | ---: | ---: | ---: |
| Principled, sphere, MIS | 0.04930135 | 0.02359922 | 0.522495 |
| Disk, remove `sphere` | 0.04013615 | 0.04013615 | 3.13 × 10⁻⁸ or less |
| No MIS, append `nomis` to the lamp | 0.04930952 | 0.04930952 | 0 |
| Diffuse, remove `principled 0 .5` | 0.04496642 | 0.04496642 | 0 |

For the original sphere, the CPU mean was 0.04930234. Forcing `BR_CUDA_ACCEL=linear` and `BR_CUDA_ACCEL=bvh` reproduced the discrepancy at seed 37 and held-out seed 7519. At 7519 both traversal modes gave relative L2 0.522609. These baseline measurements compare the two br modes.

**The error changes sign inside the sphere.** Change only the lamp center from `point 0 0 2` to `point 0 0 .5`. The entire visible floor is now inside the unit sphere. At seed 37 the exhaustive mean was 0.19501209 and the grouped mean was 0.32024415 (+64.22%). CPU gave 0.19525321. The held-out seed 7519 gave +63.91% on CUDA. A constant brightness correction would worsen one of the two scenes.

The [exhaustive CUDA path](../src/gpu/cuda/cuda_trace.cuh#L2101) passes the projection from the sampler. [Grouped geometry](../src/gpu/cuda/cuda_trace.cuh#L1117) now forwards the same value to the [MIS step](../src/gpu/cuda/cuda_trace.cuh#L2147). Previously the grouped loop discarded it after computing the cosine term and substituted the disk formula.

**After the fix**, relative L2 was zero for both receiver positions at all five seeds (37–40 with linear traversal and 7519 with BVH traversal). At seed 37, grouped and exhaustive means were both 0.04928952 outside and both 0.19501209 inside. The [permanent regression](../tests/cuda_grouped.py) checks both positions and all three controls at 64 × 48, 64 spp, with a relative L2 tolerance of 10⁻⁴. The [Metal suite](../tests/metal_grouped.py) uses the same cases.

**Exact center.** Add `pixel_jitter offset -.5 -.5` to the camera and run the same scene at 1 × 1, 1024 spp, depth 2 and seed 37. Move the lamp to Z = 10⁻⁷ on CPU or Z = 10⁻⁴ on GPU. Previously the direct sampler dropped the zero-length center vector, while the BSDF hit still carried its competing weight. The fix raises the center pixel from 0.14923 to 0.19505 on CPU and in both CUDA modes. The grouped-light suite also checks the darkest pixel on a uniformly illuminated 64 × 48 floor so that the image mean cannot hide a missing sample. The [regression](../tests/cycles_sampling.py) also checks the neighboring Z = 0.00011 against the reference for a receiver inside a uniform sphere.

**Independent reference.** In Blender 5.3, use a unit-scale orthographic camera at (0, 0, 4) looking down −Z, a six-unit plane centered on the origin and a black world. Use Principled GGX with base RGB (0.6, 0.6, 0.6), IOR 1.5, metallic 0 and roughness 0.5. Place a normalized 4π W point lamp of radius one on the Z axis. Enable MIS, disable Soft Falloff and hide the lamp from the camera. Render 16 × 16, BOX width 1, one continuation bounce, no sample clamp, adaptive sampling or denoising. Average the RGB channels of the linear 32-bit EXRs at 2048 spp over seeds 37 and 7519. Cycles gave 0.04930311 outside (Z = 2) and 0.19503411 inside (Z = 0.5). The [sampling checks](../tests/cycles_sampling.py) use these means as independent references with 0.5% tolerance at 64 spp.

At the same 2048 spp and depth 2 in br, the two CUDA modes produced identical linear pixels. The largest per-scene, per-seed relative difference from the Cycles mean was 0.0172% on CUDA and 0.0091% on CPU.

| Receiver | Seed | Cycles mean | CPU mean | Both CUDA modes |
| --- | ---: | ---: | ---: | ---: |
| Outside | 37 | 0.04930273 | 0.04930721 | 0.04931047 |
| Outside | 7519 | 0.04930350 | 0.04930686 | 0.04931197 |
| Inside | 37 | 0.19503466 | 0.19504242 | 0.19505613 |
| Inside | 7519 | 0.19503356 | 0.19503890 | 0.19506317 |

## Implementation checks

The CPU release produced byte-identical linear PFM files in 41 comparisons with the original binary. These included the Cycles sampling fixtures, a nonplanar displaced patch at levels 0, 1, 4 and 7 in depth and normal passes, a seven-blade lens, four dynamic glass IORs, tabulated subsets around 256 and 8192, guided jitter, adaptive film, opposing density ramps and the saved replays. The CUDA ramp, cubic and Voronoi PFMs matched their originals byte for byte.

The [volume tests](../tests/medium_fields.py) cover a fixed camera inside a closed box, a clipped origin straddling its edge and an open sheet with unit absorption. Red emission from distances one to two contributes exp(−1) − exp(−2), while green and blue escape to a unit world. The [film tests](../tests/production_film.py) compare fixed and adaptive tabulated samples across a tessellated edge. The [sampling tests](../tests/cycles_sampling.py) split ranges across table-size boundaries.

All 22 local CPU suites passed, including the 19 baseline suites below plus shader context, shader closures and water paths. The CPU black-box smoke suite passed all 126 cases at seed 61217. CUDA passed the grouped-light, volume, procedural and sampling checks. All 99 live Cycles sampling subsets passed, as did the live geometry suite. For the live Blender 5.3 procedural comparison, the maximum absolute channel error was 7.63 × 10⁻⁶. The native shape-key scene differed from its separately evaluated export by 3.82 × 10⁻⁸ RMS in linear RGB. Metal execution and end-to-end performance measurements remain unverified.

```sh
python3 tests/cuda_grouped.py build/br-cuda
python3 tests/medium_fields.py build/br-cuda --blender none
python3 tests/cycles_sampling.py build/br-cuda --blender none
python3 tests/shader_procedural.py build/br-cuda --blender none
make blackbox BLACKBOX_FLAGS='--seed 61217'
python3 tests/cycles_sampling.py build/br --blender blender
python3 tests/geometry_assets.py build/br --blender blender
python3 tests/shader_procedural.py build/br --blender blender
python3 tests/blend_features.py
```

## Baseline checks

These checks ran on the unmodified renderer. They establish the available behavior controls. They cannot establish savings or prove the proposed reductions equivalent.

```sh
make build/br
for suite in geometry_assets pixel_jitter cycles_sampling shutter medium_fields hair shader_procedural production_film shader_bump shader_layers camera_film surface_optics emitter_geometry transport rectangle_light_parity ellipse_light_parity
do
  python3 "tests/$suite.py" build/br --blender none
done
python3 tests/environment.py build/br
python3 tests/mesh_light_endpoint.py build/br
python3 tests/transmission.py build/br
python3 tests/blackbox.py build/br --only shader-noise --seed 61217
python3 tests/blackbox.py build/br --only shader-image-edges --seed 61217
```

All 19 named CPU suites and both targeted black-box properties passed locally. The CLI replays above are separate. The baseline excluded Metal, live Blender, benchmarks and profiling.
