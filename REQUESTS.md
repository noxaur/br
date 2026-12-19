# Open requests

## Next

- Add a public end-to-end wake check using an idle, authorized worker with a confirmed sleep state and a private relay.
- Provide an opt-in way to retrieve complete remote fixture logs after reviewing them for private worker paths and credentials.
- Isolate the persistent orthographic image residual at 256 spp after Generated coordinates are restored.
- Match Cycles mip filtering for projected image textures on finite area emitters.
- Resolve signed vector emission through property bindings against Cycles and existing clipped emission controls.
- Isolate residuals on narrow and collimated ellipse lights with paired spread and MIS controls.

## Corpus

- Preserve curved dense particle paths and ray-facing ribbons through secondary bounces.
- Isolate light linking with receiver masks across seeds.
- Match native LuxCore camera, materials, lighting and film before scoring.
- Give br-metal its own compiled-kernel cache (an `MTLBinaryArchive` under `build/`). Once the user's Metal cache passes the 256 MiB corpus cap, every corpus Metal step recompiles (20–80 s) and can reach `--timeout`.
- Run `tests/blackbox.py` against br-metal on a Mac to confirm the `metal stage=` lines, which were written without a device.

## Shading and lights

- Validate anisotropic skin walks with textured radii across material slots.
- Check grazing Charlie sheen and tint against microfiber.
- Preserve exact 32-bit integer values across shader nodes beyond float32 precision. Cycles keeps integer sockets as int bits; br rounds the exported integer constants and every integer result to float32, so `tests/cycles_live.py --only exact-integers --strict` gives 16777217 - 16777216 = 0 and 16777219 mod 4 = 0 where Cycles gives 1 and 3.
- Match embedded texture remapping, clipping and normal transforms.
- Propagate second derivatives through nested bump heights.
- Preserve finite GPU means across float32 sample overflow.
- Extend blocker linking to Suns, volume samples and filtered glass connections.
- Match Beckmann conductor tails and complex-IOR angular reflectance beyond the equivalent GGX fit.
- Evaluate Ambient Occlusion per hit instead of the vertex bake: `tests/cycles_live.py --only ao-coarse-mesh` gives br 0.915 against Cycles 0.848 on a coarse cube (#27).
- Add direct lamp sampling for rough Refraction BSDF and test grazing total internal reflection.
- Validate photometric IES textures against calibrated Cycles lights.
- Validate film and dispersion on conductors and stacked glass.

## Cycles correctness

Measured cases and sources are in [the reference](docs/cycles-correctness.md). Move a case from `OPEN` to `CONTROLS` in `tests/cycles_correctness.py` with each fix.

- Clamp every sampled light and volume contribution as `film_clamp_light` does, and export Clamp Direct and Indirect by default (B3).
- Give Glossy BSDF a Fresnel-free lobe and its own anisotropy mapping (B8).
- Replace the Charlie sheen lobe and its attenuation fit with the Cycles LTC model and albedo table (B13).
- Render lights with Cast Shadow off or a light Max Bounces on CUDA and Metal. Both GPU renderers refuse them today and name the CPU renderer.
- Match subsurface radius scaling per method and the Skin entry rule (B16).
- Match Specular Tint at grazing angles and the metallic edge tint (B19).
- Match unnormalized legacy tangent frames (B20). Map Range with equal From values, the 256-entry Constant Ramp table and the Bump strength clamp now match live Cycles.
- Match Cycles for a volume-only point cloud. The one-point `point-volume` and `point-diffuse` controls in tests/corpus_witnesses.py render identically in br.
- Match the Texture Coordinate to Surface conversion on the cube in `camera_equirectangular`. Hiding the cube reduces the brightness difference to 0.003% (docs/corpus-screen.md).
- Correct the persistent +7.95% brightness error in `image_mipmap_world_sun` across eight 2048 spp pairs (docs/corpus-screen.md).
- Check the volume-only omission in `attribute_volume_element_mesh` at `12a7353` against the latest volume exporter and restore its nonblack Combined image if still missing.
- Render a set of corpus inputs on two workers to test worker agreement.

## Glass and portals

- Match `lit_caustics` at 2° Sun, roughness 0.021, both switches on.
- Check nested relative IOR and total internal reflection.
- Extend portal masks beyond binary radial depth mixes.
- Check bounced squared emission across portal thresholds.

## Media and geometry

- Match a volume box whose face lies in a lit surface: `tests/cycles_live.py --only fog-on-floor --strict` gives br 0.91 against Cycles 0.56.
- Add a curve primitive so 800,000-segment hair (hair/hair_reflection) fits in memory. Tessellation needs 6.4 million triangles.
- Export Hair and Principled Hair closures on Curves objects. `hair_geometry` passes no shader graph, so they keep the fallback material.
- Follow the strand axis for hair closures on tessellated tubes. Thick curves use triangle edges today and the exporter warns.
- Export the Huang Principled Hair model, and linked Color, Melanin or Tint, which need a logarithm in value graphs.
- Find why Metal reads zero from members appended to `PrincipledMs` or `ShaderSurface` once the struct is passed by value. Hair borrows existing fields to avoid it.
- Intersect ribbons facing each ray. Camera-facing strips are wrong for shadow and bounce rays.
- Export Principled BSDF Diffuse Roughness as the Oren-Nayar diffuse lobe. The Diffuse BSDF already does (`tests/cycles_live.py --only oren-nayar`); the Principled export still stops on it.
- Sample the baked Sky Texture environment by importance. Diffuse surfaces now reach it by BSDF sampling only.
- Export Sky Texture worlds whose Background Strength depends on the ray, such as a Light Path factor. A mapped Vector on the Preetham and Hosek-Wilkie skies and a constant linked Strength now bake (`tests/cycles_live.py --only sky-mapped`).
- Apply object ray visibility to mesh-light sampling, volume phase rays and subsurface walks.
- Validate the CUDA sphere light, ray visibility and volume proposal on a CUDA worker. They were written without a device.
- Match curved, tapered ribbons and round strands with Hair BSDF.

## Camera and input

- Stop adaptive sampling with Cycles' half-buffer error (kernel/film/adaptive_sampling.h `film_adaptive_sampling_convergence_check`). A 0.02-unit emitter of 4000 W over a floor, 16x16, `--adaptive .05` at 4096 spp stops every pixel at 256 samples and renders the frame 10% dark (0.370 against 0.412). A partly covered edge pixel stays within 0.5%.

## Workers

- Compare split Mac/pc1–pc5 renders with unsplit output after disconnects.
- Install Linux Blender 5.3 with NumPy inside WSL on pc1–pc5, so corpus references stop depending on the Windows install.
- Bring pc3 back onto the tailnet. It has been offline for every corpus farm run.

## Ingestion

- Close the gaps where bent ribbon segments join. An emissive Curves arc rendered as ribbons is about 1% darker than Cycles.
- Read named attributes on Curves objects in shader graphs. The exporter warns and drops the link.
- Export deforming Curves and point clouds for motion blur. Only the object transform moves.
- Render point clouds above 838,860 points. Their spheres exceed the triangle limit and the exporter omits the object.

## Deferred until performance work resumes

- Recover room CPU performance at matched error while preserving panel variance and dark masks.
