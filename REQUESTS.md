# Open requests

## Next

- Add a public end-to-end wake check using an idle, authorized worker with a confirmed sleep state and a private relay.
- Provide an opt-in way to retrieve complete remote fixture logs after reviewing them for private worker paths and credentials.
- Resolve the persistent bright bias on openvdb_smoke against pinned Cycles with matched light and grid interpolation controls.
- Cover spatial Mie diameter and Fournier–Forand phase inputs with analytic angular and energy checks.
- Reconstruct generated OpenVDB surface boundaries with clipping, active topology and per-grid transforms.
- Isolate the persistent orthographic image residual at 256 spp after Generated coordinates are restored.
- Match Cycles mip filtering for projected image textures on finite area emitters.
- Resolve signed vector emission through property bindings against Cycles and existing clipped emission controls.
- Isolate residuals on narrow and collimated ellipse lights with paired spread and MIS controls.
- Validate propagated rest coordinates through shape keys combined with topology changes.

## Corpus

- Preserve curved dense particle paths and ray-facing ribbons through secondary bounces.
- Isolate light linking with receiver masks across seeds.
- Match native LuxCore camera, materials, lighting and film before scoring.
- Distinguish optional simulation caches from missing dependencies.
- Give br-metal its own compiled-kernel cache (an `MTLBinaryArchive` under `build/`). Once the user's Metal cache passes the 256 MiB corpus cap, every corpus Metal step recompiles (20–80 s) and can reach `--timeout`.
- Run `tests/blackbox.py` against br-metal on a Mac to confirm the `metal stage=` lines, which were written without a device.
- Decide whether to restore or remove `com.apple.metal.aside-parity100-20261218` in the Darwin user cache directory. An earlier run set the 284 MiB Metal cache aside there; nothing reads it now.

## Shading and lights

- Validate anisotropic skin walks with textured radii across material slots.
- Check grazing Charlie sheen and tint against microfiber.
- Preserve exact 32-bit integer values across shader nodes beyond float32 precision.
- Match embedded texture remapping, clipping and normal transforms.
- Check Light Path flags after phase connections and tinted shadows.
- Propagate second derivatives through nested bump heights.
- Check mirrored UV tangents with split normals and nonuniform scaling.
- Extend exact mirrors beyond powered Suns with legacy controls.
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
- Run `./br run --fixture cycles_correctness_open --device mac --backend metal` once the Mac bridge is connected.
- Reduce each corpus failure labelled `bias-above-limit` in docs/cycles-correctness.md to a controlled scene, starting with `points_volume`, the multires bakes and the shadow catcher rows.
- Investigate the passing rows with a detected difference: `metallic_beckmann_physical` (−12%), `camera_equirectangular` (+11%) and `openvdb_interpolation` and `openvdb_slice` (−87%).
- Render 2048 spp references for `sky_single_default` and `image_mipmap_world_sun` to settle whether their +87% and +24% brightness is bias.
- Decide whether dark corpus images need a relative term in the score: the 0.02 absolute term passes rows that are 87% too dark.
- Fix ingestion of the eight `shader/texture_coordinate_*` inputs, which stop on an inexact Background Plate replay.
- Confirm the two-seed corpus screen with at least eight seed pairs or 2048 spp references before closing or dismissing any row.
- Find why the renderer binary hash differs between worker builds of the same source.
- Render a set of corpus inputs on two workers to test worker agreement.

## Glass and portals

- Match `lit_caustics` at 2° Sun, roughness 0.021, both switches on.
- Compare filtered glass with hidden transmission and Light Tree on/off.
- Move a thin lens across nested glass during exposure.
- Check nested relative IOR and total internal reflection.
- Extend portal masks beyond binary radial depth mixes.
- Check bounced squared emission across portal thresholds.

## Media and geometry

- Export Principled Volume blackbody and linked emission.
- Verify finite point and Sun scattering across bounce limits.
- Sample legacy `image_emission` in homogeneous media.
- Test multiple scattering from subpixel graph lights.
- Quantify high-frequency Noise loss on the 65³ density grid.
- Support repeated phase and glossy surface connections.
- Test changing topology and fast instances under shaped shutters.
- Dice adaptive subdivision for a panoramic dicing camera. It needs Cycles' ray differentials at the film centre.
- Dice adaptive subdivision on linked objects, meshes with shape keys or a user `rest_position`, and objects with particle systems.
- Keep one dicing across shutter samples for deformation motion blur. Each sample is diced separately today.
- Compare smooth shading on displaced adaptive meshes with Cycles. `tests/dicing.py` checks edges, displaced positions and undisplaced normals only.
- Add a curve primitive so 800,000-segment hair (hair/hair_reflection) fits in memory. Tessellation needs 6.4 million triangles.
- Export Hair and Principled Hair closures on Curves objects. `hair_geometry` passes no shader graph, so they keep the fallback material.
- Follow the strand axis for hair closures on tessellated tubes. Thick curves use triangle edges today and the exporter warns.
- Export the Huang Principled Hair model, and linked Color, Melanin or Tint, which need a logarithm in value graphs.
- Find why Metal reads zero from members appended to `PrincipledMs` or `ShaderSurface` once the struct is passed by value. Hair borrows existing fields to avoid it.
- Intersect ribbons facing each ray. Camera-facing strips are wrong for shadow and bounce rays.
- Export Diffuse BSDF Roughness as Oren-Nayar. Both texture/sky_single scenes use 0.5 and their meshes differ from Cycles by up to 2x under the low Sun.
- Sample the baked Sky Texture environment by importance. Diffuse surfaces now reach it by BSDF sampling only.
- Export Sky Texture worlds with a mapped Vector or a linked Background Strength.
- Apply object ray visibility to mesh-light sampling, volume phase rays and subsurface walks.
- Add the light-centered volume proposal to grouped light selection.
- Validate the CUDA sphere light, ray visibility and volume proposal on a CUDA worker. They were written without a device.
- Match adaptive displacement across UV seams and material slots.
- Match curved, tapered ribbons and round strands with Hair BSDF.
- Support animated VDB density, temperature and color together.

## Camera and input

- Test rolling shutter and exposure on a moving grid.
- Add fisheye and panoramic depth of field.
- Match OCIO looks, displays and Blender gamma.
- Check guided OIDN through glossy and transparent edges.
- Verify EXR normals, depth edges and transparency thresholds.
- Check Pixel Jitter schedules and support custom offsets.
- Check adaptive stopping on rare bright paths and low coverage.

## Workers

- Preserve last CUDA stage on cancellation (moving asset, seed 37, index 1).
- Keep Omarchy controller-only across farm builds, dispatch and retries.
- Compare split Mac/pc1–pc5 renders with unsplit output after disconnects.
- Keep a farm job's finished build when the connection drops, so a flapping link does not rebuild both backends.
- Install Linux Blender 5.3 with NumPy inside WSL on pc1–pc5, so corpus references stop depending on the Windows install.
- Bring pc3 back onto the tailnet. It has been offline for every corpus farm run.
- Run corpus farm jobs through the Mac reverse bridge, so a Linux controller can route Metal as well.

## Ingestion

- Close the gaps where bent ribbon segments join. An emissive Curves arc rendered as ribbons is about 1% darker than Cycles.
- Read named attributes on Curves objects in shader graphs. The exporter warns and drops the link.
- Export deforming Curves and point clouds for motion blur. Only the object transform moves.
- Render point clouds above 838,860 points. Their spheres exceed the triangle limit and the exporter omits the object.
- Record which .br records each object instance produced, so the ingestion report can account per instance.
- Capture generated Geometry Nodes volumes and Mantaflow caches for snapshot-only lowering alongside file-backed OpenVDB samples.
- Capture several frames per ingestion package for animation and motion blur.
- Lower surface graphs from the ingestion snapshot without Blender.
- Package custom OpenColorIO configurations with the ingestion source.
- Check ingestion replay between Blender versions and between macOS and Linux.
- Reload sounds, fonts and cache files after redirecting absolute paths during ingestion replay.
- Sandbox Blender at the OS level while it loads untrusted libraries for ingestion.

- Investigate deterministic Blender Bevel UV evaluation for the eight texture coordinate scenes while retaining raw evaluated values.

## Deferred until performance work resumes

- Recover room CPU performance at matched error while preserving panel variance and dark masks.
