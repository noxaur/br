# Open requests

## Next

- Add a public end-to-end wake check using an idle, authorized worker with a confirmed sleep state and a private relay.
- Provide an opt-in way to retrieve complete remote fixture logs after reviewing them for private worker paths and credentials.
- Isolate the persistent orthographic image residual at 256 spp after Generated coordinates are restored.
- Compile spatially varying world and lamp inputs beyond uniform folding and the direct environment map.
- Validate propagated rest coordinates through shape keys combined with topology changes.

## Corpus

- Preserve curved dense particle paths and ray-facing ribbons through secondary bounces.
- Isolate light linking with receiver masks across seeds.
- Match native LuxCore camera, materials, lighting and film before scoring.
- Distinguish optional simulation caches from missing dependencies.
- Give br-metal its own compiled-kernel cache (an `MTLBinaryArchive` under `build/`). Once the user's Metal cache passes the 256 MiB corpus cap, every corpus Metal step recompiles (20–80 s) and can reach `--timeout`.
- Print a Metal stage on stderr the way `cuda stage=` does, so a black-box timeout names kernel compile or render.
- Apply the black-box slow-first-call rule (`tests/blackbox.py --cold-timeout`) to the other Metal gates. `tests/camera_shift.py`, `tests/metal_dense.py` and the parity scripts keep fixed per-call timeouts.
- Decide whether to restore or remove `com.apple.metal.aside-parity100-20261218` in the Darwin user cache directory. An earlier run set the 284 MiB Metal cache aside there; nothing reads it now.

## Shading and lights

- Test mixed Multiscatter GGX with grazing caustic suppression.
- Validate anisotropic skin walks with textured radii across material slots.
- Check grazing Charlie sheen and tint against microfiber.
- Test independent bump normals in metal/glass mixes.
- Preserve exact 32-bit integer values across shader nodes beyond float32 precision.
- Match embedded texture remapping, clipping and normal transforms.
- Check Light Path flags after phase connections and tinted shadows.
- Validate pixel Wireframe at grazing silhouettes.
- Propagate second derivatives through nested bump heights.
- Check mirrored UV tangents with split normals and nonuniform scaling.
- Support independent Coat Normal.
- Verify linked Coat Tint on grazing rough metal.
- Test textured steel coat under indirect light.
- Check mixed-lobe diffuse and glossy bounce limits.
- Match mixed-lobe visibility under mapped skies.
- Extend exact mirrors beyond powered Suns with legacy controls.
- Preserve finite GPU means across float32 sample overflow.
- Extend blocker linking to Suns, volume samples and filtered glass connections.
- Match Beckmann conductor tails and complex-IOR angular reflectance beyond the equivalent GGX fit.
- Compare per-hit Ambient Occlusion against the vertex bake on coarse meshes.
- Add direct lamp sampling for rough Refraction BSDF and test grazing total internal reflection.
- Validate photometric IES textures against calibrated Cycles lights.
- Validate film and dispersion on conductors and stacked glass.

## Glass and portals

- Test linked transmission on nested absorbing shells.
- Support Generated coordinates in layered glass Noise Bump.
- Match `lit_caustics` at 2° Sun, roughness 0.021, both switches on.
- Compare filtered glass with hidden transmission and Light Tree on/off.
- Test sharp glass across slab diagonals and offset controls.
- Move a thin lens across nested glass during exposure.
- Check nested relative IOR and total internal reflection.
- Extend portal masks beyond binary radial depth mixes.
- Verify fractional emissive mixes and endpoints.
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
- Export Clip End and stop camera rays there.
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
- Document numeric boundaries and texture row order with CLI examples.
- Diagnose duplicate `camera` and `hit_clamp` records.
- Fuzz argument order and missing or repeated flags with replays.
- Check adaptive stopping on rare bright paths and low coverage.

## Workers

- Preserve last CUDA stage on cancellation (moving asset, seed 37, index 1).
- Schedule seeded extended CI with failure uploads once it fits.
- Keep Omarchy controller-only across farm builds, dispatch and retries.
- Compare split Mac/pc1–pc5 renders with unsplit output after disconnects.
- Keep a farm job's finished build when the connection drops, so a flapping link does not rebuild both backends.
- Install Linux Blender 5.3 with NumPy inside WSL on pc1–pc5, so corpus references stop depending on the Windows install.
- Bring pc3 back onto the tailnet. It has been offline for every corpus farm run.
- Run corpus farm jobs through the Mac reverse bridge, so a Linux controller can route Metal as well.
- Write `scene.br` with LF line endings on Windows, so exports hash the same on every host.
- Run `tests/scene_tests.py` and `tests/corpus_farm.py` on the Omarchy controller. Their throwaway checkouts inherit the real `*-omarchy` kernel name, so `tools/corpus.py` refuses to render in them.
- Let `tests/corpus_farm.py` find `git` and the shell tools when Blender is installed in `/usr/bin`. It drops every `PATH` folder that holds a `blender`.
- Describe the flat scene matrix folder in the `tools/corpus_bias.py` usage text when the audit lands. Its reader already takes the flat `report.json` as one run and still reads older matrices through their `runs` list.

## Ingestion

- Warn in the exporter when it skips a Grease Pencil or light probe object.
- Export the Cycles pixel filter. Blackman-Harris edges leave RMSE 0.015 on light_linking/shadow_link_emissive_curves_points, 0.004 with Box.
- Close the gaps where bent ribbon segments join. An emissive Curves arc rendered as ribbons is about 1% darker than Cycles.
- Read named attributes on Curves objects in shader graphs. The exporter warns and drops the link.
- Export deforming Curves and point clouds for motion blur. Only the object transform moves.
- Render point clouds above 838,860 points. Their spheres exceed the triangle limit and the exporter omits the object.
- Record which .br records each object instance produced, so the ingestion report can account per instance.
- Expand volume voxels into the ingestion snapshot.
- Capture several frames per ingestion package for animation and motion blur.
- Lower surface graphs from the ingestion snapshot without Blender.
- Package custom OpenColorIO configurations with the ingestion source.
- Check ingestion replay between Blender versions and between macOS and Linux.
- Reload sounds, fonts and cache files after redirecting absolute paths during ingestion replay.
- Sandbox Blender at the OS level while it loads untrusted libraries for ingestion.

- Locate and pin the missing active texture for `reports/big_quad_50452` from a verified upstream source.
- Investigate deterministic Blender Bevel UV evaluation for the eight texture coordinate scenes while retaining raw evaluated values.

## Deferred until performance work resumes

- Recover room CPU performance at matched error while preserving panel variance and dark masks.
