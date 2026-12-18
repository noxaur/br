# Open requests

## Next

- Isolate the persistent orthographic image residual at 256 spp after Generated coordinates are restored.
- Compile spatially varying world and lamp inputs beyond uniform folding and the direct environment map.
- Validate propagated rest coordinates through shape keys combined with topology changes.

## Corpus

- Match Hair and Principled Hair BSDF on the strand and ribbon close-ups.
- Preserve curved dense particle paths and ray-facing ribbons through secondary bounces.
- Isolate light linking with receiver masks across seeds.
- Match native LuxCore camera, materials, lighting and film before scoring.
- Distinguish optional simulation caches from missing dependencies.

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
- Match Cycles patch splits in displacement/dicing_camera and displacement/offscreen_dicing. Both miss the wireframe threshold at 128 spp.
- Add a curve primitive so 800,000-segment hair (hair/hair_reflection) fits in memory. Tessellation needs 6.4 million triangles.
- Add Hair BSDF and Principled Hair (Chiang) closures on all backends. Three corpus hair scenes still use the fallback material.
- Intersect ribbons facing each ray. Camera-facing strips are wrong for shadow and bounce rays.
- Export Curves objects with shader graphs and point clouds as spheres (light_linking/shadow_link_emissive_curves_points).
- Decide whether the exporter may bake Sky Texture worlds with Blender. The precomputed sky tables are not in the shipped kernel sources.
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

## Ingestion

- Warn in the exporter when it skips a point cloud, Grease Pencil or light probe object.
- Export point clouds as spheres.
- Record which .br records each object instance produced, so the ingestion report can account per instance.
- Expand volume voxels into the ingestion snapshot.
- Capture several frames per ingestion package for animation and motion blur.
- Lower surface graphs from the ingestion snapshot without Blender.
- Package custom OpenColorIO configurations with the ingestion source.
- Check ingestion replay between Blender versions and between macOS and Linux.
- Reload sounds, fonts and cache files after redirecting absolute paths during ingestion replay.
- Sandbox Blender at the OS level while it loads untrusted libraries for ingestion.
- Make exports of `displacement/dicing_camera.blend` byte-reproducible. Two direct exports differ in the last float digit on 30 triangles.

## Deferred until performance work resumes

- Recover room CPU performance at matched error while preserving panel variance and dark masks.
