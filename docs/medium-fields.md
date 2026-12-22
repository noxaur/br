# Media and light linking

- Use closed, outward-wound boundaries. Test each lens origin for occupancy. A single camera-inside flag fails when a lens straddles glass.
- An open glass sheet with constant absorption uses `medium ... interior open` and a named `boundary MATERIAL ID` without `closed` or `camera`. Front-face transmission activates absorption until the next hit, even beyond the sheet's bounds. Back-face transmission clears it. A ray escaping directly to the world drops the open medium. Finite volume emission along that ray still sees the absorption. A transparent branch of a mixed glass surface crosses the same boundary. The eight `open-water` cases in `tests/cycles_live.py` check these paths at seed 237. Spatial fields extend half the longest sheet dimension beyond each side of the boundary bounds. Longer finite paths use the nearest edge coefficients outside this lattice. This approximation keeps distant geometry from changing interpolation near the sheet.
- A consistently oriented planar volume-only mesh with one material uses `boundary MATERIAL ID sheet` and an open interior. The transparent placeholder identifies a null crossing. It consumes no transparent bounce and contributes no surface to depth or normal passes. The `open-sediment` cases cover both directions, world escape, zero transparent bounces, overlapping media, shadows, isotropic scattering and Fournier–Forand scattering. For a nearby mesh light, the direct estimator samples the phase and intersects the selected triangle, counting misses as zero. This avoids the area estimator's inverse-square peak.
- The pinned `volume/implicit_volume.blend` scene combines a sediment plane with spatial water. Replay at 64 × 64, 256 spp, depth 9, seed 237. Check both named boundaries and the absence of volume omissions as well as image error. A passing image alone can miss these small surfaces.

  On Blender 5.3.0 `02f0899d78e3`, both exports have an empty warning list, a 2³ sediment field with Fournier–Forand scattering and a 97³ water field. The 21 live water and sediment comparisons passed on Linux CPU, CUDA, Mac CPU and Metal. The full scene still misses its 32-sample limit.

  | Samples | Linux and Mac CPU RMSE | Metal RMSE | Limit |
  |---|---:|---:|---:|
  | 32 | 0.04836 | 0.05196 | 0.04684 |
  | 256 | 0.03100 | 0.02768 | 0.04612 |

  On an RTX 5060 the 32-sample CUDA replay timed out after 90 seconds (exit 124). The 256-sample CUDA diagnostic was stopped after 12 minutes without an image.

- Relative IOR assumes strictly nested constant dielectrics. Intersecting shells need separate evidence.
- Sparse density indexes X fastest. Missing entries are vacuum. Each source sees the accumulated optical depth in front of it.
- `radius R` is a disk facing each receiver, Blender's Soft Falloff. `radius R sphere` is a uniformly emitting sphere.
  Receivers inside a sphere see its radiance from every direction. A disk there lost the linked-light corpus scene.
- Point and spot lights in media also draw a distance centered on each light, balanced against the
  transmittance draw. Distance sampling alone left the inverse-square peak as noise. The grouped GPU estimator balances the selected light against the same per-light distance draw.
- `object N nodiffuse`, `noglossy` and `notransmission` let rays of that type pass, by the scatter that produced the ray.
  A transmitted ray also sees objects visible to transmission. Mesh emitters hidden this way are still light sampled.
- Receiver masks filter analytic light contributions. Shadow blocker membership is a separate question. Isolate them before attributing a linking error.

See the [medium checks](../tests/medium_fields.py) and [open cases](../REQUESTS.md).

For homogeneous axis-aligned mesh volumes, the exporter writes `volume_exit_priority` after the medium. On a camera ray, the box exit takes precedence over a triangle lying on the same plane within the box face. The `fog-on-floor` control and its two offsets of ±0.001 distinguish this tie from a gap or a floor within the volume.

## Volume-only point clouds

For a static homogeneous cloud, append `points N` and N world-space `x y z radius` groups to the medium before any `hidden` mask. A primary ray enters at the closest front crossing. Cycles clears the object volume on a world miss. A new ray starting inside a point sees its exit unless `cull_exits` follows the points. The exporter reads Embree's sphere back-face setting for CPU renders when available and otherwise uses the native Cycles culling rule. The choice travels with the scene across devices.

The seeded `point-volume-dense` test distinguishes these modes with a finite panel and a point lamp. At Blender revision 02f0899, the Linux reference with two-sided spheres averages 0.3889 and the Mac reference with culled exits averages 0.2959. Motion and spatial coefficients for volume-only clouds remain unsupported.

## Participating media

Blender resolves the frame of an OpenVDB sequence before export. The exporter reads active voxels and tiles in the shader’s grid order and retains a one-voxel zero border. It accepts affine transforms with zero-background float or float-vector grids. The live exporter clips inactive values and resamples independently transformed channels onto the last referenced grid with trilinear filtering. Resampling is bounded to 4,194,304 candidate sites. Object-space coefficients use the Cycles object scale. World-space coefficients are per world unit. The ray direction keeps its length when transformed into index space so the integration variable stays in world units.

The exporter also reads evaluated Mantaflow arrays and uses temporary Geometry Nodes to expose generated grids. A geometry set can contain both mesh and volume components. The probes are removed after collection. Missing grids, bad transforms, unsupported phase inputs and unclosed shells produce diagnostics. A surface on a mesh remains in the scene alongside its medium. For grid surfaces the exporter pads active voxels according to the interpolation mode. Ray marching uses exposed faces of occupied 8³ leaves clipped to the padded bounds. The other integration mode uses the padded bounding box.

For a file-backed volume, ingestion stores the active indices, a membership bit per grid, RGB values, transform and grid order in the content-addressed snapshot. Snapshot-only export selects the union of grids used by the shader. It handles a subset of the live value operations. Use the normal package export for evaluated modifiers, mesh boundaries and full Blender graphs.

### Scene records

A `volume_node ID OP ARGS...` uses the same numeric operations and earlier-node references as a material graph. Its scope ends at the next field. The medium header still carries phase parameters. Append the following suffix after any geometry and visibility records.

```text
field NX NY NZ SCATTER ABSORPTION EMISSION [PHASE] CHANNELS ACTIVE [scalar] [INDEX RGB ...]...
```

The three outputs are RGB node IDs. Optional `mie_hg DIAMETER` and `mie_draine DIAMETER` records reference a scalar node in each of the two fitted Mie lobes. The loader apportions scattering between them. Only one lobe carries absorption and emission. The alternative `fournier_forand IOR BACKSCATTER` uses two scalar nodes and samples by inverting the integrated forward cone. Interpolation weights the parameters by local scattering so that a neighboring vacuum cell cannot change the phase.

The phase continuation evaluates bound base colors on diffuse receivers. On metallic Principled receivers it samples a GGX direction and combines the scattering intervals before and after reflection, retaining one continuation with the corresponding probability correction. Each reflected continuation consumes a glossy bounce and a total bounce. Legacy squared image emitters enter the volume light distribution independently of surface light sampling.

All coefficients must be finite. The loader evaluates the graph on the host for each backend. A dense procedural field uses zero channels and zero active entries. Otherwise each increasing index has one triple per channel. A single scalar channel may use the compact `scalar` form. There are at most eight channels, 1024 sites per axis and 4,194,304 supplied sites. Each sparse row corresponds to an active coordinate, including explicitly active zeros. The shader only sees attributes supplied by the field.

Procedural meshes use a finite lattice. Compact sparse fields interpolate input attributes at subvoxel positions before evaluating nonlinear graphs. Subdivision is bounded by 524,288 refined sites and 32 subdivisions per axis. Larger fields retain native spacing. Transport samples trilinear coefficients, so sharp ramps, nonlinear transitions and cubic filtering can still differ from Cycles.

A `shell N` contains N consistently outward-wound triangles. The optional `placements N` suffix on a homogeneous shell holds N row-major 3×4 object-to-world transforms. Each placement has independent occupancy, including mirrored and coincident copies. A scene accepts 16 global definitions and 32 independently masked glass interiors. Additional shell copies are bounded at 1024 copies and 1,048,576 copied triangles. `hidden MASK` excludes camera, diffuse, glossy, transmission, phase and shadow rays with bits 1, 2, 4, 8, 16 and 32 respectively.

### Integration and evidence

The renderer splits each segment at domain boundaries and ordered shell crossings. Within each step it adds extinction and source across active media and integrates the constant-coefficient source analytically, including the zero-extinction limit. Emission and transmittance use the same subdivisions. Scattering uses a piecewise optical-depth proposal with a uniform tail and a matching density for the light-centered proposal. A zero volume bounce setting still permits one direct scattering event.

Constant world coefficients use a large domain extending at least 800 optical depths in the thinnest nonzero channel. The exporter warns for unbounded emission in a clear channel. Camera-relative coordinates at extreme scene scales, open or implicit boundaries, highly disparate voxel scales, coated phase receivers, and ray-depth-driven material graphs need further evidence.

The [paired corpus results](medium-replays.md) include errors and missing evidence. The [black-box checks](../tests/medium_fields.py) keep the failed scenes, render logs, reference arrays and seed under the configured artifacts folder.
