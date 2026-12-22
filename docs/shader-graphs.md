# Shader graphs

Start with the [exporter](../tools/export_blender.py), [CPU interpreter](../src/shader/) and [GPU interpreter](../src/gpu/shared/shader.inc).
Use the [inventory](shader-coverage.md) to distinguish an exported operation from a tested image.

The exporter shares socket conversion, group traversal and operations across domains.
The same value instructions run at surface hits, world misses and analytic light samples. Uniform lamp, world and volume inputs can fold at export.
[Displacement](geometry.md#displacement) supports point attributes and procedural vertex fields.
Pixel Wireframe uses the mean projected width of the two ray differentials.
Supported Generated volume fields use a 33³ lattice on axis-aligned boxes.
Fine detail can alias. A uniform Mix Shader factor weights the coefficients of compatible volume phases. Lamp graphs can use Object Info from the evaluated instance. A perspective Window checker world uses a repeated tile projected from the ray direction. A world or lamp can also run a spatial color and strength program. Unavailable attributes or closures produce exporter diagnostics.

## Emission programs

A vector linked to an Emission node's Color socket uses `bind NAME emission_vector ID`.
Its negative components survive multiplication by nonnegative strength.
The ordinary `emission_color` binding still clips negative components to zero.
The transform, procedural and pattern charts render both forms.

```text
world 1 1 1
mat sky 0 0 0
node sky camera camera_ray
node sky indirect color 0.05 0.2 0.3
node sky visible color 1 0.5 0.25
node sky rgb mix camera indirect visible
node sky root closure_radiance rgb
bind sky surface root
shade world sky
```

Use `shade lamp NAME` after a local lamp, or `shade sun NAME` after a sun.
The receiving record supplies the power, visibility and geometric normalization.
The program multiplies that power. A domain accepts one binding and requires
an emission-only root. Empty, Add and Mix branches are allowed. World space
position is the ray direction at infinity. The incoming vector points back
along the ray. World branches see the actual path, including transmission. Ray Depth includes the Cycles emission step even when Is Camera Ray is true.
Analytic emitters see the Cycles emission evaluation flags and an extra depth
step, on direct samples and ray intersections alike. Area UVs use the sampled
point on the lamp. A narrow spread can use a projected disk proposal. Its
density enters both sides of MIS, with rejected samples contributing zero.

`ValueBuilder` accepts the same ordered node declarations without a closure.
Call `finish` with the output names, then `ValueProgram::evaluate` with a point,
context, UV and texture sampler. Outputs are typed scalars or triples without
material clamping. Volume transport remains separate.

The byte-addressed program reserves seven of 256 lanes for zero, position and
UV. Each instruction starts with room for up to three lanes. Aliases use no
storage. A whole program has up to 64 closure expressions, independently of
the value count. Partial property bindings retain their 64-instruction limit.
The exporter diagnoses exhausted storage, recursion, 128 nested links and
4096 expanded outputs. The CLI rejects oversized programs.

See [focused Cycles results](shader-domains.md) for tests and limitations.

## Scene records

```text
mat paint 0.5 0.5 0.5 principled 0 0.5
node paint p position
node paint u x p
node paint low value 0
node paint high value 1
node paint t clamp u low high
node paint a color 0.1 0.2 0.8
node paint b color 0.9 0.3 0.1
node paint rgb mix t a b
bind paint base_color rgb
bind paint roughness t
```

References point backward within one material. A whole `surface` binding excludes other bindings.
Unsupported value links can fall back independently. A failed closure branch can lose the entire surface, including emission.
Check exporter warnings before debugging transport.

Graph images accept `closest`, `linear` or `cubic` with an explicit `_repeat`, `_extend`, `_clip` or `_mirror` suffix. Bare `closest` and `linear` retain repeat addressing. Each cubic B-spline tap follows the chosen extension. Image Alpha uses the same coordinates and footprint as Color. When both are linked for straight-alpha sRGB, the graph unassociates the filtered channels before decoding with `srgb_to_linear 0 rgb`. The exporter restores HDR scale after filtering.

`rgb_to_hsv 0 rgb` and `hsv_to_rgb 0 hsv` convert triples. The zero selects the standard mode. RGB Curves and Vector Curves accept uniform inputs and a varying factor. A linked dielectric diffuse weight can exceed one through `principled_weight` or `closure_diffuse_weight`. Existing `base_color` and `closure_diffuse` records still saturate.

## Surface closures

A frontend can emit values and closures with no Blender node identifiers in the program.
The final `bind` selects one root. For example, this material moves camera rays two units
along negative Z and absorbs other rays.

```text
mat gate 0 0 0
node gate p position
node gate offset color 0 0 -2
node gate destination add p offset
node gate direction color 0 0 0
node gate tint color 1 0.5 1
node gate jump closure_portal tint destination direction
node gate black closure_empty
node gate camera camera_ray
node gate root closure_mix camera black jump
bind gate surface root
```

A zero direction preserves the incident direction. A crossing consumes the transparent
budget and increments Portal Depth. The destination is absolute. Older portal, glass
and image-emission records remain valid CLI inputs. Constant smooth Principled boundaries
use the compact glass instruction to keep the opaque and refracting fractions in one
Fresnel and Filter Glossy decision. Linked and layered transmission uses surface closures.

A Mix Shader can choose between two Ray Portal closures with a varying
fractional factor. The exporter compiles the factor as a graph. The
[portal test](../tests/portal_mix.py) uses the sign of world X to select
25% or 75% of a mirrored exit. With seed 33001 it checks both halves of
the exported image and the Cycles reference against the weighted sums
of the two tinted emitters. The legacy radial mask is checked separately.

For an Automatic Box camera, a signed radiance program with only emission,
empty or Lambertian surroundings and no analytic lights can use the Cycles 5.3
raster sampler. This matters for unbounded arithmetic such as division near
zero, where a subpixel difference can dominate the whole image. Explicit jitter,
motion blur and non-Box filters retain their own sampling paths.

Repeat zones unroll within the graph expansion budget. Bundle fields retain their defining
group and iteration. Closure calls bind arguments in the caller and evaluate the body in
its defining scope. A direct runtime path, occlusion or geometry iteration count produces
Blender's constant-count diagnostic and forwards the initial values. Eevee-only outputs
are disconnected in Cycles and the exporter reports the affected socket.

## Geometry queries

A surface program may use geometry queries from a normal chain, an emission
branch or another value expression. The example casts a ray, computes a
beveled normal and measures ambient occlusion on object 7.

```text
node paint p position
node paint dir color 0 0 -1
node paint reach value 2
node paint result raycast p dir reach 7 2 0
node paint radius value 0.05
node paint rounded bevel radius 7 8
node paint axis normal
node paint ao occlusion reach axis 7 0 16
```

`raycast` takes a position, direction, maximum ray parameter, source object
number, flags and output field. Bit 0 restricts hits to that object. Bit 1
applies a small minimum distance for a ray starting on the surface. Offset
bump evaluations raise the minimum distance to 1.1 times the sample offset.
An object with a trailing `noraycast` is invisible to global queries.

| Field | Triple |
| --- | --- |
| 0 | Hit, same object, distance. A miss returns the requested maximum distance. |
| 1 | Hit position |
| 2 | Facing shading normal |
| 3 + 2k | Interpolated RGB or vector in corner slot k, counted from the last graph attribute |
| 4 + 2k | Alpha in X for the same slot |

Missing hit data reads as zero. The exporter reserves space for named hit
attributes together with local attributes within the eight corner slots.
The hierarchy includes triangles, ribbons, round segments and spheres.
Each shutter interval uses the evaluated instance poses for that interval.
Curve hits use the ray parameter even for non-unit directions.

`occlusion` takes a distance, normal, object number, flags and 1–128 samples.
Bit 0 restricts the query to the same object and bit 1 reverses the normal.
Global occlusion uses shadow visibility. The returned triple contains the
fraction of unblocked cosine-weighted rays in each component. The sampler
uses hit barycentrics to vary the azimuth and elevation at each shading point.
The originating face is excluded by matching its object and corner positions.

`bevel` takes a scalar radius, object number and 1–128 samples. The interpreter
projects cubic disk samples along three axes and weights the local intersections
by their projected densities. The sampler uses hit barycentrics for its seed,
accumulates all intersections and skips diffuse and shadow paths. Cycles uses
path random numbers, a bounded hit reservoir and a minimum PDF test. A linked
normal receives the difference between the rounded and initial shading normals.

## Finite area light textures

A reflected transform reverses the exported U axis to keep the emitting side
correct. The light shader reverses U again for the texture lookup so the
gradient still follows the original local X axis. For straight-alpha sRGB
TIFF tiles in an external `.tx` file, Cycles associates alpha and filters
in encoded space. When the Alpha output is connected, it divides the
filtered color by alpha before decoding sRGB. Packed images use Blender’s
linear image loader.
Blender exposes the image buffer already decoded and premultiplied.

The pinned `image_mipmap_area_light` failure came from both effects. Cycles
5.3.0 (`02f0899d78e3`) sets the UV differentials to zero for sampled lamps
in `kernel/geom/shader_data.h` (`shader_setup_from_sample`). Its texture
lookup therefore uses the base level. The [area replay](../tests/area_texture.py)
checks the original scene and sidecar hashes, renders the authored cache
setting at three resolutions and repeats the 64-pixel render with the cache
off. This result applies to finite lights. World and surface lookups
have different ray footprints.

```sh
python3 tests/area_texture.py build/br \
  build/corpus/cache/blender/image_mipmap/image_mipmap_area_light.blend \
  build/area-replay --seed 237
```

At 32 spp and 64 × 64, the [previous CPU replay](../tests/shader_domains_replay.json)
measured 1.39065 RMSE. Mac CPU now measures 0.03603 with the cache off
and 0.03603 with it on. The cache-on results were 0.06072 at 32 × 32
and 0.02437 at 128 × 128. The five `mirrored-area` cases in
[cycles_live](../tests/cycles_live.py) isolate UV orientation on camera
and diffuse paths, midpoint filtering, linked alpha and packed images.

## Tabulated inputs

Packed Type C IES with TILT=NONE uses cubic interpolation of the angular
photometry and the Cycles D65 conversion. Preetham and Hosek-Wilkie sky
responses use isolated directional textures from Blender. The material
program evaluates the direction at each hit. These textures are filtered
approximations. Radial Tiling computes segment IDs directly. For constant
sides and roundness it samples Blender's field in polar coordinates for
the remaining outputs. Sharp sector boundaries and very large radii can
differ from direct evaluation.

## Shading decisions

- Generated coordinates follow original points or Blender’s propagated rest positions. Recomputing from deformed bounds makes textures slide. Missing correspondence still warns.
- Numeric surface links preserve signed radiance. Explicit emission still clips negative colors.
- Integer Math truncates float inputs. Use `integer N` for a signed 32-bit literal. Integer links retain all bits, including intermediate results. Float consumers receive the numeric conversion.
- Voronoi uses W alone in 1D and XYZ plus W in 4D. The 1D lattice hashes floating-point coordinates. Using integer PCG there changes the pattern.
- Linear HSV/HSL ramps use a 257-entry lookup. Check narrow transitions against Cycles.
- Camera-visible point lights evaluate Is Camera Ray as false in Blender 5.3. Treating them like mesh emitters inverted the red/green [control](../tests/transport.py).
- Hair BSDF and both Principled Hair models scatter around the strand in every direction, so no hemisphere is culled. Keep Cycles' Coat sampling: it draws the primary lobe with Roughness and gains energy under broad light. Huang samples microfacet reflection, transmission, internal reflection and higher orders. The component-wise `ln` operation supports linked hair pigmentation and returns zero on nonpositive inputs. See [hair checks](../tests/hair.py).
- Translucent scatters into the opposite hemisphere. Diffuse and glossy Toon measure angular falloff about the normal and mirror direction respectively. Glossy Toon retains diffuse path labels. Rough Beckmann and GGX Refraction combine explicit lamp samples with transmitted rays using the projected microfacet density and refraction Jacobian.
- Ambient Occlusion is baked at vertices. Small occluders between vertices can disappear.
- Preserve branch normals when mixing closures. A single averaged normal changes both highlights. Nested bump heights replay the inner normal at each offset, including its own height samples through second order. Blender 5.3 holds the inner normal fixed in the live curvature control. Exported layers use the optional `center_normals` suffix to reproduce this behavior.
- Clamp individual diffuse colors before adding them. Clamping the sum loses valid energy. The double-diffuse Cycles control returns red 1.75.
- Transparent crossings preserve direction and scattering depth. Camera and shadow paths share the crossing budget.
- Graph emission participates in light sampling. Small bright regions can be noisy with area sampling. Legacy portal-dependent image emission remains hit-only.
- Physical Metallic BSDF graphs carry `conductor DISTRIBUTION ETA K` before any film suffix. ETA and K are RGB nodes. F82 uses `f82 DISTRIBUTION EDGE_TINT` with an RGB tint. Glossy uses `glossy DISTRIBUTION` for constant reflectance. Beckmann and Ashikhmin-Shirley evaluate their own responses with a GGX sampling proposal.
- Sheen uses the Cycles LTC tables. The directional albedo determines how much light reaches the layers below.
- Subsurface graphs use `walk`, `legacy` or `skin` before anisotropy, IOR and roughness. Burley omits the walk parameters. The exporter scales Burley and Legacy radii by 0.25/π. Skin computes its radius per channel at the entry point.
- Principled transmission samples a wavelength from 380 to 780 nm at the first dispersive interface. The path reuses it for subsequent interfaces, including the back of a slab. The refractive index follows the Cauchy formula with the Fraunhofer d, F and C lines. The CIE 1931 observer and D65 illuminant give a signed linear Rec.709 weight. Standalone `closure_glass` with the legacy `optics` suffix still starts a path with a three-band sample. The [optics test](../tests/surface_optics.py) checks the distinct responses of both closures at an oblique edge.
- Dielectric thin film remains an RGB approximation. Metallic films integrate three Airy orders against the Cycles color matching functions. See the [stacked and conductor controls](../tests/surface_optics.py).
