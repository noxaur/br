# Blender render jobs

The offline comparison runner expands an authored job into enabled view layers
and stereo views. The first output keeps the existing filenames. Additional
outputs have numbered directories, independent of layer names. Each has its
own scene, linear reference and candidate. The report records the layer and
eye of every output and its image error. The job uses the largest ratio of
Combined RMSE to its own limit. Any exporter omission still prevents a pass.

For example, with the pinned sources in the local cache, run

```sh
python3 tools/corpus.py run blender/camera/camera_stereo_perspective --backend cpu --aux --size 64 --spp 32 --depth 9 --seed 237
```

The Blender bridge exports one evaluated layer at a time and restores the
enabled layers before invoking Cycles. For stereo it requests a single
interleaved EXR and reads named view channels. A layer with Combined
disabled retains that fact in `authored_combined`. As in the earlier runner,
the reference enables Combined for comparison. The optional Alpha, Depth
and Normal diagnostics are per output. Alpha in br measures surface coverage,
which can differ from an opaque film's Combined alpha. The RGB score says
nothing about arbitrary AOVs, Cryptomatte, compositing or denoising.

The standalone Blender exporter accepts `--eye left` or `--eye right`.
The following records extend the existing camera grammar.

| Record | Meaning |
| --- | --- |
| `camera_response R G B dRdu dGdu dBdu dRdv dGdv dBdv` | RGB gain at the lower left and its two raster derivatives |
| `mirrorball` | Reflect a parallel ray about the visible hemisphere |
| `equisolid FOV W H F` | Field of view in degrees, sensor dimensions and focal length in mm |
| `fisheye_polynomial FOV W H K0 K1 K2 K3 K4` | Blender radial polynomial with a constant term and four coefficients |
| `stereo OFFSET DISTANCE START END` | Signed eye offset, convergence distance (zero for parallel), pole merge angles in radians |

For ordinary stereo use -1 for both angles. Spherical stereo without a
pole merge uses 2 for both angles, outside the latitude range. Orthographic
stereo, toe-in and arbitrary multi-camera rigs remain unsupported.

The comparison keeps Blender's built-in scene-linear Rec.709, ACEScg or
Rec.2020 space. Blackbody and Wavelength graph values transform into that
basis. This does not implement arbitrary OCIO configurations or spectral
transport.

## Static OSL subset

The bridge opens files offline with automatic script execution disabled.
It matches internal single-closure shader adapters by tokens and socket
signature. Supported closures include diffuse, Oren–Nayar, reflection,
refraction, transparency, translucency and isotropic volume scattering.
Custom camera support reduces bounded straight-line affine raster arithmetic
to a centred perspective camera with a fixed axial offset and affine RGB
throughput. Two closed thin-lens patterns use concentric disk sampling
with either explicit settings or the camera's focus and aperture attributes.
The camera compiler checks every branch and parameter before replacing
the disk helper with a built-in lens. It rejects active procedural swirl,
general calls, external source and traces.

The optional `camera_response` record uses normalized bottom-up raster
coordinates. The gain must stay between zero and one million throughout
the film. The renderer clips negative extrapolated gain outside the film
and applies it to each Combined sample before tracing. Geometry passes
do not inherit the gain. Try `python3 tests/camera_film.py build/br
--blender none --seed 646415` for a seeded pixel-by-pixel replay.

The candidate uses br graph operations and camera records. For these cases
the reference uses Cycles with trusted OSL templates generated from the
recognized model. It does not load supplied OSO or compile arbitrary
authored text. These comparisons check the reduced semantics and cannot
independently validate the source reduction or reproduce behavior that
exists only in opaque bytecode. Blender's dependency audit is not a sandbox.

## Camera-free images

A camera-free job needs one selected UV mesh, a single bake material and
a unique write-only image. The bridge uses the target's stored generated
dimensions for aspect, including a cleared file target whose output file
does not yet exist. It allocates a fresh float target for Cycles at the
comparison resolution. It does not read a saved bake as a reference.

For supported Roughness and Normal jobs br interpolates mesh attributes
over the UV triangles, with a second conservative footprint behind the
interior. A separate coverage render distinguishes untouched texels from
black. The unextended candidate is retained before margin processing.
Boundary interpolation, weighted shader mixes and adjacent-face margins
are approximate. The eight-neighbour margin extension does not follow
seams through mesh adjacency. One covered texel at low resolution is weak
evidence even if the whole image passes. Procedural bevel normals, AO,
Combined, selected-to-active and jobs without a unique target remain gaps.

## Replays

```sh
python3 tests/render_jobs.py build/br --seed 595210
python3 tests/render_jobs.py build/br --seed 646415
python3 tests/cycles_passes.py build/br --seed 595210 --keep build/veil-replay
python3 tests/cycles_correctness.py build/br --only ggx-peak
python3 tests/camera_film.py build/br --seed 595210
```

The generated test combines a transparent stereo film, an offset emissive
cube, a second layer without solids and a disabled Combined switch. It also
checks a separate roughness bake, a restricted camera and refusal of an
extra include. Failures retain Blender inputs, renderer files, diagnostics
and the replay command. The veil seed exposed a missing sample on a smooth
surface behind a transparent edge. The film pass now applies the opacity
threshold separately from sampling the shader's closure weights.

## Additional camera and mesh replays

The public record `cube_cross SCALE` places the left, front, right and back
views across the middle row of a four-by-three grid. The top and bottom
faces sit above and below the front view. Scale multiplies shifted raster
coordinates before face selection. Unused cells contribute zero. The OSL
bridge recognizes this layout by matching a closed token sequence with one
finite scale parameter. It also accepts isotropic GGX and Beckmann
microfacet adapters with constant alpha and reflection, refraction or glass
mode. General programmable cameras, dynamic distributions and anisotropic
OSL microfacets remain outside this subset.

Motion samples interpolate the two surrounding authored keys at each of
the existing 16 shutter strata. Object transforms use up to 128 intervals.
For mesh velocity attributes, br keeps the evaluated frame topology and
moves its points by local velocity times elapsed seconds. When motion is
disabled it keeps that frame mesh fixed. Tangent and sign attributes come
from the MikkTSpace frame of the requested UV layer in mesh space.

Run `python3 tests/shutter.py build/br --seed 595210` for the animated
velocity and disabled-motion pair, and `python3 tests/camera_film.py
build/br --seed 646415 --blender none` for the cube cross controls.

The CUDA and Metal light samplers honor the public `max_bounces N` point,
spot and area light option. It limits direct sampling at path vertices.
An actual ray hitting a lamp can still see its emission. The camera-film
test exercises a pair of coincident lights with different limits, both
with and without hit clamping. The live room and blocker controls run with

```sh
python3 tests/cycles_live.py build/br-metal --only light-max-bounces --only cast-shadow-off --strict
```

## Evaluated Grease Pencil layers

The job bridge requests `--grease-pencil` from the exporter. Standalone
exports without this option retain the skipped-object warning. The option
turns visible perspective and orthographic drawings into camera-only
triangles. Simple fills use the drawing's fill IDs. A cyclic outline with
no fill ID stays hollow. Line radii, vertex colors and opacity come from
the evaluated drawing, with a smooth opacity fade below a pixel. Lit layers
use diffuse shading and unlit ones use emission.

This approximates Blender's separate drawing composite. Joins, caps, dots,
material randomization, lighting, partial transparency and painter order
can differ. Masks, multiple contours of one fill, holdouts, textured
paints and unsupported gradient stops generate warnings. Linear and radial
RGB gradients use stroke-space coordinates and a shader ramp. Run `python3 tests/render_jobs.py
build/br --seed 595210` to replay a thin outline and its filled counterpart.

## Tangent maps and film samples

A Tangent node that explicitly names a missing UV layer returns zero.
Without any UV maps, an unnamed UV tangent instead uses the vertex positions
projected onto a sphere. The exporter computes MikkTSpace tangents over the
triangulated mesh and projects them onto the shading plane at each hit.

The `sampler tabulated_film` record selects the first two dimensions of
Blender 5.3's tabulated Sobol sequence. The exporter uses it for static
panoramic cameras and scenes with no light records or a single area
emitter, with ordinary scrambling distance and no explicit jitter.
For a single area emitter, surface lighting also draws the two coordinates
of the Cycles light sample at dimension 17 plus 16 per path step.
Other light selections and scattering draws use br's path sampler. A range uses the full sample count to define the table
and each sample's absolute index, including on GPU. Run
`python3 tests/cycles_sampling.py build/br --seed 646415` to compare a
position-emitting plane and an off-axis rectangular light with Cycles at full and partial sample ranges.

## Gaussian point clouds

The optional world-space primitive has the following form. All vectors
are three numbers. X and Y are orthogonal unit vectors. Their cross
product is the third principal axis.

```
splat MATERIAL CENTER SCALE X Y OPACITY [harmonics INVERSE L0 L1 L2 L3] [point_attr R G B A ...]
```

Scale gives the three positive standard deviations. Opacity is greater
than 0.01 and at most 1. As in Cycles, the exporter drops splats with no
extent above the 0.01 opacity cutoff. Intersection uses closest approach
in the Gaussian frame and a stochastic opacity test at the world-space
hit. CPU and device floating-point evaluations can produce different
draws. The devices also quantize the two axes with octahedral encoding.

The optional harmonics block contains three rows of the inverse linear
object transform and 16 RGB triples in increasing band and order. It
occupies seven attribute slots. The shader node `splat_color` evaluates
the coefficients along the local ray, adds the 0.5 offset and returns
encoded RGB. The exporter applies the sRGB transfer function. A named
radiance attribute still takes precedence over the synthesized value.
The current conversion assumes Rec.709. Sheared ellipsoids and continuous
instance transforms are unsupported. The shutter exporter samples
evaluated clouds and applies authored point velocities in seconds.

Run `python3 tests/camera_film.py build/br --blender none --seed 646415`
to reproduce the rotated ellipsoid, directional color, malformed record
and camera gain checks. Failure artifacts include the input and command.

## Diffuse shading and evaluated coordinates

The OSL adapter recognizes the single Burley diffuse closure with a
clamped color, roughness and normal. It binds the live sockets to a
`burley` closure. Both CPU and GPU apply the incident and outgoing
grazing factors during light evaluation and path continuation. Other
programs still require their own recognized template.

For Geometry Nodes instances, the exporter looks up supported named
fields on the evaluated instances point cloud. It uses the persistent
instance path and checks the world transform before reading a value.
Nested instances without a matching transform fall back to the existing
property lookup. Generated coordinates on meshes with only Array
modifiers use the evaluated texture space when there is no separate
texture mesh or shape key deformation.

Volume fields can project position into camera and window space, or use
an explicit object's inverse transform. A volume sample has no surface
UV interpolation and returns zero for ordinary UV. Direction-dependent
Normal and Reflection coordinates and panoramic Window projections other
than equirectangular remain unsupported in these spatial fields.

## Internal volume boundaries

A medium may use `shell N partitioned` followed by N oriented triangles.
An entry while inside leaves the medium active. An exit while outside
leaves it inactive. This matters when a Mirror modifier welds a retained
cap inside the finished volume. The exporter checks for a closed convex
exterior and a welded internal rim before emitting this form for a
nonmanifold mesh of up to 256 triangles. An open box still warns.

For a segment that starts inside the shell, br infers occupancy from the
previous crossing along that ray. A change of direction inside a divided
medium can therefore differ from carrying Cycles' volume stack across
bounces. Ordinary closed shells retain their previous crossing rule.
Run `python3 tests/medium_fields.py build/br --blender none --seed 646415`
for opposite-direction extinction and emission probes.
