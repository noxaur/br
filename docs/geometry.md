# Geometry and motion

Assets use local space. Instance transforms are row-major 3×4 local-to-world matrices.
Motion endpoints must have the same handedness. Interpolating across a reflection can collapse the geometry.

```text
camera 0 0 3 0 0 0 0 1 0 50
mat panel 0 0 0 emission 1 .5 .25
asset card
patch panel 2 -.5 -.5 0 .5 -.5 0 .5 .5 0 -.5 .5 0 displace 0 .1 .1 0
endasset
instance card 1 0 0 -.6 0 1 0 0 0 0 1 0
instance card 1 0 0 .6 0 1 0 0 0 0 1 0 motion 1 0 0 .6 0 1 0 .3 0 0 1 0
strand panel 8 3 -.9 -.8 0 .05 0 -.7 0 .035 .9 -.8 0 0
```

## Sampled shutters

Blender export samples 16 equal-probability shutter intervals. Whole-scene snapshots preserve topology changes and keep lights, cameras and geometry synchronized.
For top-to-bottom rolling shutter, the header is `shutter N rolling duration q1 ... qN`.
The sorted quantiles and duration are fractions of the shutter interval. The N snapshots are uniformly spaced at interval midpoints.
For row `y` counted from the bottom, each quantile `q` selects the snapshot containing `duration*q + (1-duration)*(1-y/height)`.
Fast motion and short scanline exposures can step between snapshots.

Use [shutter checks](../tests/shutter.py) for split exposures and changing topology.
Check [media](medium-fields.md) for closed boundaries.

## Particle hair

Emitter and path visibility are independent. Curves Info Intercept uses strand V, so emitter UVs are unavailable.
Each exported particle path retains its distinct render steps at every density. A `strand` record
ends in `ribbon` for a strip that faces each incident ray, or `round` for a tapered round strand.
Each span uses one BVH primitive. Adjacent ribbon spans share both edges of the cross section
at a bend. Without either suffix, the side count selects a tessellated tube.

Curves Info reads zero on mesh geometry, as in Cycles. The emitter of a hair system often shares its material.
Hair BSDF, Chiang and Huang follow the strand axis, including on tessellated tubes.
For noncircular Huang hair on modern Curves, the exporter samples Blender’s point normals,
including tilt. The optional final vector of `closure_hair_huang` gives the major axis.
The exporter mixes in transparency where the circular strand extends past the projected ellipse.
The [hair checks](../tests/hair.py) compare three tilts against Cycles at an oblique viewing angle.
Linked Color, Melanin and Tint are evaluated at each hit. See the [hair checks](../tests/hair.py).

## Curves and point clouds

Curves objects sample Catmull-Rom keys with the first material slot. Small emissive tubes keep
triangles for mesh light sampling. Point clouds use equal-area triangulated spheres until the
object exceeds its triangle budget, then switch to `sphere material x y z radius` with optional
`point_attr r g b a` channels. Native round strands and spheres share the triangle light distribution.
Area and radiance guide selection. A sampled triangle uses uniform area.
For a sphere or tapered round span, sample uniform solid angle toward its
bounding sphere and intersect the actual primitive, including any round
join. A miss contributes zero. The same directional density weights BSDF
hits. Long thin spans can have many misses. Camera-facing ribbons remain
hit-only.

Generated coordinates are object coordinates on both. Intercept, Thickness and named point
attributes interpolate linearly between curve keys. Curve-domain attributes are constant along
each strand. Point Info and point attributes are constant over each sphere. Light linking,
shadow linking and ray visibility apply to both. Motion keys include local positions and radii
when deformation is enabled. Changing topology uses the evaluated shutter snapshot.
See [emitter geometry](../tests/emitter_geometry.py) and [moving and dense points](../tests/point_instances.py).

## Displacement

Blender evaluates supported height and vector fields on the render mesh using temporary Geometry Nodes.
Tangent displacement uses the render UVs and falls back to a face edge without UVs.
Combined displacement and bump subtracts interpolated vertex height to avoid counting the slope twice.

Adaptive subdivision follows Cycles' DiagSplit and EdgeDice, so both renderers draw the same triangle edges.
The exporter dices the limit surface of a trailing subdivision modifier, displaced or not. It supports perspective, orthographic and panoramic dicing cameras, the offscreen scale, object-space edge length, n-gons and earlier modifiers.
Displacement follows the limit normal. Generated coordinates follow the undeformed limit surface. Undisplaced smooth faces keep the limit normals. True displacement recomputes smooth normals from adjacent unit triangle normals.
At UV and material seams the first displacing triangle supplies the offset for a shared vertex.
Each shutter sample reuses the reference patch coordinates, triangle connectivity and displacement offsets until the base topology changes.
Temporary meshes preserve shape-key basis coordinates, user `rest_position` attributes, library links and particle emitters.
Run `python3 tests/dicing.py build/br` for [live Cycles checks](../tests/dicing.py) with a rejected control per case.

A degenerate panoramic projection, a particle instance or simulation modifier, more than 1,048,576 triangles or a base mesh above 262,144 corners falls back with a warning.
The fallback uses one power-of-two level for displaced meshes, capped at 262,144 quads, and the modifier's render level otherwise.
