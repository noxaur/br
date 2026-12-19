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
Ribbons face the camera, not each ray. Systems above 65,536 render segments use four-sided tubes and keep every step.
Above 262,144 segments export keeps each path as a straight taper and warns.
The dense reflection scene has 800,000 segments. Its 6.4 million triangles exceed the corpus 4 GB guard.
Curves Info reads zero on mesh geometry, as in Cycles. The emitter of a hair system often shares its material.
Hair BSDF and Principled Hair (Chiang) export as closures on ribbons. On tubes they follow triangle edges and warn.
The Huang model and linked Color, Melanin or Tint keep the fallback material and warn.

## Curves and point clouds

Curves objects export their control points as Catmull-Rom tubes, or ribbons when Curves Shape is Rounded Ribbons.
Every curve uses the first material slot, as in Cycles. Small objects get 32-sided tubes with eight pieces per segment.
Point clouds export as triangulated spheres with the area of the true sphere, also using the first slot.
Both stop refining near one million triangles per object.

Generated coordinates are object coordinates on both, not the bounding box.
Intercept and Thickness are linear between control points even though the tube follows the spline.
Point Info and point attributes are constant over each sphere. Named attributes on Curves are not exported.
Light linking, shadow linking and ray visibility apply to both.
Check [emitter geometry](../tests/emitter_geometry.py) against Cycles before changing any of this.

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
