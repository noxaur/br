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
Fast motion can step between samples. Rolling shutter remains unsupported.

Use [shutter checks](../tests/shutter.py) for split exposures and changing topology.
Check [media](medium-fields.md) for closed boundaries.

## Particle hair

Emitter and path visibility are independent. Curves Info Intercept uses strand V, so emitter UVs are unavailable.
Ribbons face the camera, not each ray. Systems above 65,536 render segments use four-sided tubes and keep every step.
Above 262,144 segments export keeps each path as a straight taper and warns.
The dense reflection scene has 800,000 segments. Its 6.4 million triangles exceed the corpus 4 GB guard.
Curves Info reads zero on mesh geometry, as in Cycles. The emitter of a hair system often shares its material.

## Displacement

Blender evaluates supported height and vector fields on the render mesh using temporary Geometry Nodes.
Tangent displacement uses the render UVs and falls back to a face edge without UVs.
Combined displacement and bump subtracts interpolated vertex height to avoid counting the slope twice.

Adaptive subdivision chooses a power-of-two level from the dicing camera or object-space target.
It estimates at most 262,144 subdivided quads per mesh and warns when capped.
Local coarsening handles quad patches with propagated fields. Triangle edges still differ from Cycles in the two dicing wireframe scenes.
