# Shader graphs

Start with the [exporter](../tools/export_blender.py), [CPU interpreter](../src/shader/) and [GPU interpreter](../src/gpu/shared/shader.inc).
Use the [inventory](shader-coverage.md) to distinguish an exported operation from a tested image.

The exporter shares socket conversion, group traversal and operations across domains.
Surface graphs run at hits. Uniform lamp, world and volume inputs fold at export.
[Displacement](geometry.md#displacement) supports point attributes and procedural vertex fields.
Pixel Wireframe uses the mean projected width of the two ray differentials.
Supported Generated volume fields use a 33³ lattice on axis-aligned boxes.
Fine detail can alias. A uniform Mix Shader factor weights the coefficients of compatible volume phases. Lamp graphs can use Object Info from the evaluated instance. A perspective Window checker world uses a repeated tile projected from the ray direction. Unsupported spatial lamps and arbitrary world graphs still warn.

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

## Shading decisions

- Generated coordinates follow original points or Blender’s propagated rest positions. Recomputing from deformed bounds makes textures slide. Missing correspondence still warns.
- Numeric surface links preserve signed radiance. Explicit emission still clips negative colors.
- Integer Math truncates inputs and uses 32-bit arithmetic. Float registers can round results beyond ±2²⁴.
- Voronoi uses W alone in 1D and XYZ plus W in 4D. The 1D lattice hashes floating-point coordinates. Using integer PCG there changes the pattern.
- Linear HSV/HSL ramps use a 257-entry lookup. Check narrow transitions against Cycles.
- Camera-visible point lights evaluate Is Camera Ray as false in Blender 5.3. Treating them like mesh emitters inverted the red/green [control](../tests/transport.py).
- Translucent scatters into the opposite hemisphere. Diffuse Toon uses a cone with angular falloff. Beckmann Refraction samples only transmission and omits explicit lamp sampling.
- Hair BSDF and Chiang Principled Hair scatter around the strand in every direction, so no hemisphere is culled. Keep Cycles' Coat sampling: it draws the primary lobe with Roughness and gains energy under broad light. Filter Glossy widens Chiang only. See [hair checks](../tests/hair.py).
- Ambient Occlusion is baked at vertices. Small occluders between vertices can disappear.
- Preserve branch normals when mixing closures. A single averaged normal changes both highlights. Second derivatives through nested bump heights remain approximate.
- Clamp individual diffuse colors before adding them. Clamping the sum loses valid energy. The double-diffuse Cycles control returns red 1.75.
- Transparent crossings preserve direction and scattering depth. Camera and shadow paths share the crossing budget.
- Graph emission participates in light sampling. Small bright regions can be noisy with area sampling. Legacy portal-dependent image emission remains hit-only.
- RGB dispersion and thin film are approximations. Validate stacked interfaces separately from a single layer.
