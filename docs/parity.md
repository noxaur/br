# Cycles parity

Use the [feature matrix](parity-v1.json) for tested subsets and the [corpus](corpus.md) for scene compatibility.
Neither gives a universal parity percentage. A shader node can pass one route while failing in a real material.

## Scene compatibility report

`./br export scene.blend scene.br --report scene.json` records manual settings, approximations, unsupported features and warnings.
Inspect the image even with a clean report. The pilot missed visible hair without warning.
Use an [ingestion package](ingestion.md) to keep the source, its files and a scene snapshot with the export. Its report also lists objects the exporter skipped without a warning.

## Feature summary

| Question | Evidence |
| --- | --- |
| Does the graph survive export? | [Shader inventory](shader-coverage.md) and [graph limits](shader-graphs.md) |
| Does it move and shade correctly? | [Geometry](geometry.md), [media](medium-fields.md) and [mixed scenes](acceptance.md) |
| Are we comparing the same pixels? | [Camera and film](camera-film.md), [shift](camera-shift.md) and [private references](liberty-prime.md) |
| How do I reproduce a failure? | [Testing](testing.md) and [open cases](../REQUESTS.md) |

## Decisions worth keeping

- Compare scene-linear images across independent seeds. CPU and GPU sampling precision differs. Byte equality is useful for unchanged paths on the same backend.
- Keep the original glass slab and a shifted control. The Cycles dark line moved with the face diagonal and persisted at 16,384 samples. Disabling slab shadows cut peak blue error from 0.00423 to 0.0000302 at zero bounces. More samples cannot resolve that discrepancy. See [direct-light controls](../tests/transmission_blender.py).
- Match per-ray bounce limits and Filter Glossy before changing Fresnel. Both affected the same low-transmission slab. The [transmission suite](../tests/transmission.py) isolates them.
- A Sun hidden from camera rays can still appear in glass. Blender 5.3 creates Suns with camera visibility off. Keep visibility tests independent.

## Pixel Jitter

Blender can share one subpixel offset across a frame. The guided update schedule was measured on Blender 5.3 CPU.
Check [coverage](../tests/pixel_jitter.py) before assuming another device uses the same sequence.
