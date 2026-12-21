# Blender 5.3 shader node inventory

**75 of 97 node types have image checks for a limited use.** A type counts once regardless of socket count, operation count or frequency in scenes. This measures breadth. No row claims full Cycles parity.

| Family | Partial | Unsupported probe | Unverified | Total |
| --- | ---: | ---: | ---: | ---: |
| Input | 16 | 1 | 5 | 22 |
| Texture | 13 | 0 | 0 | 13 |
| Value | 26 | 5 | 3 | 34 |
| Closure | 18 | 0 | 5 | 23 |
| Output | 2 | 0 | 3 | 5 |
| **Total** | **75** | **6** | **16** | **97** |


The [material comparisons](material-compiler-results.md) cover Metallic BSDF, Refraction, Toon,
Vector Curves, Bevel, packed Type C IES, Radial Tiling and the Preetham and Hosek-Wilkie skies.
The inventory still records diagnostics from the default IES and Sky probes in its JSON.
Those default configurations differ from the image controls.

## Reproduce

```sh
python3 tools/shader_coverage.py --json > build/shader-coverage.json
```

The [inventory](../tools/shader_coverage.py) probes export and associates existing image evidence. It does not rerun the image suites.
A failed route says nothing about unrelated sockets. Use [scene tests](corpus.md) to judge impact.

## Blackbody temperature chart

The surface test covers 16,384 integer temperatures. On the Blender blackbody scene, linear MAE fell from 0.54410 to 0.00933 CPU and 0.00964 Metal. Volume emission needs separate evidence.
