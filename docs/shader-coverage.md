# Blender 5.3 shader node inventory

**67 of 97 node types have image checks for a limited use.** A type counts once regardless of socket count, operation count or frequency in scenes. This measures breadth. No row claims full Cycles parity.

| Family | Partial | Unsupported probe | Unverified | Total |
| --- | ---: | ---: | ---: | ---: |
| Input | 16 | 5 | 1 | 22 |
| Texture | 11 | 2 | 0 | 13 |
| Value | 23 | 10 | 1 | 34 |
| Closure | 15 | 7 | 1 | 23 |
| Output | 2 | 0 | 3 | 5 |
| **Total** | **67** | **24** | **6** | **97** |


## Reproduce

```sh
python3 tools/shader_coverage.py --json > build/shader-coverage.json
```

The [inventory](../tools/shader_coverage.py) probes export and associates existing image evidence. It does not rerun the image suites.
A failed route says nothing about unrelated sockets. Use [scene tests](corpus.md) to judge impact.

## Blackbody temperature chart

The surface test covers 16,384 integer temperatures. On the Blender blackbody scene, linear MAE fell from 0.54410 to 0.00933 CPU and 0.00964 Metal. Volume emission needs separate evidence.
