# Principled CUDA per-channel overflow experiment

Scratch 75004550df9d9f782dd306d85ee3dc98f990e82a, parent b43f9fde. Applies to CUDA --fp64-accum. No production or Metal changes. The earlier sharp sampling discontinuity and default FP32 range limits remain.

## Reproduction

Use overflow_props.py and its siblings from 1f3637c. The diagnostic accepts the renderer path and the folder containing those controls.

```sh
python3 -I siblings.py /path/to/br-gpu /path/to/1f3637c/scratch/sharp_steel
```

Each run uses 192×256, depth 2, seed 20261217 and 16 spp. The mask bits 1, 2 and 4 identify red, green and blue. Each selected power is multiplied by 5e37. Healthy channels are compared as raw 32-bit words. Scaled channels use the existing overflow_props classification, including its 1e-4 relative tolerance and infinity rules. The rectangle .10 with red alone changed also checks each --sample-range i 16 at count 1, retaining the full sequence mask. The script exits unsuccessfully on any mismatch.

On render-pc4, the parent changed 25,312 of 98,304 healthy channels on the whole frame and 124,077 of 1,572,864 across the ranges in each lighting mode. The new pin changed zero in both comparisons. Both modes also fixed the .001 mirror, which previously changed 628, 644 or 614 healthy channels depending on the scaled channel. For symmetric scaling in forced BVH mode, both lighting modes passed 36/36 at 1 and 16 spp, worst relative error 3.472e-7, 73,301 accepted infinities per mode. All nine panel PFM controls at seed 170887, 64 spp, both accumulation and both lighting choices matched b43f9fde exactly, 36/36. The separate pc5 Lambert composition requires its own validation.

## Scope of the algorithm and proof

The vector-level hugeTerm check decides whether to call the helper. Each scalar uses the same threshold 2^115, also diverting nonfinite values. A diverted channel writes its product to the existing double pixel sum and retains the preceding float accumulator. A healthy channel keeps the ordinary float update. For a sampled panel this update is made to the local panel term before the common throughput multiplication. For grouped fallback it uses the already evaluated unoccluded term, with attenuation if applicable. The proposal distribution is unchanged. A different light power can alter selection in a multi-light group, so unchanged channels are not generally invariant across different sampling decisions.

Sibling.lean checks the selection and sequencing of updates on arbitrary bit-pattern types. The model assumes identical inputs and ordinary update functions, a correct vector trigger, disjoint channel storage and no effects from discarded computations. It does not verify compiler contraction, upstream products, group selection or the CUDA binary. The earlier Wide.lean arithmetic assumptions still apply. Lean 4.24.0, Std only. The three single-step declarations use no axioms. The sequential theorem depends on Quot.sound.

## Expanded validation

The public diagnostic passed 108/108 on pc4 with automatic traversal. All six asymmetric masks across nine fixtures and both modes had zero changed sibling bits and zero classification faults. This includes rectangles, ellipses, a point and an absorbing medium. The 16 individual ranges are included only for the red-only .10 rectangle in each mode. Evidence on pc4 is in ~/.cache/br-sharp-9ff/over under red-sib.log, sib.log, siblings.log, sibbyte.log, sibcross.log and sib-lean2.log.
