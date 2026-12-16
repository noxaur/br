# CUDA Principled overflow experiment

Scratch b43f9fde050084cd5ae9ce18f2a88e4e05d11e95, parent 7d256eb6, CUDA only. The separate sampling boundary problem is unresolved. No release recommendation.

With --fp64-accum, the Principled direct-light path diverts huge contributions to the current pixel's double sum before narrowing them to float. This covers the area and VNDF terms, the ordinary exhaustive term, and the existing grouped huge fallback. The grouped pick and its final addition are unchanged. Each pixel has one writer per sample launch. Contributions are positive and L is consumed only by the terminal addition in this code. The ordering of double additions can change. The early deposit assumes no subsequent nonlinear processing of L. The default FP32 accumulator retains its range limitations.

## Public results

On render-pc4, queue-admitted, public CLI, 192×256 depth 2. Use overflow_props.py and its siblings from 1f3637c scratch/sharp_steel. The grouped option must precede --fp64-accum. Inspect the JSON counters since the check command can return success with failures. The comparison scales the unit-power frame and allows relative error 1e-4. It checks infinity for unrepresentable values with the original borderline tolerance.

At seed 20261217, 5e37 and one sample, both stock 9ff3666 and 7d256eb6 had 6506 unexpected infinite channels for rectangle .10, 25605 for rectangle .30 and 7288 for ellipse .10 in exhaustive mode. The grouped mode had none for those cases at one sample. On 7d256eb6 rectangle .001 was already clean at one sample.

| b43f9fde with --fp64-accum | Cases per mode | Worst relative error | Accepted +inf per mode |
|---|---:|---:|---:|
| Seed 20261217, 1 and 16 spp, automatic traversal | 36 | 3.472e-7 | 73301 |
| Seed 3153771, 1 and 17 spp, forced BVH | 36 | 3.432e-7 | 72679 |

All 144 comparisons across both modes passed. No NaNs, unexpected infinities or finite-value failures. These cases include the absorbing medium. Powers were 1e30 and 5e37. A separate forced BVH comparison used seed 170887, 64 spp, 96×64 depth 2. All 36 PFM files matched 7d256eb6 byte for byte across nine public panel scenes, both grouping choices and both accumulation choices. At seed 7, 16 spp all seven ordinary scenes matched main in both modes with default accumulation. Host evidence is under ~/.cache/br-sharp-9ff/over on pc4.

## Proof limits

Wide.lean was checked with the verified Lean 4.24.0 on pc4 using Std. All three theorems depend on propext, Classical.choice and Quot.sound. modelError expands the additive error of the four-factor deposit for separate rounded operations. depositBound assumes a common bound on the three propagated multiplication residuals and the final addition residual. range assumes the step bounds for positive finite factors and checks the exponent range of each product. Zero factors are outside that exponent model. The source expression corresponds to the separate operations only in the absence of contraction. There is no proof of generated instructions, the validity of upstream factors, trigger coverage, accumulator lifetime, or end-to-end output. The product of throughput and BRDF, geometry factors and transmittance are still prepared in float. Other paths can still overflow before reaching the accumulator.
