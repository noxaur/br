# Sharp panel review on 9ff3666

Experimental scratch only. No changes to shared HEAD, no integration or release. The CPU review candidate is 049ba3f7cb585dfebeb66b8d2566d61a269cbeb1 on refs/scratch/sharp9-lazy. The GPU sources match 7d256eb6b5dcc4fb0bf31d1d6a5d8d2491529e33 on refs/scratch/sharp9-separate. Original baseline 1f3637c remains available. The new Metal meshContribution helper is preserved. All numerical work used upstream queue admission on render-pc2 and render-pc4. No archived blind cases were used.

## Public differential on pc2

Pinned prior to candidate development, protocol f5ae4c6799416d772785634026ef7d4621d60d78e08a1d045d5c38d9e9d5bb1d. Four CPU threads, 128×96 depth 2, 1024 spp, seeds 714701–3. Original Cycles twin frames and analytic footprint were reused. The candidate CPU sources are identical from 9a2b044 through 7d256eb. Public mean core energy divided by Cycles and vertical width follow.

| Material | Core main | Core candidate | Width main | Width candidate |
|---|---:|---:|---:|---:|
| Steel .02 | .832392 | .999783 | 1.377827 | .999775 |
| Steel .05 | .854591 | 1.000169 | 1.321553 | .999906 |
| Steel .08 | .925034 | 1.000500 | 1.146028 | 1.000037 |
| Steel .10 | 1.000755 | 1.000755 | .999477 | .999477 |
| Steel .20 | 1.000288 | 1.000288 | .999948 | .999948 |
| Multiscatter .05 | .854712 | 1.000310 | 1.321555 | .999906 |
| Dielectric .05 | .854131 | 1.000168 | 1.258257 | .999694 |
| Mixed .05 | .854909 | 1.000072 | 1.236397 | .999788 |
| Rolled .05 | .866891 | .999886 | 1.120157 | .999484 |
| Mesh .05 | .854420 | 1.000441 | 1.322447 | 1.000039 |

For steel .05, core standard error .002066 on main and .000239 on candidate. Total energy .999808 and 1.000180. The remaining ordinary comparisons are unchanged to printed precision.

A single, independently seeded confirmation used fresh rotations about Z and translations parallel to the floor, with the camera, light and geometry transformed together. This tests invariance on eight public scene families with the same references. It is not a new independent Cycles dataset. No tuning or reruns. Candidate core ratios on the six sharp cases span 1.000085–1.000648. Steel .05 .857897 to 1.000161 ± .000104. All six .10 and .20 outputs byte identical. pc2 records in ~/.cache/br-sharp-9ff/ include protocol.py, red.log, floor.log, once.json and fresh.log, latter SHA256 3fcf36a4003fff248205f6da15d7c0e41eedf79c593b4eb84efc7b61d910ef81.

## pc4 CUDA and CPU

The stock alpha floor was 0.01. Only lobes newly sharpened below that floor enter the new strategy. This choice protects ordinary modes and leaves their pre-existing variance. At master 1520157727, 6×64 spp, depth 2, nine public fixtures excluding the named holdout, both steel .05 cases pass. The CPU retains 24 failures and CUDA retains 27, including two energy, 13 RMS and 12 tail failures. The worst CUDA case was glossy .10 mirror panel RMS 3.3454 vs .0595. No thresholds changed.

At 16 spp seed 7 all seven ordinary fixtures including the small lamp and diffuse match main on CPU and both CUDA modes. On 7d256eb6 at 1024 spp, five paired CPU seeds 87121–5, median candidate/main fixed-sample cost 1.0264 lamp, 1.0271 steel .20, 1.0281 glossy .10, 1.4524 steel .05. Earlier combined matched-quality lamp loss of 6.1% remains part of the record.

A split floor gave exact CPU halves on six cases per machine. On CUDA the ordinary side showed 42 channel differences on the boundary column for one seed, 54 for another. The same counts occur when main renders its own mixed scene vs its own ordinary image. Reducing triangle extent reduced the counts. These boundary differences remain reported.

## Translation and contact

At x=4194304, a two-triangle clear floor under a wide lamp lost 14.6% against a single triangle on the first CUDA attempt. Using exact constant coordinates alone corrected the axial case but rotating around X reproduced losses up to 23.2%. Relative triangle tests fixed that loss while leaving a 3.00248× small-lamp energy error when computing the lamp vector in world coordinates. Using the same local frame for sampling and visibility resolved the latter. The first implementation failed sealed/0.1 at 1.95× tolerance. Recentring the hit and retaining its low part made both sealed seeds zero. Giving the CUDA displacement its own rounded product restored ordinary bytes.

The latest CUDA pin passed 90/90 in each mode, including 18 tiny lamps against Cycles, 24 origin, 27 segment and 21 contact profiles. The .001 and .05 translated small lamp matched origin exactly at shifts 128, 65536 and 4194304 in forced linear and BVH modes. Oblique two/single ratios .999924, .999891 and .999983 were independent of translation in the tests. The far closed screen retains raw summed RGB/3 about 1.468e-12. True 1e-5 and .01 gaps give .442 and 267.675. No global epsilon change. World-space BVH slab bounds and media remain potential limitations.

## Other retained limits

M4 independently confirmed ordinary source dispatch, media and shading on dbe0c67. Earlier M4 mixed split comparison had 2496/2148 differing channels, maximum 3.05e-5. Mapped .20 gave 5085/4353 changes vs stock. A texture can override its scalar input, so all mapped materials conservatively use the capable pipeline. CUDA recentering and the dedicated rounded multiply are CUDA only. Do not infer validation of later Metal changes from the earlier run.

Previous 1f3637c lamp misses on CPU 70, CUDA 9505, M4 9274/9193 remain recorded. Earlier 5e37 failures at 16 spp included samples whose individual radiance exceeded binary32 as well as sum overflow. A wider terminal sum cannot recover an already infinite sample. The earlier sharp and sampling experiments, including rejected V and all sealed flags, are unchanged. The standalone visibility experiment failed and was abandoned.

The Lean audit in the sibling proofs directory specifies which exact identities and conditional error bounds were checked. It provides no end-to-end compiler, sampling distribution, or renderer proof.

## Deferred CPU evaluation on 049ba3f

The CPU evaluates the second weight only after the sampled direction passes geometric and visibility checks. The cross product is local to the sharp branch and rect_mis is kept out of line. Timing measures all three changes together. On pc4 six paired 1024 spp seeds gave 36/36 identical frames against the preceding sharp CPU, including ordinary frames identical to stock. Median render time relative to main was .9968 for the lamp, .9916 for steel .20, .9930 for glossy .10 and .9971 for diffuse. Steel .05 mirror and occluded took 1.377 and 1.322 times main, or .945 and .938 times the earlier candidate. Six mixed CPU comparisons matched. The same 24 ordinary gate failures remain.

On pc2 six seeds 4517839–44 at 512 spp and four threads gave 36/36 identical images against the earlier sharp CPU. Ordinary images matched main. The .05 and rolled .05 panels cost 1.406 and 1.410 times main, or .938 and .950 of the previous candidate. The mesh .05 case was 1.023 times both baselines. The .10, .20 and diffuse controls took 1.008, 1.011 and 1.004 times main. Timing variation limits conclusions on small differences.

CUDA on 7d256eb6 matched all 28 grouped vs exhaustive comparisons and four scale checks at 1e30. Four independent CPU sums of single lights passed against both CUDA modes, including the partial third group and occlusion. Mixed-mode checks used the controls from 1f3637c. Extreme radiance remains outside this result.

## Public time to target on pc4

049ba3f vs 9ff3666, four CPU threads, 96×64, depth 2, paired seeds 38295817, 199358229 and 2011532699. Alternating order, 4, 16, 64, 256, 1024 and 4096 spp. The grid checked both executable hashes and each source and Cycles reference against metrics before rendering. Grid SHA256 da32c8d4b2815eb0e05b673edcc77611a48c94d70530a30880e6da7dd593e77b. Scorer SHA256 560a4a7d9ce28b68dc2591766a3bce01f0ff8170edfcaf57d9d7c8e7335107d9. Records under ~/.cache/br-sharp-9ff/quality on pc4. Errors are RMS of RGB means divided by mean reference intensity in the region. Time is median render-only ms. The two smallest levels use five timing replicates. Each target is the geometric midpoint of the common error interval across all six curves, using the first downward log-log bracket.

There was no common target for either sharp full frame or its off-mirror region. These are measured pairs. No extrapolated speed ratio is available.

| Steel .05 | Main 4096 ms / error | Candidate 4 ms / error | Candidate 4096 ms / error | Main / candidate off-mirror error at 4096 |
|---|---|---|---|---|
| Mirror | 1334 / 1.899 | 2.15 / .256 | 1826 / .00556 | 22.674 / .418 |
| Occluded | 1415 / 2.225 | 2.22 / .405 | 1899 / .00974 | 21.102 / .427 |

At 4096 spp mirror and occluded candidate energy ratios were .99998 and 1.00002. At this sample count a three-seed estimate of full-frame bias after subtracting seed variance was .631 and .905 on main, .00181 and .00225 on candidate. This noisy estimate includes reference uncertainty. It is not a convergence guarantee.

| Ordinary case | Target | Median candidate/main time | Paired ratios | Off-mirror median |
|---|---:|---:|---|---:|
| Small lamp .20 | .612 | 1.0063 | .9951, 1.015, 1.006 | 1.0048 |
| Mirror .20 | 3.646 | 1.0020 | .9989, 1.002, 1.006 | .9995 |
| Glossy .10 | 12.708 | 1.0017 | 1.016, .9964, 1.002 | 1.0029 |
| Off-axis .20 | 3.173 | 1.0009 | 1.001, .9956, 1.007 | 1.0100 |

The reachable targets include large errors. Equal time at these targets does not imply ordinary quality passes the frozen gates.

## Blocker at the sampling boundary

The public mirror and small lamp were rendered with the following constant roughness values on pc4 at 256 spp, 96×64, depth 2, seeds 19970 through 19977. The reported noise is the square root of mean per-pixel sample variance across seeds, divided by the grand mean. This experiment has no Cycles reference and cannot establish bias.

| Control | .09999999403953552 | .1 |
|---|---:|---:|
| Mirror CPU | .026917 | 9.199256 |
| Mirror CUDA both modes | .027155 | 20.644558 |
| Small lamp CPU | 2.067598 | 3.925145 |
| Small lamp CUDA both modes | 2.409083 | 3.983618 |

The two inputs are adjacent when stored in binary32. Decimal .0999999999 rounds to the same value as .1. It, .1 and the next larger binary32 match main numerically in every frame. The adjacent smaller value changes every frame. The discontinuity in estimator variance is a risk for spatial and temporal stability.

For the mapped test on steel_r05_mirror, add the following before the material, leaving its constants alone. Append the suffix below to both floor triangles, replacing U with the same constant in all six positions.

```
tex texel 2 1 linear
row 3dcccccc3f800000000000003dcccccd3f80000000000000
```

```
 mr texel linear_extend U 0 U 0 U 0
```

At U=.5625, .625, .6875, seeds 19970 and 19971, CPU tracks sharp, sharp, ordinary within .000016 of the corresponding constant image. CUDA in both modes matches sharp, ordinary, sharp exactly. Increasing U reverses the choice. The alternate constant CUDA images differ by up to 381.61 and 426.78. On stock CUDA the original adjacent constant inputs differ by at most .000153 over three seeds. Uniform two-texel maps match the respective constants across both filters. With UVs spanning the floor, closest filtering matches the spliced CPU images and differs in only 7, 11 or 10 CUDA channels at the seam. A linear interpolation of two values need not match that splice. The constant UV probes isolate the reversal independently of seam position.

## Mapped CUDA diagnostic only

A separate diagnostic on pc4 interpolated signed margins 10r − 1 at the four texels via explicit rounded arithmetic. For MR linear filtering only, it constrained the rounded roughness to the indicated side of .1 using the adjacent binary32 limits. Source under ~/.cache/br-sharp-9ff/margin on pc4, generator quality/margin.py. This change is absent from 049ba3f. It changes the represented roughness on disagreement and has no established worst-case error bound. It is not recommended for integration.

With U=.25+j/32, j=0 through 16, 64 spp seed 19970, both CUDA modes gave 13 sharp then four ordinary frames matching their constant images exactly. Reversing the texture gave four ordinary then 13 sharp. This agrees with the exact crossing at interpolation fraction .8, U=.65 in the forward case. Two additional trials at 256 spp with the original five coordinates followed the CPU choices. The .20/.21 and .05/.06 varying maps matched the preceding CUDA candidate exactly at 256 spp seed 19970, and the seven ordinary images matched main at 16 spp seed 7. No Metal validation of this diagnostic. The large change in noise across .1 remains even with ideal classification. No current evidence justifies shipping this cutoff as a general sampling rule.
