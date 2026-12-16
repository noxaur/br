// Separate module so lazy CUDA loading skips BVH JIT for small scenes.
#include <cstdio>
#include <cstdlib>
#include "cuda_bvh.cuh"

template<bool ClampHits, class Acc>
__global__ void sample_bvh(Job job, const V* data, TreeView tree, Acc* acc, int s, unsigned mask) {
  shade<TreeView, false, ClampHits>(tree, job, data, acc, s, mask);
}

void launch_bvh(Job job, const V* data, TreeView tree, void* acc, unsigned mask, bool clampHits) {
  if (job.fp64_accum)
    launchSamples<true>(job, mask, "launch bvh", clampHits ? sample_bvh<true, double> : sample_bvh<false, double>,
                        data, tree, (double*)acc);
  else
    launchSamples<true>(job, mask, "launch bvh", clampHits ? sample_bvh<true, float> : sample_bvh<false, float>,
                        data, tree, (float*)acc);
}
