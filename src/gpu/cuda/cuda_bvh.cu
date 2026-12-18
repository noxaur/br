// Separate module so lazy CUDA loading skips BVH JIT for small scenes.
#include <cstdio>
#include <cstdlib>
#include "cuda_bvh.cuh"

template<bool ClampHits>
__global__ void sample_bvh(Job job, const V* data, TreeView tree, float* acc, int s, unsigned mask) {
  shade<TreeView, false, ClampHits>(tree, job, data, acc, s, mask);
}

void launch_bvh(Job job, const V* data, TreeView tree, float* acc, unsigned mask, bool clampHits) {
  launchSamples<true>(job, mask, "launch bvh", clampHits ? sample_bvh<true> : sample_bvh<false>, data, tree, acc);
}
