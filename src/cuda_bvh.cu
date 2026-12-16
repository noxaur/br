// Separate module so lazy CUDA loading skips BVH JIT for small scenes.
#include <cstdio>
#include <cstdlib>
#include "cuda_bvh.cuh"

__global__ void sample_bvh(Job job, const V* data, TreeView tree, float* acc, int s, unsigned mask) {
  shade(tree, job, data, acc, s, mask);
}

void launch_bvh(Job job, const V* data, TreeView tree, float* acc, unsigned mask) {
  launchSamples<true>(job, mask, "launch bvh", sample_bvh, data, tree, acc);
}
