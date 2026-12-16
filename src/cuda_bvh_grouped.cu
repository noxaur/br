// Grouped visibility (br_render_grouped) on the BVH. A module of its own, so lazy CUDA
// loading never JITs these kernels for br_render.
#include <cstdio>
#include <cstdlib>
#include "cuda_bvh.cuh"

__global__ void sample_bvh_grouped(Job job, const V* data, TreeView tree, float* acc, int s, unsigned mask) {
  shade<TreeView, true>(tree, job, data, acc, s, mask);
}

void launch_bvh_grouped(Job job, const V* data, TreeView tree, float* acc, unsigned mask) {
  launchSamples(job, mask, "launch bvh grouped", sample_bvh_grouped, data, tree, acc);
}
