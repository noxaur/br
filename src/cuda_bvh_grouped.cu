// Grouped visibility (br_render_grouped) on the BVH. A module of its own, so lazy CUDA
// loading never JITs these kernels for br_render.
#include <cstdio>
#include <cstdlib>
#include "cuda_bvh.cuh"

// The media callee (cuda_trace.cuh inScatter) would otherwise lift the whole kernel to ~200
// registers, slowing scenes without media by ~2%. 168 covers the 162-164 it used before media.
__global__ void __maxnreg__(168) sample_bvh_grouped(Job job, const V* data, TreeView tree, float* acc, int s, unsigned mask) {
  shade<TreeView, true>(tree, job, data, acc, s, mask);
}

void launch_bvh_grouped(Job job, const V* data, TreeView tree, float* acc, unsigned mask) {
  launchSamples<true>(job, mask, "launch bvh grouped", sample_bvh_grouped, data, tree, acc);
}
