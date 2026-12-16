// Grouped visibility (br_render_grouped) on the BVH. A module of its own, so lazy CUDA
// loading never JITs these kernels for br_render.
#include <cstdio>
#include <cstdlib>
#include "cuda_bvh.cuh"

// The media callee (cuda_trace.cuh inScatter) would otherwise lift the whole kernel to ~200
// registers, slowing scenes without media by ~2%. 168 covers the 162-164 it used before media.
template<bool ClampHits, class Acc>
__global__ void __maxnreg__(168) sample_bvh_grouped(Job job, const V* data, TreeView tree, Acc* acc, int s, unsigned mask) {
  shade<TreeView, true, ClampHits>(tree, job, data, acc, s, mask);
}

void launch_bvh_grouped(Job job, const V* data, TreeView tree, void* acc, unsigned mask, bool clampHits) {
  if (job.fp64_accum)
    launchSamples<true>(job, mask, "launch bvh grouped",
                        clampHits ? sample_bvh_grouped<true, double> : sample_bvh_grouped<false, double>, data, tree,
                        (double*)acc);
  else
    launchSamples<true>(job, mask, "launch bvh grouped",
                        clampHits ? sample_bvh_grouped<true, float> : sample_bvh_grouped<false, float>, data, tree,
                        (float*)acc);
}
