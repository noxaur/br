// Grouped visibility (br_render_grouped) on the linear scan. A module of its own, so lazy
// CUDA loading never JITs these kernels for br_render.
#include <cstdio>
#include <cstdlib>
#include "cuda_linear.cuh"

// The media callee (cuda_trace.cuh inScatter) would otherwise lift the whole kernel to ~200
// registers, slowing scenes without media by ~2%. 168 covers the 162-164 it used before media.
__global__ void __maxnreg__(168) sample_grouped(Job job, const V* data, float* acc, int s, unsigned mask) {
  shade<Linear, true>(Linear{data + 6, job.ntri}, job, data, acc, s, mask);
}

void launch_grouped(Job job, const V* data, float* acc, unsigned mask) {
  launchSamples(job, mask, "launch grouped", sample_grouped, data, acc);
}
