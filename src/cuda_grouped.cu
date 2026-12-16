// Grouped visibility (br_render_grouped) on the linear scan. A module of its own, so lazy
// CUDA loading never JITs these kernels for br_render.
#include <cstdio>
#include <cstdlib>
#include "cuda_linear.cuh"

// The media callee (cuda_trace.cuh inScatter) would otherwise lift the whole kernel to ~200
// registers, slowing scenes without media by ~2%. 168 covers the 162-164 it used before media.
template<bool ClampHits, class Acc>
__global__ void __maxnreg__(168) sample_grouped(Job job, const V* data, Acc* acc, int s, unsigned mask) {
  shade<Linear, true, ClampHits>(Linear{data + 6, job.ntri}, job, data, acc, s, mask);
}

void launch_grouped(Job job, const V* data, void* acc, unsigned mask, bool clampHits) {
  if (job.fp64_accum)
    launchSamples(job, mask, "launch grouped", clampHits ? sample_grouped<true, double> : sample_grouped<false, double>,
                  data, (double*)acc);
  else
    launchSamples(job, mask, "launch grouped", clampHits ? sample_grouped<true, float> : sample_grouped<false, float>,
                  data, (float*)acc);
}
