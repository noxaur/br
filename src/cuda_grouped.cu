// Grouped visibility (br_render_grouped) on the linear scan. A module of its own, so lazy
// CUDA loading never JITs these kernels for br_render.
#include <cstdio>
#include <cstdlib>
#include "cuda_linear.cuh"

__global__ void sample_grouped(Job job, const V* data, float* acc, int s, unsigned mask) {
  shade<Linear, true>(Linear{data + 5, job.ntri}, job, data, acc, s, mask);
}

void launch_grouped(Job job, const V* data, float* acc, unsigned mask) {
  launchSamples(job, mask, "launch grouped", sample_grouped, data, acc);
}
