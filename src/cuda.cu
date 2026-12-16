#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#include "cuda_linear.cuh"

template<bool ClampHits>
__global__ void sample(Job job, const V* data, float* acc, int s, unsigned mask) {
  shade<Linear, false, ClampHits>(Linear{data + 6, job.ntri}, job, data, acc, s, mask);
}

// Shared by both entry points; grouped picks the visibility estimator (cuda_trace.cuh shade),
// whose kernels live in their own modules so br_render never loads or JITs them.
static int render(Job job, Buffers buffers, bool grouped) {
  auto [data, nd, pixels, hostNodes, nodeCount, hostTris] = buffers;
  size_t np = (size_t)job.width * job.height;
  V* dd; float* da;
  ck(cudaMalloc(&dd, nd * sizeof(V)), "malloc data");
  ck(cudaMalloc(&da, np * 3 * sizeof(float)), "malloc acc");
  ck(cudaMemcpy(dd, data, nd * sizeof(V), cudaMemcpyHostToDevice), "copy data");
  ck(cudaMemset(da, 0, np * 3 * sizeof(float)), "memset");
  unsigned mask = 1;  // CPU V3: smallest 2^k - 1 >= total spp - 1, at least 1
  while (mask < (unsigned)job.sample_total - 1) mask = mask << 1 | 1;
  // Compile out hit clamping on unconfigured paths. Read the packed
  // offset as bits, since small offsets are subnormal floats.
  unsigned hitOffset;
  std::memcpy(&hitOffset, &data[5].w, sizeof hitOffset);
  bool clampHits = hitOffset != 0;
  bool dense = nodeCount != 0;
  if (dense) {
    static_assert(sizeof(V) == sizeof(float4));
    float4 *nodes, *tris;
    size_t nb = nodeCount * sizeof(V), tb = (3 * size_t(job.ntri)) * sizeof(V);
    ck(cudaMalloc(&nodes, nb), "malloc bvh");
    ck(cudaMalloc(&tris, tb), "malloc bvh triangles");
    ck(cudaMemcpy(nodes, hostNodes, nb, cudaMemcpyHostToDevice), "copy bvh");
    ck(cudaMemcpy(tris, hostTris, tb, cudaMemcpyHostToDevice), "copy bvh triangles");
    TreeView tree = {nodes, tris};
    if (grouped) launch_bvh_grouped(job, dd, tree, da, mask, clampHits);
    else launch_bvh(job, dd, tree, da, mask, clampHits);
    ck(cudaFree(nodes), "free bvh");
    ck(cudaFree(tris), "free bvh triangles");
  } else if (grouped) {
    launch_grouped(job, dd, da, mask, clampHits);
  } else {
    launchSamples(job, mask, "launch", clampHits ? sample<true> : sample<false>, dd, da);
  }
  if (getenv("BR_CUDA_STATS")) fprintf(stderr, "accel=%s\n", dense ? "bvh" : "linear");
  float* h = (float*)malloc(np * 3 * sizeof(float));
  if (!h) { fprintf(stderr, "cuda: out of host memory\n"); exit(1); }
  ck(cudaMemcpy(h, da, np * 3 * sizeof(float), cudaMemcpyDeviceToHost), "copy pixels");
  float k = job.spp > 0 ? 1.0f / job.spp : 0.0f;
  for (size_t i = 0; i < np; ++i) { V v = {h[3 * i] * k, h[3 * i + 1] * k, h[3 * i + 2] * k, 1.0f}; pixels[i] = v; }
  free(h); cudaFree(dd); cudaFree(da);
  return 0;
}

// Exhaustive direct light: one shadow ray per light that passes its masks.
extern "C" int br_render(Job job, Buffers buffers) noexcept { return render(job, buffers, false); }

// Explicit opt-in: one shadow ray per group of four analytic lights, chosen by unoccluded
// contribution (cuda_trace.cuh shade). Same ABI, inputs and output layout as br_render.
extern "C" int br_render_grouped(Job job, Buffers buffers) noexcept { return render(job, buffers, true); }
