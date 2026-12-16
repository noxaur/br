#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#include "cuda_trace.cuh"

struct Linear { const V* tri; int ntri; };

// Nearest hit (any=false) or any hit before tmax (any=true). Returns triangle index or -1.
__device__ int trace(Linear scene, P3 o, P3 d, float tmax, bool any, float& tout, float2& uv) {
  const V* tri = scene.tri;
  int best = -1;
  for (int i = 0; i < scene.ntri; ++i) {
    P3 a = mk(tri[4 * i]), e1 = mk(tri[4 * i + 1]), e2 = mk(tri[4 * i + 2]);
    float2 hit;
    float t = isect(a, e1, e2, o, d, hit);
    if (t > 1e-4f && t < tmax) { tmax = t; best = i; if (any) break; uv = hit; }
  }
  tout = tmax;
  return best;
}

// Local rays (Screen): nearest or any same-object hit before tmax, skipping one triangle.
__device__ int traceLocal(Linear scene, const int* objects, int object, int skip, P3 o, P3 d, bool any,
                          float& tmax, float2& uv) {
  const V* tri = scene.tri;
  int best = -1;
  for (int i = 0; i < scene.ntri; ++i)
    if (localTest(objects, object, skip, i, mk(tri[4 * i]), mk(tri[4 * i + 1]), mk(tri[4 * i + 2]), o, d, any, tmax, best, uv))
      break;
  return best;
}

template<bool Grouped>
__global__ void sample(Job job, const V* data, float* acc, int s, unsigned mask) {
  shade<Linear, Grouped>(Linear{data + 5, job.ntri}, job, data, acc, s, mask);
}

template<bool Grouped>
static void launch_linear(Job job, const V* data, float* acc, unsigned mask) {
  dim3 bs(16, 16), gs((job.width + 15) / 16, (job.height + 15) / 16);
  for (int s = 0; s < job.spp; ++s) {  // one launch per sample keeps kernels short
    sample<Grouped><<<gs, bs>>>(job, data, acc, s, mask);
    ck(cudaGetLastError(), "launch");
  }
}

// Shared by both entry points; grouped picks the visibility estimator (cuda_trace.cuh shade).
static int render(Job job, Buffers buffers, bool grouped) {
  auto [data, nd, pixels, hostNodes, nodeCount, hostTris] = buffers;
  size_t np = (size_t)job.width * job.height;
  V* dd; float* da;
  ck(cudaMalloc(&dd, nd * sizeof(V)), "malloc data");
  ck(cudaMalloc(&da, np * 3 * sizeof(float)), "malloc acc");
  ck(cudaMemcpy(dd, data, nd * sizeof(V), cudaMemcpyHostToDevice), "copy data");
  ck(cudaMemset(da, 0, np * 3 * sizeof(float)), "memset");
  unsigned mask = 1;  // CPU V3: smallest 2^k - 1 >= spp - 1, at least 1
  while (mask < (unsigned)job.spp - 1) mask = mask << 1 | 1;
  bool dense = nodeCount != 0;
  if (dense) {
    static_assert(sizeof(V) == sizeof(float4));
    float4 *nodes, *tris;
    size_t nb = nodeCount * sizeof(V), tb = (3 * size_t(job.ntri)) * sizeof(V);
    ck(cudaMalloc(&nodes, nb), "malloc bvh");
    ck(cudaMalloc(&tris, tb), "malloc bvh triangles");
    ck(cudaMemcpy(nodes, hostNodes, nb, cudaMemcpyHostToDevice), "copy bvh");
    ck(cudaMemcpy(tris, hostTris, tb, cudaMemcpyHostToDevice), "copy bvh triangles");
    launch_bvh(job, dd, {nodes, tris}, da, mask, grouped);
    ck(cudaFree(nodes), "free bvh");
    ck(cudaFree(tris), "free bvh triangles");
  } else if (grouped) {
    launch_linear<true>(job, dd, da, mask);
  } else {
    launch_linear<false>(job, dd, da, mask);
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
