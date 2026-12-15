// CUDA device path tracer backend. Host parser/PFM writer live elsewhere (device.h).
#include "device.h"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

struct P3 { float x, y, z; };
__device__ __forceinline__ P3 mk(float x, float y, float z) { P3 r = {x, y, z}; return r; }
__device__ __forceinline__ P3 mk(V v) { return mk(v.x, v.y, v.z); }
__device__ __forceinline__ P3 operator+(P3 a, P3 b) { return mk(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ P3 operator-(P3 a, P3 b) { return mk(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ P3 operator*(P3 a, P3 b) { return mk(a.x * b.x, a.y * b.y, a.z * b.z); }
__device__ __forceinline__ P3 operator*(P3 a, float s) { return mk(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float dot(P3 a, P3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ P3 cross(P3 a, P3 b) {
  return mk(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ P3 norm(P3 a) { return a * rsqrtf(fmaxf(dot(a, a), 1e-30f)); }

__device__ __forceinline__ unsigned hash(unsigned x) {  // lowbias32
  x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x;
}

// Scrambled Sobol sampler (CPU V3 port, 32-bit hashes for CUDA/Metal parity).
// Dimension pair d (0: pixel jitter, 1 + b: bounce b) of sample i is a point of
// the 2D Sobol (0,2)-sequence. Per pixel and pair, five hashes q0..q4: q2
// shuffles the sample index with a nested (Owen) permutation of its low bits,
// q3/q4 Owen-scramble the coordinates and q0/q1 apply a digital shift. Masking
// the shuffled index keeps the first 2^k samples on an aligned Sobol block, so
// each pair stays stratified across a pixel's samples.
__device__ __forceinline__ unsigned sobol1(unsigned i) {
  unsigned r = 0;
  for (unsigned v = 1u << 31; i; i >>= 1, v ^= v >> 1)
    if (i & 1) r ^= v;
  return r;
}
// Laine-Karras hash: each output bit depends only on that bit and lower bits.
__device__ __forceinline__ unsigned lk(unsigned x, unsigned seed) {
  x += seed;
  x ^= x * 0x6c50b47cu;
  x ^= x * 0xb82f1e52u;
  x ^= x * 0xc7afe638u;
  x ^= x * 0x8d22f6e6u;
  return x;
}
__device__ __forceinline__ unsigned owen(unsigned x, unsigned seed) { return __brev(lk(__brev(x), seed)); }
__device__ __forceinline__ unsigned sobolKey(unsigned seed, unsigned pix) { return hash(seed ^ hash(pix)); }
// Two coordinates in [0,1) (top 24 bits) for dimension pair d of sample i.
__device__ __forceinline__ void sobol2(unsigned key, unsigned mask, unsigned i, unsigned d, float& u, float& v) {
  unsigned q0 = hash(key ^ hash(5u * d + 1u)), q1 = hash(key ^ hash(5u * d + 2u));
  unsigned q2 = hash(key ^ hash(5u * d + 3u)), q3 = hash(key ^ hash(5u * d + 4u));
  unsigned q4 = hash(key ^ hash(5u * d + 5u));
  unsigned j = owen(i, q2) & mask;
  unsigned a = owen(__brev(j), q3) ^ q0, b = owen(sobol1(j), q4) ^ q1;
  u = (a >> 8) * (1.0f / 16777216.0f);
  v = (b >> 8) * (1.0f / 16777216.0f);
}

// Nearest hit (any=false) or any hit before tmax (any=true). Returns triangle index or -1.
__device__ int trace(const V* tri, int ntri, P3 o, P3 d, float tmax, bool any, float& tout, float2& uv) {
  int best = -1;
  for (int i = 0; i < ntri; ++i) {
    P3 a = mk(tri[4 * i]), e1 = mk(tri[4 * i + 1]), e2 = mk(tri[4 * i + 2]);
    P3 p = cross(d, e2);
    float det = dot(e1, p);
    if (fabsf(det) < 1e-12f) continue;
    float inv = 1.0f / det;
    P3 s = o - a;
    float u = dot(s, p) * inv;
    if (u < -1e-6f || u > 1.0f + 1e-6f) continue;  // tiny slack closes shared-edge cracks
    P3 q = cross(s, e1);
    float v = dot(d, q) * inv;
    if (v < -1e-6f || u + v > 1.0f + 1e-6f) continue;
    float t = dot(e2, q) * inv;
    if (t > 1e-4f && t < tmax) { tmax = t; best = i; if (any) break; uv = make_float2(u, v); }
  }
  tout = tmax;
  return best;
}

__global__ void sample(Job job, const V* data, float* acc, int s, unsigned mask) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= job.width || y >= job.height) return;
  int pix = y * job.width + x;
  unsigned key = sobolKey((unsigned)job.seed, (unsigned)pix);
  float jx, jy;
  sobol2(key, mask, (unsigned)s, 0u, jx, jy);
  const V* tri = data + 5;
  const V* lit = data + 5 + 4 * job.ntri;
  P3 eye = mk(data[0]), fw = mk(data[1]), rt = mk(data[2]), up = mk(data[3]), world = mk(data[4]);
  float sx = 2.0f * (x + jx) / job.width - 1.0f, sy = 2.0f * (y + jy) / job.height - 1.0f;
  P3 o = eye, d = norm(fw + rt * sx + up * sy), T = mk(1, 1, 1), L = mk(0, 0, 0);
  const float invPi = 0.31830988618f;
  for (int b = 0;; ++b) {
    float t;
    float2 uv;
    int h = trace(tri, job.ntri, o, d, 3.0e38f, false, t, uv);
    if (h < 0) { L = L + T * world; break; }  // escape, incl. the ray after the last bounce
    if (b >= job.depth) break;
    P3 n = norm(cross(mk(tri[4 * h + 1]), mk(tri[4 * h + 2])));
    if (dot(n, d) > 0.0f) n = n * -1.0f;  // two-sided: face the incoming ray
    P3 alb = mk(tri[4 * h + 3]);
    P3 p = o + d * t + n * 1e-4f;
    P3 ng = n;
    int index = __float_as_int(tri[4 * h + 3].w);
    if (index) {
      const V* ns = lit + 2 * job.nlight + 3 * (index - 1);
      P3 q = mk(ns[0]) * (1 - uv.x - uv.y) + mk(ns[1]) * uv.x + mk(ns[2]) * uv.y;
      if (dot(q, q) > 1e-12f) n = norm(dot(q, ng) < 0 ? q * -1.0f : q);
    }
    for (int l = 0; l < job.nlight; ++l) {
      P3 tl = mk(lit[2 * l]) - p;
      float d2 = dot(tl, tl), dist = sqrtf(d2);
      P3 wl = tl * (1.0f / dist);
      float c = dot(n, wl), ts;
      if (c <= 0.0f || d2 <= 0.0f || (index && dot(ng, wl) <= 0)) continue;
      if (trace(tri, job.ntri, p, wl, dist * (1.0f - 1e-4f), true, ts, uv) >= 0) continue;
      L = L + T * alb * mk(lit[2 * l + 1]) * (c * invPi / d2);
    }
    T = T * alb;  // cosine-weighted sampling: (albedo/pi)*cos/pdf == albedo
    if (fmaxf(T.x, fmaxf(T.y, T.z)) <= 0.0f) break;
    float r1, r2;  // r1: azimuth, r2: radius squared
    sobol2(key, mask, (unsigned)s, 1u + (unsigned)b, r1, r2);
    float r = sqrtf(r2), ph = 6.28318530718f * r1;
    P3 aux = fabsf(n.x) > 0.5f ? mk(0, 1, 0) : mk(1, 0, 0);
    P3 tu = norm(cross(aux, n)), tv = cross(n, tu);
    d = norm(tu * (r * __cosf(ph)) + tv * (r * __sinf(ph)) + n * sqrtf(fmaxf(0.0f, 1.0f - r2)));
    if (index && dot(ng, d) <= 0) break;
    o = p;
  }
  acc[3 * pix] += L.x; acc[3 * pix + 1] += L.y; acc[3 * pix + 2] += L.z;
}

static void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) { fprintf(stderr, "cuda: %s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}

void render(Job job, const V* data, size_t nd, V* pixels) {
  size_t np = (size_t)job.width * job.height;
  V* dd; float* da;
  ck(cudaMalloc(&dd, nd * sizeof(V)), "malloc data");
  ck(cudaMalloc(&da, np * 3 * sizeof(float)), "malloc acc");
  ck(cudaMemcpy(dd, data, nd * sizeof(V), cudaMemcpyHostToDevice), "copy data");
  ck(cudaMemset(da, 0, np * 3 * sizeof(float)), "memset");
  unsigned mask = 1;  // CPU V3: smallest 2^k - 1 >= spp - 1, at least 1
  while (mask < (unsigned)job.spp - 1) mask = mask << 1 | 1;
  dim3 bs(16, 16), gs((job.width + 15) / 16, (job.height + 15) / 16);
  for (int s = 0; s < job.spp; ++s) {  // one launch per sample keeps kernels short
    sample<<<gs, bs>>>(job, dd, da, s, mask);
    ck(cudaGetLastError(), "launch");
  }
  float* h = (float*)malloc(np * 3 * sizeof(float));
  if (!h) { fprintf(stderr, "cuda: out of host memory\n"); exit(1); }
  ck(cudaMemcpy(h, da, np * 3 * sizeof(float), cudaMemcpyDeviceToHost), "copy pixels");
  float k = job.spp > 0 ? 1.0f / job.spp : 0.0f;
  for (size_t i = 0; i < np; ++i) { V v = {h[3 * i] * k, h[3 * i + 1] * k, h[3 * i + 2] * k, 1.0f}; pixels[i] = v; }
  free(h); cudaFree(dd); cudaFree(da);
}
