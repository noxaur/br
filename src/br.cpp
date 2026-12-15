// br: compact portable C++17 CPU path tracer.
// Usage: br scene.br output.pfm width height spp depth seed [threads]
#include "textures.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <cstddef>
#ifdef __APPLE__
#include <cerrno>
#include <sstream>
#endif
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <utility>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/stat.h>
#endif
#include <vector>
using namespace std;

struct V { double x = 0, y = 0, z = 0; };
V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V operator*(V a, double s) { return {a.x * s, a.y * s, a.z * s}; }
V operator*(V a, V b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
double dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
V norm(V a) { double l = sqrt(dot(a, a)); return l > 0 ? a * (1 / l) : a; }
double at(V a, int i) { return i == 0 ? a.x : i == 1 ? a.y : a.z; }
V vmin(V a, V b) { return {min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)}; }
V vmax(V a, V b) { return {max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)}; }

// bump is a 1-based index into Scene::bumps, 0 when the triangle has no Bump.
// object is the scene object for local rays (-1: none), screen an index into Scene::screens.
struct Tri { V a, e1, e2, n; int m, normals = -1, mapping = -1, normalMap = -1, bump = 0, object = -1, screen = -1; };
struct Corners { V a, b, c; };
struct Light {
  V p, I, u{}, v{}, back{};
  enum { Point, Rectangle, Ellipse } shape = Point;
};
struct Node { V lo, hi; int l, r, s, c; };  // c>0: leaf with tris [s,s+c); else children l,r
struct Hit { double t; int i; double u = 0, v = 0; };

// Allocator that leaves trivially constructible elements uninitialised, so a
// reserved node array only costs memory where nodes are written.
template <class T> struct NoInit : allocator<T> {
  template <class U> struct rebind { using other = NoInit<U>; };
  NoInit() = default;
  template <class U> NoInit(const NoInit<U>&) {}
  template <class U, class... A> void construct(U* p, A&&... a) {
    if constexpr (sizeof...(A) == 0) ::new ((void*)p) U;
    else ::new ((void*)p) U(std::forward<A>(a)...);
  }
};

struct Scene {
  V eye, tgt, up{0, 1, 0}, world;
  double fov = 45;
  vector<V> mats;
  vector<Tri> tris;
  vector<Corners> normals;
  struct RGB { float x,y,z; };
  Textures<RGB> textures;
  vector<Mapping> mappings;
  vector<NormalMap> normalMaps;
  // Cycles Bump over a 3D fBM Noise Fac on Object coordinates; bump.inc
  // documents the layout. Same frame type as NormalMap::frame.
  using Bump = array<FrameVector, 6>;
  vector<Bump> bumps;
  vector<Screen> screens;
  vector<Light> lights;
  vector<Node, NoInit<Node>> nodes;
};

static const double PI = 3.14159265358979323846, EPS = 1e-9;

// Field scanner with the extraction rules of std::istringstream in the C locale:
// once a read fails every later read fails, a failed number reads as 0 and an
// overflowing one as +-DBL_MAX. Numbers take the longest prefix matching
// [+-]digits[.digits][(e|E)[+-]digits], as libstdc++ num_get does, and convert
// with correct rounding.
struct Fields {
  const char *p, *e;
  bool bad = false;
  static bool ws(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
  bool skip() { while (p < e && ws(*p)) ++p; return p < e; }
  explicit operator bool() const { return !bad; }
  bool fail() const { return bad; }
  Fields& operator>>(string& w) {
    if (bad || !skip()) { bad = true; return *this; }
    const char* b = p;
    while (p < e && !ws(*p)) ++p;
    w.assign(b, p);
    return *this;
  }
  Fields& operator>>(double& v) {
    if (bad) return *this;
    if (!skip()) { bad = true; v = 0; return *this; }
    const char* b = p;
    [[maybe_unused]] bool neg = *p == '-', mant = false;
    if (*p == '+' || *p == '-') ++p;
    [[maybe_unused]] const char* digits = p;
    // For a short plain decimal, both the integer significand and its
    // power-of-ten divisor are exact doubles. One division rounds once.
    // Longer tokens (including unsigned accumulator wrap) use the original
    // conversion below, as do exponents, malformed and glued tokens.
    uint64_t m = 0;
    while (p < e && *p >= '0' && *p <= '9') m = m * 10 + (*p++ - '0');
    const char* whole = p;
    ptrdiff_t places = 0;
    if (p < e && *p == '.') {
      const char* frac = ++p;
      while (p < e && *p >= '0' && *p <= '9') m = m * 10 + (*p++ - '0');
      places = p - frac;
    }
    mant = whole != digits || places > 0;
    if (mant && p - digits <= 15 && (p == e || ws(*p))) {
      static constexpr double scale[] = {1, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7,
                                         1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14};
      v = (neg ? -double(m) : double(m)) / scale[places];
      return *this;
    }
    if (mant && p < e && (*p == 'e' || *p == 'E')) {
      ++p;
      if (p < e && (*p == '+' || *p == '-')) ++p;
      while (p < e && *p >= '0' && *p <= '9') ++p;
    }
    // Some Apple libc++ versions lack floating-point from_chars.
#ifdef __APPLE__
    // Each field ends at whitespace, '#', or the string terminator. Defer
    // unusual tokens and range errors to libc++ for its exact extraction rules.
    errno = 0;
    char* end;
    double value = strtod(b, &end);
    if (mant && end == p && !errno && (p == e || ws(*p))) {
      v = value;
    } else {
      istringstream in(string(b, e));
      in >> v;
      bad = in.fail();
      if (!bad) p = in.eof() ? e : b + static_cast<streamoff>(in.tellg());
    }
#else
    auto r = from_chars(digits, p, v);
    if (!mant || r.ptr != p) { bad = true; v = 0; return *this; }
    if (r.ec == errc::result_out_of_range) {  // strtod decides between underflow and overflow
      string t(b, p);
      v = strtod(t.c_str(), nullptr);
      if (isinf(v)) { bad = true; v = v > 0 ? DBL_MAX : -DBL_MAX; }
    } else if (neg) v = -v;
#endif
    return *this;
  }
};

Scene parse(const string& path, int nt) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) throw runtime_error("cannot open scene " + path);
  unique_ptr<FILE, int (*)(FILE*)> guard(f, fclose);
  Scene s;
  map<string, int> ids;
  pair<string, int> last{"", -1};
  int ln = 0;
  bool cam = false;
  int object = -1;  // set by object records, applies to the triangles that follow
  auto rv = [](Fields& is) { V v; is >> v.x >> v.y >> v.z; return v; };
  string k, name, text;
  // Estimate capacity from the first block of a regular file. Never seek
  // on an input stream, and cap speculation for sparse or irregular files.
  size_t bytes = 0;
#if defined(__unix__) || defined(__APPLE__)
  struct stat info{};
  if (fstat(fileno(f), &info) == 0 && S_ISREG(info.st_mode) && info.st_size > 0)
    bytes = size_t(info.st_size);
#endif
  constexpr size_t smallBlock = 1 << 16, largeBlock = 2 << 20;
  size_t block = smallBlock;
  bool estimated = false;
  vector<size_t> ends;
  // Fast path for complete blocks of triangle records. Workers write to
  // disjoint, ordered slots. Any exceptional record rolls the block back to
  // the original serial parser for exact diagnostics and state changes.
  auto triangles = [&](size_t limit) {
    ends.clear();
    size_t start = 0;
    while (start < limit && ends.size() < 65536) {
      start = text.find('\n', start) + 1;
      ends.push_back(start);
    }
    if (start != limit || ends.size() < 4096) return false;
    size_t count = ends.size(), orig = s.tris.size();
    try { s.tris.resize(orig + count); }
    catch (const bad_alloc&) { return false; }
    const auto& materials = ids;
    atomic<bool> failed{false};
    auto part = [&](size_t lo, size_t hi) {
      try {
        string material;
        int id = -1;
        for (size_t i = lo; i < hi; ++i) {
          const char *b = text.data() + (i ? ends[i - 1] : 0), *e = text.data() + ends[i] - 1;
          if (e - b < 5 || memcmp(b, "tri ", 4)) { failed = true; return; }
          Fields is{b + 4, e};
          if (!is.skip()) { failed = true; return; }
          const char* nameStart = is.p;
          while (is.p < e && !Fields::ws(*is.p)) ++is.p;
          size_t len = is.p - nameStart;
          if (material.size() != len || memcmp(material.data(), nameStart, len)) {
            material.assign(nameStart, len);
            auto it = materials.find(material);
            if (it == materials.end()) { failed = true; return; }
            id = it->second;
          }
          V a = rv(is), v = rv(is), w = rv(is);
          V n = cross(v - a, w - a);
          if (!is || is.skip() || !(dot(n, n) > 0)) { failed = true; return; }
          s.tris[orig + i] = {a, v - a, w - a, norm(n), id};
          s.tris[orig + i].object = object;
        }
      } catch (...) { failed = true; }
    };
    int workers = min(nt, 8);
    vector<thread> pool;
    try {
      for (int i = 1; i < workers; ++i)
        pool.emplace_back(part, count * i / workers, count * (i + 1) / workers);
      part(0, count / workers);
    } catch (...) { failed = true; }
    for (auto& t : pool) t.join();
    if (failed) { s.tris.resize(orig); return false; }
    ln += int(count);
    return true;
  };
  // A line split across blocks is carried into the next one.
  size_t pos = 0;
  for (bool eof = false; !eof;) {
    if (!estimated && bytes >= (1 << 20) && pos && s.tris.size() >= 128) {
      double estimate = double(bytes) / pos * s.tris.size() * 1.15;
      try { s.tris.reserve(size_t(min(estimate, double(1 << 21)))); }
      catch (const bad_alloc&) { /* Fall back to normal vector growth. */ }
      estimated = true;
      if (nt > 1) block = largeBlock;
    }
    text.erase(0, pos);
    pos = 0;
    size_t old = text.size();
    text.resize(old + block);
    size_t got = fread(&text[old], 1, block, f);
    text.resize(old + got);
    if (ferror(f)) throw runtime_error("cannot read scene " + path);
    eof = got == 0;
    if (!eof && block == largeBlock) {
      size_t lastNL = text.rfind('\n');
      if (lastNL != string::npos && triangles(lastNL + 1)) {
        pos = lastNL + 1;
        continue;
      }
    }
    for (;;) {
      size_t nl = text.find('\n', pos);
      if (nl == string::npos) {
        if (!eof || pos >= text.size()) break;
        nl = text.size();
      }
      ++ln;
      const char *b = text.data() + pos, *e = text.data() + nl;
      pos = nl + 1;
      if (const char* h = (const char*)memchr(b, '#', e - b)) e = h;
      Fields is{b, e};
      name.clear();  // a failed read leaves the string unchanged, as with a fresh istringstream
      if (!(is >> k)) continue;
      if (k == "camera" && !cam) { s.eye = rv(is); s.tgt = rv(is); s.up = rv(is); is >> s.fov; cam = true; }
      else if (k == "world") s.world = rv(is);
      else if (k == "object") {
        double id;
        is >> id;
        if (!is || !(id >= -1 && id <= INT32_MAX && id == int(id))) throw runtime_error("line " + to_string(ln) + ": invalid object");
        object = int(id);
      }
      else if (k == "tex") s.textures.header(is);
      else if (k == "row") s.textures.scanline(is);
      else if (k == "mat") {
        is >> name;
        V color = rv(is);
        if (ids.count(name) || min({color.x,color.y,color.z}) < 0 || max({color.x,color.y,color.z}) > 1)
          throw runtime_error("invalid material " + name);
        ids[name] = (int)s.mats.size();
        s.mats.push_back(color);
      }
      else if (k == "tri") {
        is >> name;
        if (name != last.first || last.second < 0) {  // exporters write runs of one material
          auto it = ids.find(name);
          if (it == ids.end()) throw runtime_error("line " + to_string(ln) + ": unknown material " + name);
          last = *it;
        }
        V a = rv(is), b = rv(is), c = rv(is);
        Tri t{a, b - a, c - a, norm(cross(b - a, c - a)), last.second};
        t.object = object;
        // Optional bump record. Like the normal map it ends the triangle.
        auto bump = [&]() {
          double x[23];
          for (double& v : x) is >> v;
          bool ok = !!is && x[0] > 0 && x[0] <= 1e12 && fabs(x[1]) <= 1e12 && x[2] > 0 && isfinite(x[2]) &&
                    x[2] <= 1e30 && x[3] >= 0 && x[3] <= 8 && x[3] == int(x[3]) && x[4] >= 0 && x[4] <= 1;
          for (int i = 5; i < 23; ++i) ok = ok && fabs(x[i]) <= 1e30;
          if (!ok) throw runtime_error("line " + to_string(ln) + ": invalid bump");
          Scene::Bump f;
          for (int i = 0; i < 6; ++i) {
            const double* c = x + 5 + 3 * i;
            f[i] = {float(c[0]), float(c[1]), float(c[2]), float(i < 5 ? x[i] : 0)};
          }
          s.bumps.push_back(f);
          t.bump = (int)s.bumps.size();
        };
        while (is && is.skip()) {
          is >> name;
          if (t.normalMap >= 0 && name != "bump") throw runtime_error("line " + to_string(ln) + ": trailing data");
          if (name == "bump") { bump(); break; }
          if (name == "screen" && t.mapping >= 0 && t.screen < 0 && t.normalMap < 0) {
            t.screen = (int)s.screens.size();
            s.screens.emplace_back(is);
            continue;
          }
          if (name == "uv" && t.mapping < 0) {
            t.mapping = (int)s.mappings.size();
            s.mappings.push_back(s.textures.mapping(is));
            continue;
          }
          if (name == "normal" || name == "object_normal") {
            t.normalMap = (int)s.normalMaps.size();
            Mapping m = s.textures.mapping(is);
            s.normalMaps.emplace_back(m, is, name == "object_normal");
            continue;
          }
          if (name != "n" || t.normals >= 0 || t.mapping >= 0) throw runtime_error("line " + to_string(ln) + ": trailing data");
          auto normal = [&]() {
            V v = rv(is);
            double l2 = dot(v, v);
            if (!is || !(l2 > 0 && isfinite(l2)))
              throw runtime_error("line " + to_string(ln) + ": invalid normal");
            return norm(v);
          };
          t.normals = (int)s.normals.size();
          s.normals.push_back({normal(), normal(), normal()});
        }
        if (is && dot(cross(t.e1, t.e2), cross(t.e1, t.e2)) > 0) s.tris.push_back(t);
      } else if (k == "point") { V p = rv(is); s.lights.push_back({p, rv(is)}); }
      else if (k == "area" || k == "ellipse") {
        V p = rv(is), u = rv(is), v = rv(is), power = rv(is);
        V back = cross(u, v);
        double len2 = dot(back, back);
        if (!(len2 > 0 && isfinite(len2))) throw runtime_error("invalid area light");
        s.lights.push_back({p, power * (1 / PI), u, v, norm(back), k == "ellipse" ? Light::Ellipse : Light::Rectangle});
      }
      else throw runtime_error("line " + to_string(ln) + ": unknown record " + k);
      if (is.fail()) throw runtime_error("line " + to_string(ln) + ": malformed " + k);
      if (is >> name) throw runtime_error("line " + to_string(ln) + ": trailing data");
    }
  }
  if (s.textures.remaining) throw runtime_error("incomplete texture");
  if (!cam || !(s.fov > 0 && s.fov < 180)) throw runtime_error("missing or invalid camera");
  if (min({s.world.x,s.world.y,s.world.z}) < 0) throw runtime_error("negative background");
  for (auto l : s.lights)
    if (min({l.I.x,l.I.y,l.I.z}) < 0) throw runtime_error("negative intensity");
  return s;
}

// BVH: binned surface-area heuristic over triangle centroids, target leaves of up to 8 triangles.
// Falls back to a median split when every centroid lands in one bin.
double area(V lo, V hi) { V d = hi - lo; return d.x * d.y + d.y * d.z + d.z * d.x; }

struct Builder {
  vector<Tri>& t;
  int threads;
  static V lo(const Tri& x) { return vmin(x.a, vmin(x.a + x.e1, x.a + x.e2)); }
  static V hi(const Tri& x) { return vmax(x.a, vmax(x.a + x.e1, x.a + x.e2)); }
  static V cen(const Tri& x) { return x.a + (x.e1 + x.e2) * (1.0 / 3); }
  int split(int b, int e, int depth, Node& n);
  int build(int b, int e, int depth, Node* out, int base, int& used);
};

// Fills n's bounds and returns the split position in (b, e), or -1 for a leaf.
int Builder::split(int b, int e, int depth, Node& n) {
  int cnt = e - b;
  // Large ranges are reduced in parallel chunks. Min, max and counts are exact,
  // so the result does not depend on the chunking.
  int T = cnt >= 65536 ? min(threads, 64) : 1;
  auto chunks = [&](auto f) {
    vector<thread> pool;
    for (int c = 1; c < T; ++c) pool.emplace_back(f, c, b + (int)((long long)cnt * c / T), b + (int)((long long)cnt * (c + 1) / T));
    f(0, b, b + (int)((long long)cnt / T));
    for (auto& th : pool) th.join();
  };
  struct Box { V lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300}, clo{1e300, 1e300, 1e300}, chi{-1e300, -1e300, -1e300}; };
  vector<Box> part(T);
  chunks([&](int c, int cb, int ce) {
    Box& x = part[c];
    for (int i = cb; i < ce; ++i) {
      const Tri& q = t[i];
      V qc = cen(q);
      x.lo = vmin(x.lo, lo(q)); x.hi = vmax(x.hi, hi(q));
      x.clo = vmin(x.clo, qc); x.chi = vmax(x.chi, qc);
    }
  });
  n.lo = part[0].lo; n.hi = part[0].hi;
  V clo = part[0].clo, chi = part[0].chi;
  for (int c = 1; c < T; ++c) {
    n.lo = vmin(n.lo, part[c].lo); n.hi = vmax(n.hi, part[c].hi);
    clo = vmin(clo, part[c].clo); chi = vmax(chi, part[c].chi);
  }
  if (cnt <= 2) return -1;
  const int B = 32;
  struct Bin { V lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300}; int c = 0; };
  // Reuse storage for the serial splits in each subtree. A split finishes
  // before either child starts, and only occupied bins need to be cleared.
  using Bins = array<array<Bin, B>, 3>;
  static thread_local Bins local;
  vector<Bins> others(T - 1);
  auto& bins = local;
  uint32_t used[3]{};
  double lo0[3], k1[3];
  bool ok[3];
  for (int ax = 0; ax < 3; ++ax) {
    lo0[ax] = at(clo, ax);
    double ext = at(chi, ax) - lo0[ax];
    // Past depth 40 use median splits so the tree stays within the traversal stack.
    ok[ax] = ext > 0 && depth < 40;
    k1[ax] = ok[ax] ? B / ext : 0;
  }
  // Tiny extents can overflow the scale. Clamp before converting to int.
  auto bin = [&](V c, int ax) {
    double v = (at(c, ax) - lo0[ax]) * k1[ax];
    return (int)min(double(B - 1), max(0.0, v));
  };
  if (ok[0] || ok[1] || ok[2]) {
    chunks([&](int c, int cb, int ce) {
      Bins& dst = c == 0 ? bins : others[c - 1];
      uint32_t mask[3]{};
      for (int i = cb; i < ce; ++i) {
        const Tri& q = t[i];
        V qc = cen(q), ql = lo(q), qh = hi(q);
        for (int ax = 0; ax < 3; ++ax) {
          int ix = bin(qc, ax);
          mask[ax] |= uint32_t(1) << ix;
          Bin& bn = dst[ax][ix];
          bn.lo = vmin(bn.lo, ql); bn.hi = vmax(bn.hi, qh); bn.c++;
        }
      }
      if (c == 0) copy(mask, mask + 3, used);
    });
    for (int c = 1; c < T; ++c)
      for (int ax = 0; ax < 3; ++ax)
        for (int k = 0; k < B; ++k) {
          Bin &x = bins[ax][k], &y = others[c - 1][ax][k];
          if (!y.c) continue;
          used[ax] |= uint32_t(1) << k;
          x.lo = vmin(x.lo, y.lo); x.hi = vmax(x.hi, y.hi); x.c += y.c;
        }
  }
  int bestAx = -1, bestBin = 0;
  double best = 1e300;
  for (int ax = 0; ax < 3; ++ax) {
    // Empty bins never change a bound or a count. Enumerate the occupied
    // bins in index order and test the first boundary after each. This keeps
    // the original strict cost ordering and tie break even across long gaps.
    int ids[B], count = 0;
#if defined(__GNUC__) || defined(__clang__)
    for (uint32_t m = used[ax]; m; m &= m - 1)
      ids[count++] = __builtin_ctz(m);
#else
    for (int k = 0; k < B; ++k)
      if (used[ax] & (uint32_t(1) << k)) ids[count++] = k;
#endif
    V llo{1e300, 1e300, 1e300}, lhi{-1e300, -1e300, -1e300};
    V rlo = llo, rhi = lhi;
    double right[B];
    int c = 0;
    for (int i = count - 1; i > 0; --i) {
      const Bin& x = bins[ax][ids[i]];
      rlo = vmin(rlo, x.lo); rhi = vmax(rhi, x.hi); c += x.c;
      right[i] = area(rlo, rhi) * c;
    }
    c = 0;
    for (int i = 0; i < count; ++i) {
      Bin& x = bins[ax][ids[i]];
      llo = vmin(llo, x.lo); lhi = vmax(lhi, x.hi); c += x.c;
      x = Bin{};
      if (!ok[ax] || i + 1 == count) continue;
      double cost = area(llo, lhi) * c + right[i + 1];
      if (cost < best) { best = cost; bestAx = ax; bestBin = ids[i] + 1; }
    }
  }
  // Relative costs: traversal step ~ one triangle test.
  if (bestAx >= 0 && cnt <= 8 && 1 + best / area(n.lo, n.hi) >= cnt) return -1;
  if (bestAx >= 0)
    return (int)(partition(t.begin() + b, t.begin() + e,
                           [&](const Tri& q) { return bin(cen(q), bestAx) < bestBin; }) - t.begin());
  V d = chi - clo;
  int ax = d.x > d.y && d.x > d.z ? 0 : d.y > d.z ? 1 : 2;
  if (cnt <= 4 || at(d, ax) <= 0) return -1;
  int m = b + (e - b) / 2;
  nth_element(t.begin() + b, t.begin() + m, t.begin() + e,
              [&](const Tri& x, const Tri& y) { return at(cen(x), ax) < at(cen(y), ax); });
  return m;
}

// Writes the subtree to out[used...]; node indices are offset by base.
int Builder::build(int b, int e, int depth, Node* out, int base, int& used) {
  Node n{};
  int m = split(b, e, depth, n), id = used++;
  out[id] = n;
  if (m < 0) { out[id].s = b; out[id].c = e - b; return base + id; }
  int l = build(b, m, depth + 1, out, base, used), r = build(m, e, depth + 1, out, base, used);
  out[id].l = l; out[id].r = r;
  return base + id;
}

// Nodes above 16384 triangles are split first, using parallel reductions. The
// subtrees below are built in parallel, each into its own slice of the node
// array sized for the worst case, then packed in a fixed order, so the result
// does not depend on the thread count.
void build(Scene& s, int threads) {
  int N = (int)s.tris.size();
  Builder bl{s.tris, threads};
  struct Job { int b, e, depth, parent, side, off, used; };
  vector<Job> jobs;
  auto top = [&](auto& self, int b, int e, int depth, int parent, int side) -> void {
    if (e - b <= 16384) { jobs.push_back({b, e, depth, parent, side, 0, 0}); return; }
    Node n{};
    int m = bl.split(b, e, depth, n), id = (int)s.nodes.size();
    s.nodes.push_back(n);
    if (parent >= 0) (side ? s.nodes[parent].r : s.nodes[parent].l) = id;
    if (m < 0) { s.nodes[id].s = b; s.nodes[id].c = e - b; return; }
    self(self, b, m, depth + 1, id, 0);
    self(self, m, e, depth + 1, id, 1);
  };
  top(top, 0, N, 0, -1, 0);
  size_t total = s.nodes.size();
  for (Job& j : jobs) { j.off = (int)total; total += 2 * (size_t)(j.e - j.b) - 1; }
  if (total > (size_t)INT32_MAX) throw runtime_error("too many triangles");
  s.nodes.resize(total);  // uninitialised: pages are touched only where nodes are written
  atomic<int> next{0};
  auto work = [&] {
    for (int k; (k = next++) < (int)jobs.size();) {
      Job& j = jobs[k];
      bl.build(j.b, j.e, j.depth, &s.nodes[j.off], j.off, j.used);
    }
  };
  vector<thread> pool;
  for (int i = 1; i < min(threads, (int)jobs.size()); ++i) pool.emplace_back(work);
  work();
  for (auto& th : pool) th.join();
  size_t cur = jobs.empty() ? total : (size_t)jobs[0].off;
  for (Job& j : jobs) {
    int delta = j.off - (int)cur;
    for (int k = 0; k < j.used; ++k) {
      Node n = s.nodes[j.off + k];
      if (!n.c) { n.l -= delta; n.r -= delta; }
      s.nodes[cur + k] = n;
    }
    if (j.parent >= 0) (j.side ? s.nodes[j.parent].r : s.nodes[j.parent].l) = (int)cur;
    cur += j.used;
  }
  s.nodes.resize(cur);
}

// Slab test; on a hit, t0 receives the entry distance (clamped to 0).
bool box(const Node& n, V o, V inv, double tmax, double& t0) {
  t0 = 0;
  double t1 = tmax;
  for (int a = 0; a < 3; ++a) {
    double ta = (at(n.lo, a) - at(o, a)) * at(inv, a), tb = (at(n.hi, a) - at(o, a)) * at(inv, a);
    if (ta > tb) swap(ta, tb);
    t0 = max(t0, ta); t1 = min(t1, tb);
    if (t0 > t1) return false;
  }
  return true;
}

// Returns closest hit with t in (EPS, tmax) among triangles keep(i) accepts; i = -1 on miss.
// any=true stops at the first hit.
template <class Keep> Hit trace(const Scene& s, V o, V d, double tmax, bool any, Keep keep) {
  Hit h{tmax, -1};
  if (s.nodes.empty()) return h;
  V inv{1 / d.x, 1 / d.y, 1 / d.z};
  // Front-to-back traversal: visit the nearer child first and skip nodes whose
  // entry distance is beyond the closest hit found so far.
  struct E { int i; double t; } st[128];
  int sp = 0;
  double t0;
  if (box(s.nodes[0], o, inv, h.t, t0)) st[sp++] = {0, t0};
  while (sp) {
    E e = st[--sp];
    if (e.t > h.t) continue;
    const Node& n = s.nodes[e.i];
    if (!n.c) {
      double ta, tb;
      bool ha = box(s.nodes[n.l], o, inv, h.t, ta), hb = box(s.nodes[n.r], o, inv, h.t, tb);
      if (ha && hb) {
        if (ta <= tb) { st[sp++] = {n.r, tb}; st[sp++] = {n.l, ta}; }
        else { st[sp++] = {n.l, ta}; st[sp++] = {n.r, tb}; }
      } else if (ha) st[sp++] = {n.l, ta};
      else if (hb) st[sp++] = {n.r, tb};
      continue;
    }
    for (int i = n.s; i < n.s + n.c; ++i) {  // Moller-Trumbore
      if (!keep(i)) continue;
      const Tri& t = s.tris[i];
      V p = cross(d, t.e2);
      double det = dot(t.e1, p);
      if (fabs(det) < 1e-14) continue;
      double id = 1 / det;
      V q = o - t.a;
      double u = dot(q, p) * id;
      if (u < 0 || u > 1) continue;
      V r = cross(q, t.e1);
      double v = dot(d, r) * id;
      if (v < 0 || u + v > 1) continue;
      double tt = dot(t.e2, r) * id;
      if (tt > EPS && tt < h.t) { h = {tt, i, u, v}; if (any) return h; }
    }
  }
  return h;
}

Hit trace(const Scene& s, V o, V d, double tmax, bool any) {
  return trace(s, o, d, tmax, any, [](int) { return true; });
}

struct Rng {
  uint64_t s;
  static uint64_t mix(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double operator()() { s += 0x9E3779B97F4A7C15ull; return (mix(s) >> 11) * (1.0 / 9007199254740992.0); }
};

// Per-pixel stratified sampler. Dimension pair d (0: pixel jitter, 1 + b:
// bounce b) of sample i is a point of the 2D Sobol (0,2)-sequence. Each pair
// draws its own hash seeds once per pixel and uses them to (a) shuffle the
// sample index with a nested (Owen-style) permutation of its low bits, so
// different pairs visit the net in independent orders instead of XOR-translated
// copies of one order, (b) scramble both coordinates, then (c) apply a
// random digital shift and fill below bit 32 with random bits. The shift makes
// each sample uniform on the unit square, so estimates stay unbiased; the index
// permutation keeps the first 2^k samples on an aligned block, so each pair
// stays stratified across a pixel's samples.
struct Strata {
  uint64_t key;
  uint32_t mask;
  array<uint64_t, 4 * 129> h;  // four hashes per dimension pair, drawn once per pixel
  Strata(uint64_t key, uint32_t mask, int pairs) : key(key), mask(mask) {
    for (int k = 0; k < 4 * pairs; ++k) h[k] = Rng::mix(key ^ Rng::mix((uint64_t)k));
  }
  static uint32_t rev(uint32_t x) {
    x = (x << 16) | (x >> 16);
    x = ((x & 0x00ff00ffu) << 8) | ((x & 0xff00ff00u) >> 8);
    x = ((x & 0x0f0f0f0fu) << 4) | ((x & 0xf0f0f0f0u) >> 4);
    x = ((x & 0x33333333u) << 2) | ((x & 0xccccccccu) >> 2);
    return ((x & 0x55555555u) << 1) | ((x & 0xaaaaaaaau) >> 1);
  }
  static uint32_t sobol1(uint32_t i) {
    uint32_t r = 0;
    for (uint32_t v = 1u << 31; i; i >>= 1, v ^= v >> 1)
      if (i & 1) r ^= v;
    return r;
  }
  // Laine-Karras hash: each output bit depends only on that bit and lower bits.
  static uint32_t lk(uint32_t x, uint32_t seed) {
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
  }
  // Nested scramble of a binary fraction: each bit, counted from the
  // top, flips according to the bits above it. Applied to an index, bit m flips
  // according to index bits above m, so for i < 2^K the bits from K up are
  // constant: masking leaves a permutation of [0, 2^K), and every prefix
  // i < 2^m lands in one aligned block of 2^m Sobol indices.
  static uint32_t owen(uint32_t x, uint32_t seed) { return rev(lk(rev(x), seed)); }
  // Two coordinates in [0,1) for dimension pair d of sample i.
  void get(uint32_t i, int d, double& u, double& v) const {
    sample(i, &h[4 * d], u, v);
  }
  // Light count is unbounded. Generate extra dimension pairs on demand.
  void light(uint32_t i, uint64_t d, double& u, double& v) const {
    uint64_t q[4];
    for (int k = 0; k < 4; ++k) q[k] = Rng::mix(key ^ Rng::mix(4 * d + k));
    sample(i, q, u, v);
  }
  void sample(uint32_t i, const uint64_t* q, double& u, double& v) const {
    uint32_t j = owen(i, (uint32_t)q[2]) & mask;
    uint32_t a = owen(rev(j), (uint32_t)(q[2] >> 32)), b = owen(sobol1(j), (uint32_t)q[3]);
    u = ((uint64_t)(a ^ (uint32_t)q[0]) << 21 | (q[1] & 0x1fffff)) * (1.0 / 9007199254740992.0);
    v = ((uint64_t)(b ^ (uint32_t)(q[1] >> 32)) << 21 | ((q[0] >> 32) & 0x1fffff)) * (1.0 / 9007199254740992.0);
  }
};

#define BR_SHADER(...) __VA_ARGS__
#define BR_FN inline
#include "overlay.inc"
#define BR_VEC V
#define BR_FRAME const FrameVector*
#define BR_GET(v) V{(v).x,(v).y,(v).z}
#define BR_NORM norm
#include "normal.inc"
#include "bump.inc"
#include "screen.inc"
#undef BR_NORM
#undef BR_GET
#undef BR_FRAME
#undef BR_VEC
#undef BR_FN
#undef BR_SHADER
V sampleTexture(const Scene& s, const Mapping& m, Hit h) {
  const auto& im = m.image;
  auto coord = [&](int k, int size) {
    double x = m.uv[k] + (m.uv[k+2]-m.uv[k])*h.u + (m.uv[k+4]-m.uv[k])*h.v;
    double p = (m.extend ? clamp(x,0.,1.) : x-floor(x))*size - (m.closest ? 0 : .5);
    return m.extend ? clamp(p,0.,double(size-1)) : p;
  };
  double x = coord(0, im.width), y = coord(1, im.height);
  int i = int(floor(x)), j = int(floor(y));
  auto pixel = [&](int a, int b) {
    a = a < 0 ? im.width-1 : a == im.width ? 0 : a;
    b = b < 0 ? im.height-1 : b == im.height ? 0 : b;
    const auto& p = s.textures.pixels[im.offset + b*im.width + a];
    return V{p.x,p.y,p.z};
  };
  V rgb = pixel(i,j);
  x -= i;
  y -= j;
  if (!m.closest) rgb = (rgb*(1-x) + pixel(i+1,j)*x)*(1-y) +
         (pixel(i,j+1)*(1-x) + pixel(i+1,j+1)*x)*y;
  auto decode = [](double c) { return c <= .04045 ? c/12.92 : pow((c+.055)/1.055, 2.4); };
  if (im.srgb) rgb = V{decode(rgb.x),decode(rgb.y),decode(rgb.z)};
  if (m.overlay) {
    auto pos = [&](int k) {
      const float* p = m.position+k;
      return p[0] + (p[3]-p[0])*h.u + (p[6]-p[0])*h.v;
    };
    float amount = overlayAmount(pos(0),pos(1),pos(2),m.factor,int(m.detail),m.rough);
    rgb = V{overlayChannel(rgb.x,amount),overlayChannel(rgb.y,amount),overlayChannel(rgb.z,amount)};
  }
  return rgb;
}

// Screen of base over the ColorRamp of the authored local Raycast and AO terms
// (textures.h Screen). p is the surface point, ng the geometric normal facing the
// incoming ray, n the smooth shading normal before normal maps and Bump, self the
// shaded triangle. Hit normals are smooth where the hit triangle has corner normals.
V screenColor(const Scene& s, const Screen& c, V base, V p, V ng, V n, int self, const Strata& st, uint32_t si, int b) {
  int obj = s.tris[self].object;
  auto local = [&](int i) { return s.tris[i].object == obj; };
  double v = 0;
  Hit h{0, -1};
  if (obj >= 0) h = trace(s, p + ng * c.offset, ng * c.sign, c.length, false, local);
  if (h.i >= 0) {
    const Tri& t = s.tris[h.i];
    V hn = t.n;
    if (t.normals >= 0) {
      const auto& ns = s.normals[t.normals];
      V q = ns.a * (1 - h.u - h.v) + ns.b * h.u + ns.c * h.v;
      if (dot(q, q) > 1e-12) hn = norm(q);
    }
    v = screenMapRange(float(h.t), c.fromMin, c.fromMax, c.toMin, c.toMax, c.clamp) * fabs(dot(hn, ng));
    int k = int(c.aoSamples);
    if (v != 0 && k > 0 && c.aoDistance > 0) {
      V a = fabs(n.x) > 0.5 ? V{0, 1, 0} : V{1, 0, 0}, u = norm(cross(a, n)), w = cross(n, u);
      int open = 0;
      for (int j = 0; j < k; ++j) {
        double r2, phi;
        st.light(si, (uint64_t(1) << 32) + 64 * (uint64_t)b + j, r2, phi);
        double r = sqrt(r2);
        phi *= 2 * PI;
        V d = norm(u * (r * cos(phi)) + w * (r * sin(phi)) + n * sqrt(max(0.0, 1 - r2)));
        if (trace(s, p, d, c.aoDistance, true, [&](int i) { return i != self && local(i); }).i < 0) ++open;
      }
      v *= double(open) / k;
    }
  }
  float x = float(v);
  auto mix = [&](double a, int ch) {
    return screenChannel(float(a), screenRamp(x, c.stops[0], c.stops[1 + ch], c.stops[4], c.stops[5 + ch]), c.factor);
  };
  return V{mix(base.x, 0), mix(base.y, 1), mix(base.z, 2)};
}

// dD is the compact camera ray direction differential (Cycles' cone width);
// dP accumulates t * dD along the path and is only read by Bump.
V radiance(const Scene& s, V o, V d, int depth, const Strata& st, uint32_t si, double dD) {
  V L, T{1, 1, 1};
  double dP = 0;
  for (int b = 0;; ++b) {
    Hit h = trace(s, o, d, 1e300, false);
    if (h.i < 0) return L + T * s.world;
    if (b >= depth) return L;
    dP += h.t * dD;
    const Tri& t = s.tris[h.i];
    V p = o + d * h.t, n = dot(t.n, d) < 0 ? t.n : t.n * -1, alb = s.mats[t.m];
    if (t.mapping >= 0) alb = sampleTexture(s, s.mappings[t.mapping], h);
    V ng = n;
    if (t.normals >= 0) {
      const auto& ns = s.normals[t.normals];
      V q = ns.a * (1 - h.u - h.v) + ns.b * h.u + ns.c * h.v;
      if (dot(q, q) > 1e-12) n = norm(dot(q, ng) < 0 ? q * -1 : q);
    }
    V ns = n;
    if (t.screen >= 0) alb = screenColor(s, s.screens[t.screen], alb, p, ng, ns, h.i, st, si, b);
    if (t.normalMap >= 0) {
      const auto& map = s.normalMaps[t.normalMap];
      V rgb = sampleTexture(s, map.mapping, h);
      n = map.object ? objectNormal(map.frame, rgb, h.u, h.v, n, ng) : tangentNormal(map.frame, rgb, h.u, h.v, n, ng);
    }
    if (t.bump) n = bumpNormal(s.bumps[t.bump - 1].data(), h.u, h.v, n, ng, dP);
    // Smooth, mapped or bumped normals can face away from ng.
    bool smooth = t.normals >= 0 || t.normalMap >= 0 || t.bump, mapped = t.normalMap >= 0 || t.bump;
    double sc = max({fabs(p.x), fabs(p.y), fabs(p.z), 1.0});
    V po = p + ng * (1e-7 * sc);
    uint64_t dim = 129 + b;
    for (const Light& l : s.lights) {
      V w = l.p - po;
      if (l.shape != Light::Point) {
        double u, v;
        st.light(si, dim, u, v);
        dim += 128;
        if (l.shape == Light::Ellipse) {
          // Uniform disk area requires a uniform squared radius. U and V are diameters.
          double radius = .5 * sqrt(u), angle = 2 * PI * v;
          w = w + l.u * (radius * cos(angle)) + l.v * (radius * sin(angle));
        } else {
          w = w + l.u * (u - .5) + l.v * (v - .5);
        }
      }
      double r2 = dot(w, w), r = sqrt(r2), c = dot(n, w) / r;
      // Uniform area sampling cancels the inverse area in power / (pi * area).
      if (l.shape != Light::Point) c *= max(0.0, dot(l.back, w) / r);
      if (r2 <= 0 || c <= 0 || (smooth && dot(ng, w) <= 0) || trace(s, po, w * (1 / r), r * (1 - 1e-7), true).i >= 0) continue;
      // Unmapped triangles have n == ns, where the term is exactly 1.
      if (mapped) c *= bumpShadowing(ns, n, w * (1 / r));
      L = L + T * alb * l.I * (c / (r2 * PI));
    }
    T = T * alb;
    if (T.x <= 0 && T.y <= 0 && T.z <= 0) return L;
    // cosine-weighted hemisphere sample; pdf cancels cos/pi, leaving throughput *= albedo
#ifndef BR_TRACE_BLACK
    // With a black world the last escape ray cannot add light.
    if (b + 1 == depth && s.world.x == 0 && s.world.y == 0 && s.world.z == 0) return L;
#endif
    double r1, r2;
    st.get(si, 1 + b, r1, r2);
    r1 *= 2 * PI;
    double sr = sqrt(r2);
    V a = fabs(n.x) > 0.5 ? V{0, 1, 0} : V{1, 0, 0}, u = norm(cross(a, n)), v = cross(n, u);
    d = norm(u * (cos(r1) * sr) + v * (sin(r1) * sr) + n * sqrt(max(0.0, 1 - r2)));
    if (smooth && dot(ng, d) <= 0) return L;
    if (mapped) {
      T = T * bumpShadowing(ns, n, d);
      if (T.x <= 0 && T.y <= 0 && T.z <= 0) return L;
    }
    dD = max(dD, double(bumpWiden()));
    o = po;
  }
}

void put(FILE* f, float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  unsigned char b[4] = {(unsigned char)u, (unsigned char)(u >> 8), (unsigned char)(u >> 16), (unsigned char)(u >> 24)};
  fwrite(b, 1, 4, f);
}

int main(int argc, char** argv) {
  using clk = chrono::steady_clock;
  auto ms = [](clk::time_point a, clk::time_point b) { return chrono::duration<double, milli>(b - a).count(); };
  if (argc < 8 || argc > 9) {
    fprintf(stderr, "usage: %s scene.br output.pfm width height spp depth seed [threads]\n", argv[0]);
    return 2;
  }
  try {
    auto num = [&](int i, long long lo, long long hi) {
      size_t k; long long v = stoll(argv[i], &k);
      if (argv[i][k] || v < lo || v > hi) throw runtime_error(string("bad argument: ") + argv[i]);
      return v;
    };
    int W = (int)num(3, 1, 16384), H = (int)num(4, 1, 16384), spp = (int)num(5, 1, 1000000), depth = (int)num(6, 1, 128);
    uint64_t seed = (uint64_t)num(7, 0, 2147483647);
    unsigned hc = thread::hardware_concurrency();
    int nt = argc > 8 ? (int)num(8, 1, 256) : (int)(hc ? hc : 1);
    auto t0 = clk::now();
    Scene s = parse(argv[1], nt);
    auto t1 = clk::now();
    if (!s.tris.empty()) build(s, nt);
    auto t2 = clk::now();
    V fw = norm(s.tgt - s.eye), rt = norm(cross(fw, s.up)), up = cross(rt, fw);
    if (dot(rt, rt) == 0) throw runtime_error("camera up is parallel to view direction");
    double th = tan(s.fov * PI / 360), tw = th * W / H;
    vector<float> img((size_t)W * H * 3);
    uint32_t mask = 1;
    while (mask < (uint32_t)spp - 1) mask = mask << 1 | 1;
    atomic<int> next{0};
    auto work = [&] {
      for (int y; (y = next++) < H;)
        for (int x = 0; x < W; ++x) {
          Strata st(Rng::mix(seed ^ Rng::mix(((uint64_t)y << 32) | (uint32_t)x)), mask, depth + 1);
          V c;
          for (int i = 0; i < spp; ++i) {
            double jx, jy;
            st.get((uint32_t)i, 0, jx, jy);
            double px = (2 * (x + jx) / W - 1) * tw, py = (1 - 2 * (y + jy) / H) * th;
            V dir = fw + rt * px + up * py, n = norm(dir);
            // Cycles camera dD: mean length of the normalized direction changes
            // for one pixel step in x and y. Without Bump it is never read.
            auto step = [&](V e) { V q = norm(dir + e) - n; return sqrt(dot(q, q)); };
            double dD = s.bumps.empty() ? 0 : .5 * (step(rt * (2 * tw / W)) + step(up * (2 * th / H)));
            c = c + radiance(s, s.eye, n, depth, st, (uint32_t)i, dD);
          }
          float* o = &img[((size_t)y * W + x) * 3];
          o[0] = (float)(c.x / spp); o[1] = (float)(c.y / spp); o[2] = (float)(c.z / spp);
        }
    };
    vector<thread> pool;
    for (int i = 1; i < nt; ++i) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
    auto t3 = clk::now();
    FILE* f = fopen(argv[2], "wb");
    if (!f) throw runtime_error(string("cannot open output ") + argv[2]);
    fprintf(f, "PF\n%d %d\n-1.0\n", W, H);
    for (int y = H - 1; y >= 0; --y)
      for (int i = 0; i < W * 3; ++i) put(f, img[(size_t)y * W * 3 + i]);
    bool failed = ferror(f);
    if (fclose(f) || failed) throw runtime_error("write failed");
    auto t4 = clk::now();
    fprintf(stderr, "tris %zu lights %zu nodes %zu threads %d\n", s.tris.size(), s.lights.size(), s.nodes.size(), nt);
    fprintf(stderr, "parse %.2f ms, bvh %.2f ms, render %.2f ms, write %.2f ms, total %.2f ms\n",
            ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4), ms(t0, t4));
  } catch (exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
