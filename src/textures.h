#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

struct Texture { int offset, width, height; bool srgb; };
struct Mapping {
    Texture image;
    bool closest, extend, overlay;
    float factor, detail, rough, position[9];
    float uv[6];
};

// Both loaders consume the same bottom-up, RGB32F rows. Grow only
// as rows arrive, so a bogus dimension cannot trigger a huge allocation.
template<class Pixel> struct Textures {
    std::vector<Pixel> pixels;
    std::unordered_map<std::string,Texture> images;
    int width = 0, remaining = 0;

    template<class Row> void header(Row& row) {
        std::string name, encoding;
        double w, h;
        if (remaining || !(row >> name >> w >> h >> encoding) ||
            (encoding != "linear" && encoding != "srgb") || !(w >= 1 && w <= 16777216 &&
            h >= 1 && h <= 16777216 && w == int(w) && h == int(h)) ||
            pixels.size() + w*h > INT32_MAX ||
            !images.emplace(name,Texture{int(pixels.size()),int(w),int(h),encoding == "srgb"}).second)
            throw std::runtime_error("invalid texture "+name);
        width = int(w);
        remaining = int(h);
    }
    static int digit(char c) {
        if (c >= '0' && c <= '9') return c-'0';
        if (c >= 'a' && c <= 'f') return c-'a'+10;
        if (c >= 'A' && c <= 'F') return c-'A'+10;
        throw std::runtime_error("invalid texture hex");
    }
    template<class Row> void scanline(Row& row) {
        std::string hex;
        if (!remaining || !(row >> hex) || hex.size() != size_t(width)*24)
            throw std::runtime_error("invalid texture row");
        const char* p = hex.data();
        auto channel = [&]() {
            uint32_t bits = 0;
            for (int i = 0; i < 8; ++i) bits = bits*16 + digit(*p++);
            float v;
            std::memcpy(&v,&bits,sizeof(v));
            if (!(v >= 0 && v <= 1)) throw std::runtime_error("invalid texture color");
            return v;
        };
        for (int i = 0; i < width; ++i) {
            Pixel rgb{};
            rgb.x = channel();
            rgb.y = channel();
            rgb.z = channel();
            pixels.push_back(rgb);
        }
        --remaining;
    }
    template<class Row> Mapping mapping(Row& row) const {
        std::string name, filter;
        if (remaining || !(row >> name >> filter) || !images.count(name))
            throw std::runtime_error("invalid texture mapping");
        Mapping m{};
        m.image = images.at(name);
        m.overlay = filter.find("overlay_") == 0;
        if (m.overlay) filter.erase(0,8);
        m.extend = filter == "closest_extend" || filter == "linear_extend";
        if (!m.extend && filter != "closest" && filter != "linear")
            throw std::runtime_error("invalid texture filter");
        m.closest = filter.find("closest") == 0;
        for (float& coord : m.uv) {
            double x;
            if (!(row >> x) || !(std::abs(x) <= 1e30)) throw std::runtime_error("invalid UV");
            coord = float(x);
        }
        if (m.overlay) {
            double factor, detail, rough;
            if (!(row >> factor >> detail >> rough) || !(factor >= 0 && factor <= 1 &&
                detail >= 0 && detail <= 8 && detail == int(detail) && rough >= 0 && rough <= 1))
                throw std::runtime_error("invalid overlay parameters");
            m.factor = float(factor);
            m.detail = float(detail);
            m.rough = float(rough);
            for (float& coord : m.position) {
                double x;
                if (!(row >> x) || !(std::abs(x) <= 1e30)) throw std::runtime_error("invalid noise position");
                coord = float(x);
            }
        }
        return m;
    }
};

// Legacy MixRGB Screen of the base color over a two-stop linear ColorRamp of
// IsHit * MapRange(hit distance) * |dot(hit normal, Ng)| * AO, where the hit comes
// from a Raycast restricted to the shading object (Cycles only_local) and AO
// counts unoccluded same-object rays. Both loaders read the record through here.
struct Screen {
    float factor, offset, sign, length;     // origin P + Ng*offset, direction sign*Ng
    float fromMin, fromMax, toMin, toMax;   // Map Range of the hit distance
    float stops[8];                         // ColorRamp: position, r, g, b per stop
    float aoDistance, aoSamples, clamp;

    template<class Row> explicit Screen(Row& row) {
        double x[19];
        for (double& v : x) row >> v;
        bool ok = !!row;
        for (double v : x) ok = ok && std::abs(v) <= 1e12;
        ok = ok && x[0] >= 0 && x[0] <= 1 && (x[2] == 1 || x[2] == -1) && x[3] > 0 && x[4] != x[5] &&
             (x[8] == 0 || x[8] == 1) && x[9] >= 0 && x[10] >= 0 && x[10] <= 64 && x[10] == int(x[10]) &&
             x[11] >= 0 && x[11] < x[15] && x[15] <= 1;
        if (!ok) throw std::runtime_error("invalid screen parameters");
        factor = float(x[0]); offset = float(x[1]); sign = float(x[2]); length = float(x[3]);
        fromMin = float(x[4]); fromMax = float(x[5]); toMin = float(x[6]); toMax = float(x[7]);
        clamp = float(x[8]); aoDistance = float(x[9]); aoSamples = float(x[10]);
        for (int i = 0; i < 8; ++i) stops[i] = float(x[11 + i]);
        if (fromMin == fromMax || !(stops[0] < stops[4])) throw std::runtime_error("invalid screen parameters");
    }
};

struct FrameVector { float x,y,z,w; };
// Tangent maps store signed tangents, then normals (strength in w), then inverse
// transpose columns. Object maps store normals (corner strengths in w), then columns.
// Kernels address both through the same normal and column offsets.
struct NormalMap {
    Mapping mapping;
    bool object;
    FrameVector frame[9]{};

    template<class Row> NormalMap(Mapping m, Row& row, bool objectSpace) : mapping(m), object(objectSpace) {
        auto value = [&]() {
            double x;
            if (!(row >> x) || !(std::abs(x) <= 1e12)) throw std::runtime_error("invalid normal map");
            return float(x);
        };
        auto vector = [&](FrameVector& v, bool unit) {
            v.x = value();
            v.y = value();
            v.z = value();
            double length2 = double(v.x)*v.x + double(v.y)*v.y + double(v.z)*v.z;
            if (!(length2 > 0) || (unit && std::abs(length2-1) > 1e-3))
                throw std::runtime_error("invalid normal frame");
        };
        if (m.overlay) throw std::runtime_error("invalid normal mapping");
        FrameVector* normals = frame + (object ? 0 : 3);
        float strengths[3];
        for (int i = 0; i < (object ? 3 : 1); ++i) strengths[i] = value();
        if (!object) {
            strengths[1] = strengths[2] = strengths[0];
            for (int i = 0; i < 3; ++i) {
                vector(frame[i],true);
                if (std::abs(frame[i].w = value()) != 1) throw std::runtime_error("invalid tangent sign");
            }
        }
        for (int i = 0; i < 3; ++i) {
            vector(normals[i],true);
            normals[i].w = strengths[i];
        }
        // A positive scale leaves normalized results and facing unchanged and keeps
        // kernels far from float overflow whatever the object scale.
        FrameVector* columns = normals + 3;
        double largest = 0;
        for (int i = 0; i < 3; ++i) {
            vector(columns[i],false);
            largest = std::max({largest,double(std::abs(columns[i].x)),
                                double(std::abs(columns[i].y)),double(std::abs(columns[i].z))});
        }
        for (int i = 0; i < 3; ++i) {
            columns[i].x = float(columns[i].x/largest);
            columns[i].y = float(columns[i].y/largest);
            columns[i].z = float(columns[i].z/largest);
        }
        const FrameVector &a = columns[0], &b = columns[1], &c = columns[2];
        double det = a.x*(double(b.y)*c.z-double(b.z)*c.y) + a.y*(double(b.z)*c.x-double(b.x)*c.z) +
                     a.z*(double(b.x)*c.y-double(b.y)*c.x);
        if (!(std::abs(det) > 0)) throw std::runtime_error("singular normal transform");
    }
};
