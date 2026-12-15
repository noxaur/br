#pragma once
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
