#pragma once
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "device_types.h"
#include "textures.h"
void render(Job job, const V *data, size_t count, V *pixels);

namespace host {
V sub(V a,V b) { return {a.x-b.x,a.y-b.y,a.z-b.z,0}; }
V scale(V a,float s) { return {a.x*s,a.y*s,a.z*s,0}; }
V cross(V a,V b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x,0}; }
V unit(V a) {
    float len=std::sqrt(a.x*a.x+a.y*a.y+a.z*a.z);
    if (!(len>0 && std::isfinite(len))) throw std::runtime_error("invalid vector");
    return scale(a,1/len);
}
int number(const char *arg,int min,int max) {
    size_t end;
    int n=std::stoi(arg,&end);
    if (arg[end] || n<min || n>max) throw std::runtime_error("invalid numeric argument");
    return n;
}
std::vector<V> load(const char *path,Job& job) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open scene");
    std::vector<V> data(5), lights, corners;
    // Object of each triangle for local rays, -1 for none (object records).
    std::vector<int> objects;
    int object=-1;
    bool screens=false;
    Textures<V> textures;
    auto bits=[](int i) { float f; std::memcpy(&f,&i,sizeof(i)); return f; };
    std::unordered_map<std::string,V> mats;
    bool camera=false;
    std::string line,op;
    while(std::getline(input,line)) {
        std::istringstream row(line.substr(0,line.find('#')));
        if (!(row>>op)) continue;
        auto vec=[&](bool color=false) {
            V v{};
            if (!(row>>v.x>>v.y>>v.z) || (color && (v.x<0 || v.y<0 || v.z<0)))
                throw std::runtime_error("bad vector in "+line);
            return v;
        };
        std::string name;
        if (op=="camera" && !camera) {
            camera=true;
            data[0]=vec();
            data[1]=unit(sub(vec(),data[0]));
            V right=unit(cross(data[1],vec()));
            float angle;
            if (!(row>>angle) || angle<=0 || angle>=180) throw std::runtime_error("bad fov");
            float h=std::tan(angle*0.00872664626f);
            data[2]=scale(right,h*job.width/job.height);
            data[3]=scale(cross(right,data[1]),h);
        } else if (op=="world") data[4]=vec(true);
        else if (op=="object") {
            double id;
            if (!(row>>id) || !(id>=-1 && id<=INT32_MAX && id==int(id))) throw std::runtime_error("invalid object in "+line);
            object=int(id);
        }
        else if (op=="tex") textures.header(row);
        else if (op=="row") textures.scanline(row);
        else if (op=="mat" && row>>name) {
            V c=vec(true);
            if (c.x>1 || c.y>1 || c.z>1 || !mats.emplace(name,c).second)
                throw std::runtime_error("invalid material "+name);
        } else if (op=="tri" && row>>name && mats.count(name)) {
            V a=vec(), b=vec(), c=vec();
            V albedo=mats.at(name);
            // One-based triplet indices in unused lanes preserve the traversal stride:
            // a.w base color, e1.w normal map, e2.w bump, albedo.w smooth normals.
            std::string marker;
            V e1=sub(b,a), e2=sub(c,a);
            if (row>>marker) {
                if (marker=="n") {
                    albedo.w=bits(int(corners.size()/3)+1);
                    for (int i=0;i<3;i++) corners.push_back(unit(vec()));
                    marker.clear();
                    row>>marker;
                }
                auto addMapping = [&](const Mapping& m) {
                    corners.push_back({m.uv[0],m.uv[1],float(m.image.width),bits(m.image.offset)});
                    corners.push_back({m.uv[2],m.uv[3],float(m.image.height),float(m.extend)+2*float(m.overlay)});
                    corners.push_back({m.uv[4],m.uv[5],float(m.closest),float(m.image.srgb)});
                    if (m.overlay) {
                        const float* p=m.position;
                        corners.push_back({p[0],p[1],p[2],m.factor});
                        corners.push_back({p[3],p[4],p[5],m.detail});
                        corners.push_back({p[6],p[7],p[8],m.rough});
                    }
                };
                if (marker=="uv") {
                    a.w=bits(int(corners.size()/3)+1);
                    size_t start=corners.size();
                    addMapping(textures.mapping(row));
                    marker.clear();
                    row>>marker;
                    if (marker=="screen") {
                        // Flag 4 in the mapping flags; six vectors follow the mapping (and overlay) block.
                        Screen c(row);
                        corners[start+1].w+=4;
                        corners.push_back({c.factor,c.offset,c.sign,c.length});
                        corners.push_back({c.fromMin,c.fromMax,c.toMin,c.toMax});
                        corners.push_back({c.stops[0],c.stops[1],c.stops[2],c.stops[3]});
                        corners.push_back({c.stops[4],c.stops[5],c.stops[6],c.stops[7]});
                        corners.push_back({c.aoDistance,c.aoSamples,c.clamp,0});
                        corners.push_back({0,0,0,0});
                        screens=true;
                        marker.clear();
                        row>>marker;
                    }
                }
                if (!marker.empty() && marker!="bump") {
                    if (marker!="normal" && marker!="object_normal") throw std::runtime_error("unexpected triangle suffix");
                    Mapping m=textures.mapping(row);
                    NormalMap map(m,row,marker=="object_normal");
                    // Negative indices select object space maps.
                    int index=int(corners.size()/3)+1;
                    e1.w=bits(map.object ? -index : index);
                    addMapping(map.mapping);
                    for (int i=0;i<(map.object ? 6 : 9);i++) {
                        const FrameVector& v=map.frame[i];
                        corners.push_back({v.x,v.y,v.z,v.w});
                    }
                    marker.clear();
                    row>>marker;
                }
                if (marker=="bump") {
                    // Strength, signed distance, filter width, detail and roughness, then
                    // three noise-space corners and three rows (bump.inc), as br.cpp checks them.
                    double x[23];
                    for (double& v:x) row>>v;
                    bool ok=!!row && x[0]>0 && x[0]<=1e12 && std::abs(x[1])<=1e12 && x[2]>0 && std::isfinite(x[2]) &&
                            x[2]<=1e30 && x[3]>=0 && x[3]<=8 && x[3]==int(x[3]) && x[4]>=0 && x[4]<=1;
                    for (int i=5;i<23;i++) ok=ok && std::abs(x[i])<=1e30;
                    if (!ok) throw std::runtime_error("invalid bump in "+line);
                    e2.w=bits(int(corners.size()/3)+1);
                    for (int i=0;i<6;i++)
                        corners.push_back({float(x[5+3*i]),float(x[6+3*i]),float(x[7+3*i]),float(i<5 ? x[i] : 0)});
                } else if (!marker.empty()) throw std::runtime_error("unexpected triangle suffix");
            }
            data.insert(data.end(),{a,e1,e2,albedo});
            objects.push_back(object);
            ++job.ntri;
        } else if (op=="point" || op=="area" || op=="ellipse") {
            // Fixed stride before the corner normals. Center.w is 0 for points, 1 for rectangles, 2 for ellipses.
            V center=vec(), u{}, v{}, back{};
            if (op!="point") {
                center.w=op=="ellipse" ? 2 : 1;
                u=vec();
                v=vec();
                back=unit(cross(u,v));
            }
            V intensity=vec(true);
            if (center.w) intensity=scale(intensity,0.31830988618f);
            lights.insert(lights.end(),{center,intensity,u,v,back});
            ++job.nlight;
        } else throw std::runtime_error("invalid record "+line);
        if (row>>name) throw std::runtime_error("extra fields in "+line);
    }
    if (!camera) throw std::runtime_error("missing camera");
    data.insert(data.end(),lights.begin(),lights.end());
    if (textures.remaining) throw std::runtime_error("incomplete texture");
    data.insert(data.end(),corners.begin(),corners.end());
    if (screens) {
        // Triangle objects, four per vector; data[3].w holds the offset.
        if (data.size()+objects.size()/4+1>INT32_MAX) throw std::runtime_error("scene too large");
        data[3].w=bits(int(data.size()));
        objects.resize((objects.size()+3)/4*4,-1);
        for (size_t i=0;i<objects.size();i+=4)
            data.push_back({bits(objects[i]),bits(objects[i+1]),bits(objects[i+2]),bits(objects[i+3])});
    }
    if (!textures.pixels.empty()) {
        if (data.size()>INT32_MAX) throw std::runtime_error("scene too large");
        data[4].w=bits(int(data.size()));
        data.insert(data.end(),textures.pixels.begin(),textures.pixels.end());
    }
    return data;
}
}

int main(int argc,char **argv) try {
    auto start=std::chrono::steady_clock::now();
    if(argc!=8) throw std::runtime_error("scene.br out.pfm width height spp depth seed");
    using host::number;
    Job job{number(argv[3],1,16384),number(argv[4],1,16384),number(argv[5],1,1000000),
            number(argv[6],1,128),number(argv[7],0,2147483647),0,0};
    auto data=host::load(argv[1],job);
    std::vector<V> pixels(job.width*job.height);
    render(job,data.data(),data.size(),pixels.data());
    std::ofstream file(argv[2],std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file<<"PF\n"<<job.width<<" "<<job.height<<"\n-1.0\n";
    // Pack RGB in blocks so a large frame needs hundreds of writes instead of millions.
    float rgb[3*4096];
    size_t used=0;
    for(const V& p:pixels) {
        rgb[used++]=p.x;
        rgb[used++]=p.y;
        rgb[used++]=p.z;
        if (used==3*4096) {
            file.write(reinterpret_cast<const char*>(rgb),sizeof(rgb));
            used=0;
        }
    }
    if (used) file.write(reinterpret_cast<const char*>(rgb),used*sizeof(float));
    file.close();
    std::cerr<<"triangles="<<job.ntri<<" total_ms="
             <<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<"\n";
} catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
