#import <Metal/Metal.h>
#include "device.h"
#include <algorithm>
#include <cstring>
#include <future>
#include <memory>

struct Split { uint32_t slices,npix; };

// Small images leave most of the GPU idle while each thread walks all spp samples serially.
// Split samples across threads until roughly 2^17 threads are in flight (power of two, <=64, <=spp).
// Depends only on the job, never on the device or threadgroup size, so output stays reproducible.
// With multiple slices, npix*slices < 2^18: the uint grid index cannot overflow and partials stay under 4 MiB.
// BR_SLICES=1 is the only override: it disables splitting for A/B runs.
static uint32_t sliceCount(const Job &job) {
    if (getenv("BR_SLICES")) return host::number(getenv("BR_SLICES"),1,1);
    uint64_t npix=uint64_t(job.width)*job.height;
    uint32_t slices=1;
    while (slices<64 && 2*slices<=uint32_t(job.spp) && npix*slices<(1u<<17)) slices*=2;
    return slices;
}

// Dense scenes: the linear scan in hit() costs ntri tests per ray. From BVH_MIN triangles on, a host-built
// binned-SAH BVH2 is uploaded and the shader is compiled with BR_BVH (see trace.metal.inc). The linear path
// compiles the unchanged source with default options. BR_ACCEL=linear|bvh forces a path for A/B runs.
// At 128 triangles the M4 sweep already favors traversal at 640x480. Keep tiny scenes on the linear path.
static const int BVH_MIN=128;

static bool useBvh(const Job &job) {
    if (job.ntri<=0 || job.ntri>=(1<<27)) return false;  // leaf start must fit 27 bits
    if (const char *mode=getenv("BR_ACCEL")) {
        if (!strcmp(mode,"bvh")) return true;
        if (!strcmp(mode,"linear")) return false;
        throw std::runtime_error("BR_ACCEL must be linear or bvh");
    }
    return job.ntri>=BVH_MIN;
}

namespace {
struct Aabb {
    float lo[3]={3e38f,3e38f,3e38f}, hi[3]={-3e38f,-3e38f,-3e38f};
    void grow(const Aabb &b) { for (int k=0;k<3;k++) { lo[k]=std::min(lo[k],b.lo[k]); hi[k]=std::max(hi[k],b.hi[k]); } }
    float area() const {
        float d[3];
        for (int k=0;k<3;k++) d[k]=std::max(0.f,hi[k]-lo[k]);
        return d[0]*d[1]+d[1]*d[2]+d[2]*d[0];
    }
};

struct Bvh {
    std::vector<Aabb> box;
    std::vector<float> cen;
    std::vector<int> idx;
    std::vector<V> node, tri;
    int maxLeaf=4;
    int depth=0;
    double ms=0;

    static V corner(const float *v,int ref) { V r{v[0],v[1],v[2],0}; memcpy(&r.w,&ref,4); return r; }
    Aabb bounds(int b,int e) const { Aabb r; for (int i=b;i<e;i++) r.grow(box[idx[i]]); return r; }

    // Returns the child ref for triangles idx[b,e). SAH to depth 32, then median splits: depth <= 32+27 < 64.
    int build(int b,int e,int level) {
        depth=std::max(depth,level);
        int n=e-b;
        if (n<=maxLeaf) return ~(b<<4|n);
        float clo[3]={3e38f,3e38f,3e38f}, chi[3]={-3e38f,-3e38f,-3e38f};
        for (int i=b;i<e;i++) for (int k=0;k<3;k++) {
            clo[k]=std::min(clo[k],cen[3*idx[i]+k]);
            chi[k]=std::max(chi[k],cen[3*idx[i]+k]);
        }
        const int NB=16;
        int axis=-1, split=-1;
        float best=3e38f;
        for (int k=0;level<32 && k<3;k++) {
            float ext=chi[k]-clo[k];
            if (!(ext>0) || !std::isfinite(ext) || !std::isfinite(NB/ext)) continue;
            Aabb bins[NB]; int cnt[NB]={};
            float scale=NB/ext;
            for (int i=b;i<e;i++) {
                int j=std::min(NB-1,int((cen[3*idx[i]+k]-clo[k])*scale));
                bins[j].grow(box[idx[i]]); cnt[j]++;
            }
            float rightArea[NB]; int rightCount[NB]; Aabb acc; int c=0;
            for (int j=NB-1;j>0;j--) { acc.grow(bins[j]); c+=cnt[j]; rightArea[j]=acc.area(); rightCount[j]=c; }
            acc=Aabb(); c=0;
            for (int j=0;j<NB-1;j++) {
                acc.grow(bins[j]); c+=cnt[j];
                if (!c || !rightCount[j+1]) continue;
                float cost=acc.area()*c+rightArea[j+1]*rightCount[j+1];
                if (cost<best) { best=cost; axis=k; split=j; }
            }
        }
        int m;
        if (axis>=0) {
            float scale=NB/(chi[axis]-clo[axis]);
            m=int(std::partition(idx.begin()+b,idx.begin()+e,[&](int t) {
                return std::min(NB-1,int((cen[3*t+axis]-clo[axis])*scale))<=split; })-idx.begin());
        } else {
            int k=0;
            for (int a=1;a<3;a++) if (chi[a]-clo[a]>chi[k]-clo[k]) k=a;
            m=b+n/2;
            std::nth_element(idx.begin()+b,idx.begin()+m,idx.begin()+e,[&](int x,int y) { return cen[3*x+k]<cen[3*y+k]; });
        }
        if (m==b || m==e) m=b+n/2;
        int id=int(node.size()/4);
        node.resize(node.size()+4);
        int l=build(b,m,level+1), r=build(m,e,level+1);
        Aabb bl=bounds(b,m), br=bounds(m,e);
        node[4*id]=corner(bl.lo,l); node[4*id+1]=corner(bl.hi,r);
        node[4*id+2]=corner(br.lo,0); node[4*id+3]=corner(br.hi,0);
        return id;
    }

    explicit Bvh(const V *t,int ntri,int cap) : box(ntri), cen(3*size_t(ntri)), idx(ntri), maxLeaf(cap) {
        for (int i=0;i<ntri;i++) {
            const V &a=t[4*i], &e=t[4*i+1], &f=t[4*i+2];
            float p[3][3]={{a.x,a.y,a.z},{a.x+e.x,a.y+e.y,a.z+e.z},{a.x+f.x,a.y+f.y,a.z+f.z}};
            Aabb &bx=box[i];
            float mag=0, ext=0;
            for (auto &q:p) for (int k=0;k<3;k++) {
                bx.lo[k]=std::min(bx.lo[k],q[k]); bx.hi[k]=std::max(bx.hi[k],q[k]);
                mag=std::max(mag,std::fabs(q[k]));
            }
            for (int k=0;k<3;k++) ext=std::max(ext,bx.hi[k]-bx.lo[k]);
            // Padding covers float rounding of the vertex sums above and of the device slab test.
            float pad=1e-5f*(mag+ext)+1e-30f;
            for (int k=0;k<3;k++) { bx.lo[k]-=pad; bx.hi[k]+=pad; cen[3*i+k]=.5f*(bx.lo[k]+bx.hi[k]); }
            for (int k=0;k<3;k++) if (!std::isfinite(cen[3*i+k])) cen[3*i+k]=0;
            idx[i]=i;
        }
        node.resize(4);  // root slot
        int root=build(0,ntri,0);
        if (root<0) {  // one leaf: root = {leaf, empty box}
            Aabb all=bounds(0,ntri), none;
            node[0]=corner(all.lo,root); node[1]=corner(all.hi,~0);  // ~0: empty leaf, never the root
            node[2]=corner(none.lo,0); node[3]=corner(none.hi,0);
        } else std::copy(node.begin()+4*root,node.begin()+4*root+4,node.begin());
        tri.resize(3*size_t(ntri));
        for (int k=0;k<ntri;k++) {
            int i=idx[k];
            tri[3*k]=t[4*i]; memcpy(&tri[3*k].w,&i,4);
            tri[3*k+1]=t[4*i+1]; tri[3*k+2]=t[4*i+2];
        }
    }
};
}

void render(Job job, const V *data, V *pixels) {
    @autoreleasepool {
        id<MTLDevice> device=MTLCreateSystemDefaultDevice();
        if (!device) throw std::runtime_error("Metal unavailable");
        NSError *error=nil;
        NSString *source =
#include "trace.metal.inc"
        ;
        bool bvh=useBvh(job);
        // With many lights, shadow queries dominate. Smaller leaves reject
        // more triangles before the shader has to test them individually.
        bool many=bvh && job.nlight>=9;
        // The host build overlaps the shader compile; get() rethrows any build failure.
        std::future<std::unique_ptr<Bvh>> building;
        if (bvh) building=std::async(std::launch::async,[&] {
            auto t0=std::chrono::steady_clock::now();
            auto tree=std::make_unique<Bvh>(data+5,job.ntri,many ? 2 : 4);
            tree->ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
            return tree;
        });
        MTLCompileOptions *options=nil;
        if (bvh) {
            options=[MTLCompileOptions new];
            options.preprocessorMacros=many ? @{@"BR_BVH":@1, @"BR_MANY":@1} : @{@"BR_BVH":@1};
        }
        auto lib=[device newLibraryWithSource:source options:options error:&error];
        if (!lib) throw std::runtime_error(error.localizedDescription.UTF8String);
        auto pipe=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"trace"] error:&error];
        if (!pipe) throw std::runtime_error(error.localizedDescription.UTF8String);
        Split split{sliceCount(job),uint32_t(job.width*job.height)};
        id<MTLComputePipelineState> resolve=nil;
        if (split.slices>1) {
            resolve=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"resolve"] error:&error];
            if (!resolve) throw std::runtime_error(error.localizedDescription.UTF8String);
        }
        size_t size=job.width*job.height*sizeof(V);
        auto input=[device newBufferWithBytes:data length:(5+4*job.ntri+2*job.nlight)*sizeof(V)
                                     options:MTLResourceStorageModeShared];
        auto output=[device newBufferWithLength:size options:MTLResourceStorageModeShared];
        id<MTLBuffer> partial=split.slices>1
            ? [device newBufferWithLength:size*split.slices options:MTLResourceStorageModePrivate] : output;
        id<MTLBuffer> nodes=nil, bvhTris=nil;
        double uploadMs=0;
        std::unique_ptr<Bvh> tree;
        if (bvh) {
            tree=building.get();
            if (tree->depth>=64) throw std::runtime_error("BVH deeper than the shader stack");
            auto uploadStart=std::chrono::steady_clock::now();
            nodes=[device newBufferWithBytes:tree->node.data() length:tree->node.size()*sizeof(V)
                                     options:MTLResourceStorageModeShared];
            bvhTris=[device newBufferWithBytes:tree->tri.data() length:tree->tri.size()*sizeof(V)
                                       options:MTLResourceStorageModeShared];
            uploadMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-uploadStart).count();
            if (!nodes || !bvhTris) throw std::runtime_error("Metal allocation failed");
        }
        auto queue=[device newCommandQueue];
        auto cmd=[queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        if (!input || !output || !partial || !enc) throw std::runtime_error("Metal allocation failed");
        [enc setComputePipelineState:pipe];
        [enc setBytes:&job length:sizeof(job) atIndex:0];
        int skipBlack=getenv("BR_BLACK") ? host::number(getenv("BR_BLACK"),0,1) : int(split.slices>1);
        [enc setBytes:&skipBlack length:sizeof(int) atIndex:3];
        [enc setBytes:&split length:sizeof(split) atIndex:4];
        [enc setBuffer:input offset:0 atIndex:1];
        [enc setBuffer:partial offset:0 atIndex:2];
        if (bvh) {
            [enc setBuffer:nodes offset:0 atIndex:5];
            [enc setBuffer:bvhTris offset:0 atIndex:6];
        }
        int group=getenv("BR_GROUP") ? host::number(getenv("BR_GROUP"),1,pipe.maxTotalThreadsPerThreadgroup) : 64;
        [enc dispatchThreads:MTLSizeMake(size_t(split.npix)*split.slices,1,1)
            threadsPerThreadgroup:MTLSizeMake(group,1,1)];
        if (resolve) {
            // Serial encoder: resolve starts after trace has finished writing partials.
            [enc setComputePipelineState:resolve];
            [enc setBuffer:partial offset:0 atIndex:1];
            [enc setBuffer:output offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(split.npix,1,1)
                threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64,resolve.maxTotalThreadsPerThreadgroup),1,1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status!=MTLCommandBufferStatusCompleted)
            throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
        memcpy(pixels,output.contents,size);
        std::cerr<<"device="<<device.name.UTF8String<<" group="<<group<<" slices="<<split.slices
                 <<" accel="<<(bvh ? "bvh" : "linear");
        if (tree) std::cerr<<" bvh_nodes="<<tree->node.size()/4<<" bvh_depth="<<tree->depth<<" bvh_build_ms="<<tree->ms
                           <<" bvh_upload_ms="<<uploadMs;
        std::cerr<<" gpu_ms="<<(cmd.GPUEndTime-cmd.GPUStartTime)*1000
                 <<" allocated="<<device.currentAllocatedSize<<" ";
    }
}
