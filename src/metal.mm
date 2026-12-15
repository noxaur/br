#import <Metal/Metal.h>
#include "device.h"
#include "gpu_bvh.h"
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
