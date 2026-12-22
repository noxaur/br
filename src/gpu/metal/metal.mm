#import <Metal/Metal.h>
#include "device_types.h"
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <cstdio>

static int number(const char *arg, int low, int high) {
    size_t end;
    int value = std::stoi(arg, &end);
    if (arg[end] || value < low || value > high) throw std::runtime_error("invalid numeric argument");
    return value;
}

struct Split { uint32_t slices,npix; };

// Small images leave most of the GPU idle while each thread walks all spp samples serially.
// Split samples across threads until roughly 2^17 threads are in flight (power of two, <=64, <=spp).
// Depends only on the job, never on the device or threadgroup size, so output stays reproducible.
// With multiple slices, npix*slices < 2^18: the uint grid index cannot overflow and partials stay under 4 MiB.
// BR_SLICES=1 is the only override: it disables splitting for A/B runs.
static uint32_t sliceCount(const Job &job) {
    if (getenv("BR_SLICES")) return number(getenv("BR_SLICES"),1,1);
    uint64_t npix=uint64_t(job.width)*job.height;
    uint32_t slices=1;
    while (slices<64 && 2*slices<=uint32_t(job.spp) && npix*slices<(1u<<17)) slices*=2;
    return slices;
}

// grouped: BR_GROUPED, one shadow ray per group of four analytic lights (trace.metal.inc).
static int render(Job job, Buffers buffers, bool grouped) noexcept try {
    auto [data, count, pixels, hostNodes, nodeCount, hostTris] = buffers;
    // As cuda.cu does, name each stage on stderr so a black-box timeout reports whether the kernel was still
    // compiling or already rendering. The runners set BR_CUDA_DIAGNOSTICS for every GPU backend.
    const bool diagnostics=getenv("BR_CUDA_DIAGNOSTICS")!=nullptr || getenv("BR_METAL_DIAGNOSTICS")!=nullptr;
    auto stage=[&](const char *name) {
        if (diagnostics) { fprintf(stderr,"metal stage=%s\n",name); fflush(stderr); }
    };
    stage("runtime-initialization");
    @autoreleasepool {
        id<MTLDevice> device=MTLCreateSystemDefaultDevice();
        if (!device) throw std::runtime_error("Metal unavailable");
        NSError *error=nil;
        NSString *source =
#include "trace.metal.inc"
        ;
        bool bvh=nodeCount != 0;
        // With many lights, shadow queries dominate. Smaller leaves reject
        // more triangles before the shader has to test them individually.
        bool many=bvh && job.nlight>=9;
        // Media count in data[5].y (gpu.rs). Without media the kernel is compiled without their code, as
        // fast math would otherwise schedule the shared paths differently by an ulp.
        int32_t nmedia=0;
        if (count>5) memcpy(&nmedia,&data[5].y,sizeof nmedia);
        bool media=nmedia!=0;
        MTLCompileOptions *options=nil;
        int32_t hitLimits=0;
        if (count>5) memcpy(&hitLimits,&data[5].w,sizeof hitLimits);
        // A bounce-only table must keep the unclamped shader variant.
        if (hitLimits && data[hitLimits].x==0 && data[hitLimits].y==0) hitLimits=0;
        // gpu.rs writes {outside media count, shadow glass} just before the media whenever either
        // shadow glass or media exist. BR_WATER compiles the shadow glass walk and interior media
        // only for scenes that use them, so every other scene keeps its exact kernel.
        bool water=false;
        int32_t mediaAt=0;
        if (count>5) memcpy(&mediaAt,&data[5].x,sizeof mediaAt);
        if (mediaAt>0 && size_t(mediaAt)<=count) {
            int32_t outside=0;
            memcpy(&outside,&data[mediaAt-1].x,sizeof outside);
            water=data[mediaAt-1].y!=0 || outside<nmedia;
        }
        if (bvh || grouped || media || hitLimits || water) {
            NSMutableDictionary *macros=[NSMutableDictionary dictionary];
            if (bvh) macros[@"BR_BVH"]=@1;
            if (many) macros[@"BR_MANY"]=@1;
            if (grouped) macros[@"BR_GROUPED"]=@1;
            if (hitLimits) macros[@"BR_HIT_CLAMP"]=@1;
            if (media) macros[@"BR_MEDIA"]=@1;
            if (water) macros[@"BR_WATER"]=@1;
            options=[MTLCompileOptions new];
            options.preprocessorMacros=macros;
        }
        stage("kernel-compile");
        auto lib=[device newLibraryWithSource:source options:options error:&error];
        if (!lib) throw std::runtime_error(error.localizedDescription.UTF8String);
        stage("pipeline-creation");
        auto pipe=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"trace"] error:&error];
        if (!pipe) throw std::runtime_error(error.localizedDescription.UTF8String);
        Split split{sliceCount(job),uint32_t(job.width*job.height)};
        id<MTLComputePipelineState> resolve=nil;
        if (split.slices>1) {
            resolve=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"resolve"] error:&error];
            if (!resolve) throw std::runtime_error(error.localizedDescription.UTF8String);
        }
        size_t size=job.width*job.height*sizeof(V);
        stage("buffer-upload");
        auto input=[device newBufferWithBytes:data length:count*sizeof(V)
                                     options:MTLResourceStorageModeShared];
        auto output=[device newBufferWithLength:size options:MTLResourceStorageModeShared];
        id<MTLBuffer> partial=split.slices>1
            ? [device newBufferWithLength:size*split.slices options:MTLResourceStorageModePrivate] : output;
        id<MTLBuffer> nodes=nil, bvhTris=nil;
        double uploadMs=0;
        if (bvh) {
            auto uploadStart=std::chrono::steady_clock::now();
            nodes=[device newBufferWithBytes:hostNodes length:nodeCount*sizeof(V)
                                     options:MTLResourceStorageModeShared];
            bvhTris=[device newBufferWithBytes:hostTris length:(3 * size_t(job.ntri))*sizeof(V)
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
        int skipBlack=getenv("BR_BLACK") ? number(getenv("BR_BLACK"),0,1) : int(split.slices>1);
        [enc setBytes:&skipBlack length:sizeof(int) atIndex:3];
        [enc setBytes:&split length:sizeof(split) atIndex:4];
        [enc setBuffer:input offset:0 atIndex:1];
        [enc setBuffer:partial offset:0 atIndex:2];
        if (bvh) {
            [enc setBuffer:nodes offset:0 atIndex:5];
            [enc setBuffer:bvhTris offset:0 atIndex:6];
        }
        int group=getenv("BR_GROUP") ? number(getenv("BR_GROUP"),1,pipe.maxTotalThreadsPerThreadgroup) : 64;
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
        stage("render");
        [cmd commit];
        [cmd waitUntilCompleted];
        stage("resolve-and-download");
        if (cmd.status!=MTLCommandBufferStatusCompleted)
            throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
        memcpy(pixels,output.contents,size);
        std::cerr<<"device="<<device.name.UTF8String<<" group="<<group<<" slices="<<split.slices
                 <<" accel="<<(bvh ? "bvh" : "linear");
        if (bvh) std::cerr<<" bvh_upload_ms="<<uploadMs;
        std::cerr<<" gpu_ms="<<(cmd.GPUEndTime-cmd.GPUStartTime)*1000
                 <<" allocated="<<device.currentAllocatedSize<<" ";
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}

// Exhaustive direct light: one shadow ray per light that passes its masks.
extern "C" int br_render(Job job, Buffers buffers) noexcept { return render(job, buffers, false); }

// Explicit opt-in: one shadow ray per group of four analytic lights, chosen by unoccluded
// contribution. Same ABI, inputs and output layout as br_render.
extern "C" int br_render_grouped(Job job, Buffers buffers) noexcept { return render(job, buffers, true); }
