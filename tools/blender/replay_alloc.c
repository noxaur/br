// SPDX-License-Identifier: MIT
// Optional allocation policy for the Linux x86-64 Blender 5.3.0 replay process.
// Build and launch instructions, limitations and scope are in docs/corpus.md.
#include <malloc.h>
#include <stddef.h>

#if !defined(__GLIBC__) || !defined(__x86_64__)
#  error "This replay allocator requires x86-64 glibc"
#endif

extern void *__libc_malloc(size_t);

void *malloc(size_t size)
{
    // BMesh allocates 2048 loops per pool chunk, rounded to a power of two
    // with room for headers. Bevel sums UVs in pointer-hashed Set order.
    // Keep low address bits stable across processes, including the extra
    // bits Blender uses for probing collisions. Never modify the UV data.
    const size_t kib = 1024;
    if (size >= 124 * kib && size <= 260 * kib) {
        return memalign(4096 * kib, size);
    }
    return __libc_malloc(size);
}
