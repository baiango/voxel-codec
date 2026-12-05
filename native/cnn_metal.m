// Metal int8 GEMM for the CNN's 13-tap convolution.
//
// One call computes the whole section: A is [4096 x 416] int8 (13 taps x 32
// embedding bytes), W is [416 x 32] int8 (the model's `conv` array), and the
// output is [4096 x 32] int32.  The kernel accumulates in int32; the CNN's
// maximum |sum| for K=416 is 416 * 128 * 128 = 6.8M, so this is exact.
//
// The Rust side keeps a context per worker thread and falls back to the scalar
// path when `cnn_metal_create` returns NULL.  `VOXC_METAL=0` forces the scalar
// path; `VOXC_METAL=1` makes an unavailable Metal device a hard error.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct CnnMetal {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> abuf;
    id<MTLBuffer> wbuf;
    id<MTLBuffer> cbuf;
    NSUInteger acap;
    NSUInteger wcap;
    NSUInteger ccap;
} CnnMetal;

static const char *kSource =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void cnn_conv(const device char *A [[buffer(0)]],\n"
    "                     const device char *W [[buffer(1)]],\n"
    "                     device int *C [[buffer(2)]],\n"
    "                     uint2 gid [[threadgroup_position_in_grid]],\n"
    "                     uint2 tid [[thread_position_in_threadgroup]])\n"
    "{\n"
    "    const int M = 4096;\n"
    "    const int K = 416;\n"
    "    const int N = 32;\n"
    "    int m0 = int(gid.x) * 128;\n"
    "    uint lid = tid.x + tid.y * 16;\n"
    "    threadgroup char As[128][32];\n"
    "    threadgroup char Ws[32][32];\n"
    "    int acc[8][2];\n"
    "    for (int i = 0; i < 8; i++) { acc[i][0] = 0; acc[i][1] = 0; }\n"
    "    for (int k0 = 0; k0 < K; k0 += 32) {\n"
    "        for (uint i = lid; i < 128u * 32u; i += 256u) {\n"
    "            As[i / 32u][i % 32u] = A[(m0 + int(i / 32u)) * K + k0 + int(i % 32u)];\n"
    "        }\n"
    "        for (uint i = lid; i < 32u * 32u; i += 256u) {\n"
    "            Ws[i / 32u][i % 32u] = W[(k0 + int(i / 32u)) * N + int(i % 32u)];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        int r0 = int(tid.y) * 8;\n"
    "        int c0 = int(tid.x) * 2;\n"
    "        for (int k = 0; k < 32; k++) {\n"
    "            int b0 = Ws[k][c0];\n"
    "            int b1 = Ws[k][c0 + 1];\n"
    "            for (int i = 0; i < 8; i++) {\n"
    "                int a = As[r0 + i][k];\n"
    "                acc[i][0] += a * b0;\n"
    "                acc[i][1] += a * b1;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    int r0 = m0 + int(tid.y) * 8;\n"
    "    int c0 = int(tid.x) * 2;\n"
    "    for (int i = 0; i < 8; i++) {\n"
    "        C[(r0 + i) * N + c0] = acc[i][0];\n"
    "        C[(r0 + i) * N + c0 + 1] = acc[i][1];\n"
    "    }\n"
    "}\n";

static int ensure_buffer(id<MTLDevice> dev, id<MTLBuffer> *buf, NSUInteger *cap, NSUInteger need) {
    if (*cap >= need) {
        return 0;
    }
    if (*buf) {
        [*buf release];
        *buf = nil;
    }
    *buf = [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    if (!*buf) {
        return -1;
    }
    *cap = need;
    return 0;
}

CnnMetal *cnn_metal_create(void) {
    CnnMetal *c = (CnnMetal *)calloc(1, sizeof(CnnMetal));
    if (!c) {
        return NULL;
    }
    @autoreleasepool {
        c->device = MTLCreateSystemDefaultDevice();
        if (!c->device) {
            free(c);
            return NULL;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [c->device newLibraryWithSource:[NSString stringWithUTF8String:kSource]
                                                      options:nil
                                                        error:&err];
        if (!lib) {
            fprintf(stderr, "cnn_metal: shader compile failed: %s\n",
                    err ? [[err description] UTF8String] : "unknown error");
            [c->device release];
            free(c);
            return NULL;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"cnn_conv"];
        if (!fn) {
            fprintf(stderr, "cnn_metal: kernel cnn_conv not found\n");
            [lib release];
            [c->device release];
            free(c);
            return NULL;
        }
        c->pipeline = [c->device newComputePipelineStateWithFunction:fn error:&err];
        [fn release];
        [lib release];
        if (!c->pipeline) {
            fprintf(stderr, "cnn_metal: pipeline creation failed: %s\n",
                    err ? [[err description] UTF8String] : "unknown error");
            [c->device release];
            free(c);
            return NULL;
        }
        c->queue = [c->device newCommandQueue];
        if (!c->queue) {
            [c->pipeline release];
            [c->device release];
            free(c);
            return NULL;
        }
    }
    return c;
}

void cnn_metal_destroy(CnnMetal *c) {
    if (!c) {
        return;
    }
    if (c->abuf) [c->abuf release];
    if (c->wbuf) [c->wbuf release];
    if (c->cbuf) [c->cbuf release];
    if (c->pipeline) [c->pipeline release];
    if (c->queue) [c->queue release];
    if (c->device) [c->device release];
    free(c);
}

int cnn_metal_conv(CnnMetal *c, const int8_t *a, const int8_t *w, int32_t *out, int m) {
    if (!c || !a || !w || !out) {
        return -1;
    }
    if (m != 4096) {
        return -2;
    }
    const NSUInteger abytes = (NSUInteger)m * 416u;
    const NSUInteger wbytes = 416u * 32u;
    const NSUInteger cbytes = (NSUInteger)m * 32u * sizeof(int32_t);
    if (ensure_buffer(c->device, &c->abuf, &c->acap, abytes) != 0 ||
        ensure_buffer(c->device, &c->wbuf, &c->wcap, wbytes) != 0 ||
        ensure_buffer(c->device, &c->cbuf, &c->ccap, cbytes) != 0) {
        return -3;
    }
    memcpy([c->abuf contents], a, abytes);
    memcpy([c->wbuf contents], w, wbytes);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        if (!cb || !e) {
            return -4;
        }
        [e setComputePipelineState:c->pipeline];
        [e setBuffer:c->abuf offset:0 atIndex:0];
        [e setBuffer:c->wbuf offset:0 atIndex:1];
        [e setBuffer:c->cbuf offset:0 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(32, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            fprintf(stderr, "cnn_metal: command buffer failed: %s\n",
                    [[cb.error description] UTF8String]);
            return -5;
        }
    }
    memcpy(out, [c->cbuf contents], cbytes);
    return 0;
}
