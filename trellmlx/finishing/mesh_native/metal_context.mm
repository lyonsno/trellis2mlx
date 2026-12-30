// Adapted from pedronaugusto/mtlmesh 4a46faa, MIT. See LICENSE.
// Metal context implementation
#import "metal_context.h"
#include "shaders.h"

namespace mtlmesh {

MetalContext& MetalContext::instance() {
    static MetalContext ctx;
    return ctx;
}

MetalContext::MetalContext() {
    device_ = MTLCreateSystemDefaultDevice();
    MESH_CHECK(device_ != nil, "[MtlMesh] No Metal device found");
    queue_ = [device_ newCommandQueue];
    MESH_CHECK(queue_ != nil, "[MtlMesh] Failed to create command queue");

    NSError* error = nil;
    auto options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion3_1;
    library_ = [device_ newLibraryWithSource:[NSString stringWithUTF8String:source]
                                   options:options error:&error];
    MESH_CHECK(library_ != nil, "Metal compilation failed: ",
               error ? error.localizedDescription.UTF8String : "unknown error");
}

id<MTLComputePipelineState> MetalContext::pipeline(const std::string& kernel_name) {
    std::lock_guard<std::mutex> lock(mutex_);

    auto it = pipelines_.find(kernel_name);
    if (it != pipelines_.end()) {
        return it->second;
    }

    NSString* name = [NSString stringWithUTF8String:kernel_name.c_str()];
    id<MTLFunction> func = [library_ newFunctionWithName:name];
    MESH_CHECK(func != nil, "[MtlMesh] Kernel '", kernel_name, "' not found in Metal library");

    NSError* error = nil;
    id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:func error:&error];
    MESH_CHECK(pso != nil, "[MtlMesh] Failed to create pipeline for '", kernel_name, "': ",
                error ? [[error localizedDescription] UTF8String] : "unknown");

    pipelines_[kernel_name] = pso;
    return pso;
}

void MetalContext::dispatch(const std::string& kernel_name,
                            const std::function<void(id<MTLComputeCommandEncoder>)>& encode,
                            uint32_t thread_count) {
    if (thread_count == 0) return;

    auto pso = pipeline(kernel_name);
    NSUInteger maxThreads = [pso maxTotalThreadsPerThreadgroup];
    NSUInteger threadGroupSize = std::min((NSUInteger)256, maxThreads);

    @autoreleasepool {
        id<MTLCommandBuffer> cmdBuf = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cmdBuf computeCommandEncoder];
        [encoder setComputePipelineState:pso];

        encode(encoder);

        MTLSize gridSize = MTLSizeMake(thread_count, 1, 1);
        MTLSize groupSize = MTLSizeMake(threadGroupSize, 1, 1);
        [encoder dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [encoder endEncoding];
        [cmdBuf commit];
        complete(cmdBuf);
    }
}

} // namespace mtlmesh
