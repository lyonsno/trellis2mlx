// Adapted from pedronaugusto/mtlmesh 4a46faa, MIT. See LICENSE.
// Metal device, command queue, and compute pipeline state management
#pragma once

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <string>
#include <unordered_map>
#include <mutex>
#include <functional>
#include <stdexcept>
#include <sstream>
#include <cmath>
#include <algorithm>

namespace mtlmesh {

template <typename... Args>
inline void check(bool condition, Args... args) {
    if (!condition) {
        std::ostringstream message;
        (message << ... << args);
        throw std::runtime_error(message.str());
    }
}
#define MESH_CHECK(...) ::mtlmesh::check(__VA_ARGS__)

inline id<MTLBuffer> checked_buffer(id<MTLDevice> device, size_t size) {
    // Zero boundary edges are normal for closed surfaces.
    auto buffer = [device newBufferWithLength:std::max(size_t(4), size)
                                     options:MTLResourceStorageModeShared];
    MESH_CHECK(buffer != nil, "Metal allocation failed (", size, " bytes)");
    return buffer;
}

inline void complete(id<MTLCommandBuffer> command) {
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted)
        throw std::runtime_error(command.error ? command.error.localizedDescription.UTF8String
                                              : "Metal dispatch failed");
}

class MetalContext {
public:
    static MetalContext& instance();

    id<MTLDevice> device() const { return device_; }
    id<MTLCommandQueue> queue() const { return queue_; }

    // Get or create a compute pipeline state for a kernel function
    id<MTLComputePipelineState> pipeline(const std::string& kernel_name);

    // Execute a compute kernel synchronously
    void dispatch(const std::string& kernel_name,
                  const std::function<void(id<MTLComputeCommandEncoder>)>& encode,
                  uint32_t thread_count);

private:
    MetalContext();
    ~MetalContext() = default;
    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    id<MTLDevice> device_;
    id<MTLCommandQueue> queue_;
    id<MTLLibrary> library_;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines_;
    std::mutex mutex_;
};

} // namespace mtlmesh
