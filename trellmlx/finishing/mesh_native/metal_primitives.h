// Adapted from pedronaugusto/mtlmesh 4a46faa, MIT. See LICENSE.
// Host-side GPU parallel primitives using Metal compute shaders
#pragma once

#import "metal_context.h"
#import <Metal/Metal.h>
#import <vector>

namespace mtlmesh {

class MetalPrimitives {
public:
    static MetalPrimitives& instance();

    // Exclusive prefix sum: output[i] = sum(input[0..i-1])
    // In-place capable (input == output ok)
    void exclusive_sum(id<MTLBuffer> data, int N);

    // Inclusive prefix sum: output[i] = sum(input[0..i])
    void inclusive_sum(id<MTLBuffer> data, int N);

    // Radix sort key-value pairs
    void sort_pairs_int(id<MTLBuffer> keys, id<MTLBuffer> values, int N);
    void sort_pairs_uint64(id<MTLBuffer> keys, id<MTLBuffer> values, int N);

    // Run-length encode: given sorted keys, find unique keys and their counts
    // Returns number of unique keys
    int run_length_encode(id<MTLBuffer> sorted_keys, id<MTLBuffer> unique_keys,
                          id<MTLBuffer> counts, int N);

    // Segmented reduce (sum)
    void segmented_sum_float(id<MTLBuffer> input, id<MTLBuffer> output,
                             id<MTLBuffer> offsets, int num_segments);
private:
    MetalPrimitives() = default;
    id<MTLBuffer> temp_buffer(size_t bytes);

};

} // namespace mtlmesh
