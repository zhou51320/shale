// tp2_weight_slice.hpp - Lossless Block-Aligned GGML Quantized Weight Slicing for TP=2
// Pure C++17 header (g++-12 / CUDA 12.8 compatible); zero dequantization loss for all GGML quant types.
// Place at: /root/polystrata/engine/src/poly/tp2_weight_slice.hpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace shale::tp2 {

struct QuantBlockInfo {
    int qk = 0;           // elements per quant block
    size_t type_size = 0; // bytes per quant block
};

// Standard GGML type IDs (matches gguf_types.hpp / ggml.h)
inline QuantBlockInfo quant_block_info(uint32_t ggml_type) {
    switch (ggml_type) {
        case 0:  return {1,   4};    // F32
        case 1:  return {1,   2};    // F16
        case 2:  return {32,  18};   // Q4_0
        case 3:  return {32,  20};   // Q4_1
        case 6:  return {32,  22};   // Q5_0
        case 7:  return {32,  24};   // Q5_1
        case 8:  return {32,  34};   // Q8_0
        case 10: return {256, 84};   // Q2_K
        case 11: return {256, 110};  // Q3_K
        case 12: return {256, 144};  // Q4_K
        case 13: return {256, 176};  // Q5_K
        case 14: return {256, 210};  // Q6_K
        case 16: return {256, 66};   // IQ2_XXS
        case 17: return {256, 74};   // IQ2_XS
        case 18: return {256, 98};   // IQ3_XXS
        case 19: return {256, 50};   // IQ1_S
        case 20: return {32,  18};   // IQ4_NL
        case 21: return {256, 110};  // IQ3_S
        case 22: return {256, 82};   // IQ2_S
        case 23: return {256, 136};  // IQ4_XS
        case 30: return {1,   2};    // BF16
        default:
            throw std::runtime_error("tp2_weight_slice: unsupported ggml_type=" + std::to_string(ggml_type));
    }
}

inline size_t quant_row_bytes(uint32_t ggml_type, int64_t n_cols) {
    const auto bi = quant_block_info(ggml_type);
    if (n_cols % bi.qk != 0)
        throw std::runtime_error("tp2_weight_slice: n_cols=" + std::to_string(n_cols) +
                                 " not aligned to qk=" + std::to_string(bi.qk));
    return (size_t)(n_cols / bi.qk) * bi.type_size;
}

// Column-parallel (output-row contiguous slice): [n_in, n_out] -> [n_in, row_n] starting at row_lo
inline void slice_rows_contig(const void* src, void* dst, uint32_t ggml_type,
                              int64_t n_in, int64_t row_lo, int64_t row_n) {
    const size_t rb = quant_row_bytes(ggml_type, n_in);
    const auto* s = static_cast<const uint8_t*>(src) + (size_t)row_lo * rb;
    std::memcpy(dst, s, (size_t)row_n * rb);
}

// Multi-segment output-row gather: concatenates each (row_lo, row_n) range into dst
inline void slice_rows_ranges(const void* src, void* dst, uint32_t ggml_type,
                              int64_t n_in, const std::vector<std::pair<int64_t, int64_t>>& ranges) {
    const size_t rb = quant_row_bytes(ggml_type, n_in);
    const auto* s = static_cast<const uint8_t*>(src);
    auto* d = static_cast<uint8_t*>(dst);
    for (const auto& rg : ranges) {
        const size_t bytes = (size_t)rg.second * rb;
        std::memcpy(d, s + (size_t)rg.first * rb, bytes);
        d += bytes;
    }
}

// Multi-segment input-column gather: for each output row r in [0, n_out), concatenates each (col_lo, col_n) range
// Lossless when every col_lo and col_n is a multiple of qk (e.g. GDN ssm_out: 1024-col ranges; 1D F32 vec: qk=1).
inline void slice_cols_ranges(const void* src, void* dst, uint32_t ggml_type,
                              int64_t n_in, int64_t n_out,
                              const std::vector<std::pair<int64_t, int64_t>>& ranges) {
    const auto bi = quant_block_info(ggml_type);
    if (n_in % bi.qk != 0)
        throw std::runtime_error("tp2_weight_slice: n_in not aligned to qk=" + std::to_string(bi.qk));
    const size_t src_rb = (size_t)(n_in / bi.qk) * bi.type_size;
    std::vector<std::pair<size_t, size_t>> byte_ranges;
    byte_ranges.reserve(ranges.size());
    size_t dst_rb = 0;
    for (const auto& rg : ranges) {
        if (rg.first % bi.qk != 0 || rg.second % bi.qk != 0)
            throw std::runtime_error("tp2_weight_slice: col range not aligned to qk=" + std::to_string(bi.qk));
        const size_t off = (size_t)(rg.first / bi.qk) * bi.type_size;
        const size_t len = (size_t)(rg.second / bi.qk) * bi.type_size;
        byte_ranges.push_back({off, len});
        dst_rb += len;
    }
    const auto* s = static_cast<const uint8_t*>(src);
    auto* d = static_cast<uint8_t*>(dst);
    for (int64_t r = 0; r < n_out; ++r) {
        const uint8_t* sr = s + (size_t)r * src_rb;
        uint8_t* dr = d + (size_t)r * dst_rb;
        for (const auto& br : byte_ranges) {
            std::memcpy(dr, sr + br.first, br.second);
            dr += br.second;
        }
    }
}

// Single-range input-column slice wrapper
inline void slice_cols_contig(const void* src, void* dst, uint32_t ggml_type,
                              int64_t n_in, int64_t n_out, int64_t col_lo, int64_t col_n) {
    slice_cols_ranges(src, dst, ggml_type, n_in, n_out, {{col_lo, col_n}});
}

// 3D Expert Tensor Slicer: [n_in, n_out, n_exp] stored as n_exp contiguous matrices of [n_in, n_out]
inline void slice_experts_rows(const void* src, void* dst, uint32_t ggml_type,
                               int64_t n_in, int64_t n_out_full, int64_t n_exp,
                               int64_t row_lo, int64_t row_n) {
    const size_t rb = quant_row_bytes(ggml_type, n_in);
    const size_t src_stride = (size_t)n_out_full * rb;
    const size_t dst_stride = (size_t)row_n * rb;
    const size_t row_off = (size_t)row_lo * rb;
    const auto* s = static_cast<const uint8_t*>(src);
    auto* d = static_cast<uint8_t*>(dst);
    for (int64_t e = 0; e < n_exp; ++e) {
        std::memcpy(d + (size_t)e * dst_stride, s + (size_t)e * src_stride + row_off, dst_stride);
    }
}

// For down_exps: input-column slice (each expert [512, n_embd] -> [256, n_embd], exact 1 QK_K superblock!)
inline void slice_experts_cols(const void* src, void* dst, uint32_t ggml_type,
                               int64_t n_in_full, int64_t n_out, int64_t n_exp,
                               int64_t col_lo, int64_t col_n) {
    const size_t src_rb = quant_row_bytes(ggml_type, n_in_full);
    const size_t dst_rb = quant_row_bytes(ggml_type, col_n);
    const size_t src_stride = (size_t)n_out * src_rb;
    const size_t dst_stride = (size_t)n_out * dst_rb;
    const auto* s = static_cast<const uint8_t*>(src);
    auto* d = static_cast<uint8_t*>(dst);
    for (int64_t e = 0; e < n_exp; ++e) {
        slice_cols_contig(s + (size_t)e * src_stride, d + (size_t)e * dst_stride,
                          ggml_type, n_in_full, n_out, col_lo, col_n);
    }
}

} // namespace shale::tp2
