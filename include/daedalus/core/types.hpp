#pragma once

// daedalus/core/types.hpp
// Fundamental scalar types used throughout the engine.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace daedalus::core {

// - Scalar element types -

enum class DataType : uint8_t {
    Unknown  = 0,
    Float32  = 1,
    Float16  = 2,
    BFloat16 = 3,
    Float64  = 4,
    Int8     = 5,
    Int16    = 6,
    Int32    = 7,
    Int64    = 8,
    UInt8    = 9,
    UInt16   = 10,
    UInt32   = 11,
    UInt64   = 12,
    Bool     = 13,
    Complex64  = 14,
    Complex128 = 15,
};

[[nodiscard]] constexpr std::string_view to_string(DataType dt) noexcept {
    switch (dt) {
        case DataType::Float32:   return "float32";
        case DataType::Float16:   return "float16";
        case DataType::BFloat16:  return "bfloat16";
        case DataType::Float64:   return "float64";
        case DataType::Int8:      return "int8";
        case DataType::Int16:     return "int16";
        case DataType::Int32:     return "int32";
        case DataType::Int64:     return "int64";
        case DataType::UInt8:     return "uint8";
        case DataType::UInt16:    return "uint16";
        case DataType::UInt32:    return "uint32";
        case DataType::UInt64:    return "uint64";
        case DataType::Bool:      return "bool";
        case DataType::Complex64: return "complex64";
        case DataType::Complex128:return "complex128";
        default:                  return "unknown";
    }
}

[[nodiscard]] constexpr std::size_t size_of(DataType dt) noexcept {
    switch (dt) {
        case DataType::Float32:   return 4;
        case DataType::Float16:   return 2;
        case DataType::BFloat16:  return 2;
        case DataType::Float64:   return 8;
        case DataType::Int8:      return 1;
        case DataType::Int16:     return 2;
        case DataType::Int32:     return 4;
        case DataType::Int64:     return 8;
        case DataType::UInt8:     return 1;
        case DataType::UInt16:    return 2;
        case DataType::UInt32:    return 4;
        case DataType::UInt64:    return 8;
        case DataType::Bool:      return 1;
        case DataType::Complex64: return 8;
        case DataType::Complex128:return 16;
        default:                  return 0;
    }
}

// - Execution device -

enum class Device : uint8_t {
    CPU    = 0,
    CUDA   = 1,
    Vulkan = 2,
    Metal  = 3,
};

[[nodiscard]] constexpr std::string_view to_string(Device d) noexcept {
    switch (d) {
        case Device::CPU:    return "cpu";
        case Device::CUDA:   return "cuda";
        case Device::Vulkan: return "vulkan";
        case Device::Metal:  return "metal";
        default:             return "unknown";
    }
}

// - Tensor memory layout -

enum class Layout : uint8_t {
    Unknown = 0,
    NCHW    = 1,
    NHWC    = 2,
    NCHWc   = 3,   // blocked / packed
    Scalar  = 4,
    Linear  = 5,
};

[[nodiscard]] constexpr std::string_view to_string(Layout l) noexcept {
    switch (l) {
        case Layout::NCHW:   return "NCHW";
        case Layout::NHWC:   return "NHWC";
        case Layout::NCHWc:  return "NCHWc";
        case Layout::Scalar: return "scalar";
        case Layout::Linear: return "linear";
        default:             return "unknown";
    }
}

} // namespace daedalus::core
