#pragma once

// daedalus/graph/operator.hpp
// Operator codes and the Attribute variant used by Node.

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace daedalus::graph {

// - OpCode -

enum class OpCode : uint16_t {
    // - Tensor ops -
    Unknown      = 0,
    Input        = 1,
    Output       = 2,
    Constant     = 3,
    Identity     = 4,

    // - Arithmetic -
    Add          = 10,
    Sub          = 11,
    Mul          = 12,
    Div          = 13,
    Pow          = 14,
    Neg          = 15,
    Abs          = 16,
    Sqrt         = 17,
    Exp          = 18,
    Log          = 19,

    // - Matrix / linear -
    MatMul       = 30,
    Gemm         = 31,
    Conv         = 32,
    ConvTranspose= 33,
    DepthwiseConv= 34,

    // - Normalisation -
    BatchNorm    = 40,
    LayerNorm    = 41,
    GroupNorm    = 42,
    InstanceNorm = 43,

    // - Activations -
    Relu         = 50,
    Relu6        = 51,
    LeakyRelu    = 52,
    Prelu        = 53,
    Sigmoid      = 54,
    Tanh         = 55,
    Gelu         = 56,
    Silu         = 57,
    HardSwish    = 58,
    Softmax      = 59,
    LogSoftmax   = 60,

    // - Reduction -
    ReduceSum    = 70,
    ReduceMean   = 71,
    ReduceMax    = 72,
    ReduceMin    = 73,
    ReduceProd   = 74,

    // - Pooling -
    MaxPool      = 80,
    AvgPool      = 81,
    GlobalAvgPool= 82,
    GlobalMaxPool= 83,

    // - Shape manipulation -
    Reshape      = 90,
    Flatten      = 91,
    Transpose    = 92,
    Squeeze      = 93,
    Unsqueeze    = 94,
    Expand       = 95,
    Gather       = 96,
    Scatter      = 97,
    Slice        = 98,
    Concat       = 99,
    Split        = 100,
    Pad          = 101,
    Tile         = 102,

    // - Attention -
    Attention    = 110,
    MultiHeadAttn= 111,

    // - Fused ops (created by the optimizer) -
    FusedConvBnRelu  = 200,
    FusedLinearGelu  = 201,
    FusedAttention   = 202,
    FusedLayerNorm   = 203,

    // - Control flow -
    If           = 300,
    Loop         = 301,
    Scan         = 302,
};

[[nodiscard]] constexpr std::string_view to_string(OpCode op) noexcept {
    switch (op) {
        case OpCode::Input:        return "Input";
        case OpCode::Output:       return "Output";
        case OpCode::Constant:     return "Constant";
        case OpCode::Add:          return "Add";
        case OpCode::Sub:          return "Sub";
        case OpCode::Mul:          return "Mul";
        case OpCode::Div:          return "Div";
        case OpCode::MatMul:       return "MatMul";
        case OpCode::Gemm:         return "Gemm";
        case OpCode::Conv:         return "Conv";
        case OpCode::BatchNorm:    return "BatchNorm";
        case OpCode::LayerNorm:    return "LayerNorm";
        case OpCode::Relu:         return "Relu";
        case OpCode::Relu6:        return "Relu6";
        case OpCode::Sigmoid:      return "Sigmoid";
        case OpCode::Tanh:         return "Tanh";
        case OpCode::Gelu:         return "Gelu";
        case OpCode::Softmax:      return "Softmax";
        case OpCode::ReduceSum:    return "ReduceSum";
        case OpCode::ReduceMean:   return "ReduceMean";
        case OpCode::MaxPool:      return "MaxPool";
        case OpCode::AvgPool:      return "AvgPool";
        case OpCode::Reshape:      return "Reshape";
        case OpCode::Flatten:      return "Flatten";
        case OpCode::Transpose:    return "Transpose";
        case OpCode::Concat:       return "Concat";
        case OpCode::Slice:        return "Slice";
        case OpCode::Pad:          return "Pad";
        case OpCode::FusedConvBnRelu: return "FusedConvBnRelu";
        case OpCode::FusedLinearGelu: return "FusedLinearGelu";
        default:                   return "Unknown";
    }
}

// - Attribute -
// Each operator carries a dictionary of named attributes.

using AttributeValue = std::variant<
    int64_t,
    float,
    double,
    std::string,
    std::vector<int64_t>,
    std::vector<float>,
    bool
>;

class Attribute {
public:
    Attribute() = default;
    explicit Attribute(AttributeValue v) : value_(std::move(v)) {}

    template <typename T>
    [[nodiscard]] const T& get() const { return std::get<T>(value_); }

    template <typename T>
    [[nodiscard]] bool is() const noexcept { return std::holds_alternative<T>(value_); }

    [[nodiscard]] const AttributeValue& raw() const noexcept { return value_; }

private:
    AttributeValue value_;
};

using AttributeMap = std::unordered_map<std::string, Attribute>;

} // namespace daedalus::graph
