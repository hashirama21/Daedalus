#pragma once

// daedalus/analysis/shape_inference.hpp
// Propagates tensor shapes through the graph without executing any computation.
// Supports both fully static and symbolic (dynamic) shapes.
//
// Each operator has a registered ShapeInferFn that computes output shapes
// from input shapes + attributes.

#include "daedalus/core/shape.hpp"
#include "daedalus/core/status.hpp"
#include "daedalus/graph/graph.hpp"
#include "daedalus/graph/operator.hpp"

#include <functional>
#include <unordered_map>

namespace daedalus::analysis {

// - ShapeInferFn -
// Returns the inferred output shapes for a node given its input shapes.

using ShapeInferFn = std::function<
    core::Result<std::vector<core::Shape>>(
        const graph::Node&,
        const std::vector<core::Shape>& input_shapes)>;

// - ShapeInferenceEngine -

class ShapeInferenceEngine {
public:
    ShapeInferenceEngine();  // registers built-in inference functions

    void register_fn(graph::OpCode op, ShapeInferFn fn) {
        fns_[op] = std::move(fn);
    }

    // Run shape inference over the entire graph in topological order.
    [[nodiscard]] core::Status infer(graph::Graph& graph);

    // Infer shapes for a single node.
    [[nodiscard]] core::Result<std::vector<core::Shape>>
    infer_node(const graph::Node& node, const std::vector<core::Shape>& input_shapes);

private:
    std::unordered_map<graph::OpCode, ShapeInferFn> fns_;
};

// - Built-in shape inference rules -

// Elementwise: output shape follows the first input.
inline ShapeInferFn elementwise_shape() {
    return [](const graph::Node&,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.empty()) return core::Status::shape_error("Elementwise op needs >= 1 input");
        return std::vector<core::Shape>{ins[0]};
    };
}

// Binary elementwise with multidirectional broadcasting (Add, Sub, Mul, Div).
inline ShapeInferFn broadcast_binary_shape() {
    return [](const graph::Node&,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.size() < 2) return core::Status::shape_error("Binary op needs 2 inputs");
        auto out = core::broadcast_shapes(ins[0], ins[1]);
        if (!out)
            return core::Status::shape_error(
                "Cannot broadcast " + ins[0].to_string() + " and " + ins[1].to_string());
        return std::vector<core::Shape>{std::move(*out)};
    };
}

// MatMul: [..., M, K] x [..., K, N] → [broadcast batch..., M, N]
inline ShapeInferFn matmul_shape() {
    return [](const graph::Node&,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.size() < 2) return core::Status::shape_error("MatMul needs 2 inputs");
        const auto& a = ins[0];
        const auto& b = ins[1];
        if (a.rank() < 2 || b.rank() < 2) return core::Status::shape_error("MatMul: rank < 2");

        const int64_t K  = a[a.rank() - 1];
        const int64_t Kb = b[b.rank() - 2];
        if (K != Kb && K != core::kDynamic && Kb != core::kDynamic)
            return core::Status::shape_error(
                "MatMul: inner dimensions do not match: " + a.to_string() +
                " x " + b.to_string());

        core::Shape a_batch(std::span(a.dims()).first(a.rank() - 2));
        core::Shape b_batch(std::span(b.dims()).first(b.rank() - 2));
        auto batch = core::broadcast_shapes(a_batch, b_batch);
        if (!batch)
            return core::Status::shape_error(
                "MatMul: batch dimensions do not broadcast: " + a.to_string() +
                " x " + b.to_string());

        std::vector<int64_t> dims = batch->dims();
        dims.push_back(a[a.rank() - 2]);
        dims.push_back(b[b.rank() - 1]);
        return std::vector<core::Shape>{core::Shape(std::move(dims))};
    };
}

// Reshape: output shape from attribute "shape"
inline ShapeInferFn reshape_shape() {
    return [](const graph::Node& node,
              const std::vector<core::Shape>&) -> core::Result<std::vector<core::Shape>> {
        if (!node.has_attr("shape"))
            return core::Status::shape_error("Reshape: missing 'shape' attribute");
        auto dims = node.attr<std::vector<int64_t>>("shape");
        return std::vector<core::Shape>{core::Shape(dims)};
    };
}

} // namespace daedalus::analysis
