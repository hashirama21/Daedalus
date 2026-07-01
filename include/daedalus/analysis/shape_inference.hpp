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

// Elementwise: all inputs same shape → output same shape.
inline ShapeInferFn elementwise_shape() {
    return [](const graph::Node& node,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.empty()) return core::Status::shape_error("Elementwise op needs >= 1 input");
        return std::vector<core::Shape>{ins[0]};
    };
}

// Matmul: [M,K] x [K,N] → [M,N]
inline ShapeInferFn matmul_shape() {
    return [](const graph::Node&,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.size() < 2) return core::Status::shape_error("MatMul needs 2 inputs");
        auto& a = ins[0]; auto& b = ins[1];
        if (a.rank() < 2 || b.rank() < 2) return core::Status::shape_error("MatMul: rank < 2");
        core::Shape out({a[static_cast<int>(a.rank())-2], b[static_cast<int>(b.rank())-1]});
        return std::vector<core::Shape>{out};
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
