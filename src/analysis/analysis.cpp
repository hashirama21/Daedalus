// daedalus/analysis/shape_inference.cpp

#include "daedalus/analysis/shape_inference.hpp"
#include "daedalus/core/logger.hpp"

namespace daedalus::analysis {

ShapeInferenceEngine::ShapeInferenceEngine() {
    // Register elementwise ops
    for (auto op : {
            graph::OpCode::Add, graph::OpCode::Sub, graph::OpCode::Mul,
            graph::OpCode::Div, graph::OpCode::Relu, graph::OpCode::Relu6,
            graph::OpCode::LeakyRelu, graph::OpCode::Sigmoid, graph::OpCode::Tanh,
            graph::OpCode::Gelu, graph::OpCode::Silu, graph::OpCode::Abs,
            graph::OpCode::Sqrt, graph::OpCode::Exp, graph::OpCode::Log,
            graph::OpCode::Neg, graph::OpCode::HardSwish,
            graph::OpCode::BatchNorm, graph::OpCode::LayerNorm,
            graph::OpCode::GroupNorm, graph::OpCode::InstanceNorm}) {
        fns_[op] = elementwise_shape();
    }
    fns_[graph::OpCode::MatMul] = matmul_shape();
    fns_[graph::OpCode::Reshape] = reshape_shape();
}

core::Result<std::vector<core::Shape>>
ShapeInferenceEngine::infer_node(const graph::Node& node,
                                  const std::vector<core::Shape>& input_shapes)
{
    auto it = fns_.find(node.op());
    if (it == fns_.end()) {
        DAEDALUS_LOG_DEBUG("[ShapeInference] No rule for op {}", to_string(node.op()));
        return core::Status::unimplemented("No shape rule for: " + std::string(to_string(node.op())));
    }
    return it->second(node, input_shapes);
}

core::Status ShapeInferenceEngine::infer(graph::Graph& graph) {
    DAEDALUS_LOG_INFO("[ShapeInference] Running on graph '{}'", graph.name());
    auto topo_r = graph.topological_order();
    if (!topo_r.is_ok()) {
        DAEDALUS_LOG_WARN("[ShapeInference] {}", topo_r.status().message());
        return core::Status::make_ok();  // non-fatal: skip inference on cyclic sub-graphs
    }
    auto& topo = topo_r.value();

    for (auto* node : topo) {
        if (node->is_dead()) continue;

        std::vector<core::Shape> in_shapes;
        in_shapes.reserve(node->inputs().size());
        for (auto* v : node->inputs()) in_shapes.push_back(v->shape());

        auto result = infer_node(*node, in_shapes);
        if (!result.is_ok()) {
            DAEDALUS_LOG_DEBUG("[ShapeInference] Node {}'{}': {}", node->id(),
                to_string(node->op()), result.status().message());
            continue;  // non-fatal: leave shape as-is
        }

        const auto& out_shapes = result.value();
        for (std::size_t i = 0; i < out_shapes.size() && i < node->outputs().size(); ++i) {
            node->output(i)->type().shape = out_shapes[i];
        }
    }
    return core::Status::make_ok();
}

} // namespace daedalus::analysis
