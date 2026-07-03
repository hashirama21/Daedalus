// daedalus/analysis/shape_inference.cpp

#include "daedalus/analysis/shape_inference.hpp"
#include "daedalus/core/logger.hpp"

namespace daedalus::analysis {

ShapeInferenceEngine::ShapeInferenceEngine() {
    for (auto op : {graph::OpCode::Add, graph::OpCode::Sub, graph::OpCode::Mul,
                    graph::OpCode::Div, graph::OpCode::Pow}) {
        fns_[op] = broadcast_binary_shape();
    }
    for (auto op : {
            graph::OpCode::Relu, graph::OpCode::Relu6, graph::OpCode::Prelu,
            graph::OpCode::LeakyRelu, graph::OpCode::Sigmoid, graph::OpCode::Tanh,
            graph::OpCode::Gelu, graph::OpCode::Silu, graph::OpCode::Abs,
            graph::OpCode::Sqrt, graph::OpCode::Exp, graph::OpCode::Log,
            graph::OpCode::Neg, graph::OpCode::HardSwish,
            graph::OpCode::BatchNorm, graph::OpCode::LayerNorm,
            graph::OpCode::GroupNorm, graph::OpCode::InstanceNorm}) {
        fns_[op] = elementwise_shape();
    }
    fns_[graph::OpCode::MatMul]    = matmul_shape();
    fns_[graph::OpCode::Reshape]   = reshape_shape();
    fns_[graph::OpCode::Transpose] = transpose_shape();
    fns_[graph::OpCode::Flatten]   = flatten_shape();
    fns_[graph::OpCode::Squeeze]   = squeeze_shape();
    fns_[graph::OpCode::Unsqueeze] = unsqueeze_shape();
    fns_[graph::OpCode::Concat]    = concat_shape();
    fns_[graph::OpCode::Identity]  = elementwise_shape();
    fns_[graph::OpCode::Slice]     = slice_shape();
    fns_[graph::OpCode::Pad]       = pad_shape();
    fns_[graph::OpCode::Gather]    = gather_shape();
    fns_[graph::OpCode::Split]     = split_shape();
    fns_[graph::OpCode::Conv]            = conv_shape();
    fns_[graph::OpCode::FusedConvBnRelu] = conv_shape();
    fns_[graph::OpCode::ConvTranspose]   = conv_transpose_shape();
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
    DAEDALUS_ASSIGN_OR_RETURN(topo, graph.topological_order());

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
