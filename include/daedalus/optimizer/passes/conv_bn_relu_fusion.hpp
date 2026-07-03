#pragma once

// daedalus/optimizer/passes/conv_bn_relu_fusion.hpp
// Fuses Conv → BatchNorm → Relu into FusedConvBnRelu.
// The fused node keeps the BN parameters as extra inputs
// (x, w, [b], scale, bias, mean, var); the CPU Conv kernel applies the
// per-channel affine and the ReLU clamp in the same pass over the output.

#include "daedalus/optimizer/pass.hpp"
#include "daedalus/core/logger.hpp"

namespace daedalus::optimizer::passes {

class ConvBnReluFusionPass final : public Pass {
public:
    ConvBnReluFusionPass() : Pass("ConvBnReluFusion", PassKind::Fuse) {}

    [[nodiscard]] core::Result<PassResult> run(graph::Graph& graph) override {
        PassResult result;
        DAEDALUS_ASSIGN_OR_RETURN(topo, graph.topological_order());

        for (auto* conv : topo) {
            if (conv->is_dead() || conv->op() != graph::OpCode::Conv) continue;
            if (conv->has_attr("has_folded_bn")) continue;  // already carries BN params
            if (conv->outputs().size() != 1) continue;

            auto* conv_out = conv->output(0);
            if (conv_out->consumers().size() != 1 || conv_out->is_graph_output()) continue;

            auto* bn = conv_out->consumers()[0];
            if (bn->is_dead() || bn->op() != graph::OpCode::BatchNorm) continue;
            if (bn->outputs().size() != 1 || bn->inputs().size() < 5) continue;

            auto* bn_out = bn->output(0);
            if (bn_out->consumers().size() != 1 || bn_out->is_graph_output()) continue;

            auto* relu = bn_out->consumers()[0];
            if (relu->is_dead() || relu->op() != graph::OpCode::Relu) continue;
            if (relu->outputs().size() != 1) continue;

            DAEDALUS_LOG_DEBUG("[ConvBnReluFusion] Fusing Conv[{}]+BN[{}]+Relu[{}]",
                conv->id(), bn->id(), relu->id());

            auto* relu_out = relu->output(0);
            conv->outputs()[0] = relu_out;
            relu_out->set_producer(conv);
            conv_out->set_producer(nullptr);
            conv_out->remove_consumer(bn);
            bn_out->set_producer(nullptr);
            bn_out->remove_consumer(relu);

            for (std::size_t i = 1; i < bn->inputs().size(); ++i) {
                auto* param = bn->input(i);
                param->remove_consumer(bn);
                conv->add_input(param);
                param->add_consumer(conv);
            }
            if (bn->has_attr("epsilon"))
                conv->set_attr("bn_epsilon", bn->attr<float>("epsilon"));

            conv->set_op(graph::OpCode::FusedConvBnRelu);
            conv->set_name("FusedConvBnRelu_" + std::to_string(conv->id()));
            bn->mark_dead();
            relu->mark_dead();

            result.changed = true;
            result.nodes_removed += 2;
            ++result.nodes_fused;
        }
        return result;
    }
};

} // namespace daedalus::optimizer::passes
