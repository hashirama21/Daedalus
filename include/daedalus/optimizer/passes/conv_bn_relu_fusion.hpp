#pragma once

// daedalus/optimizer/passes/conv_bn_relu_fusion.hpp
// Fuses Conv → BatchNorm → Relu into FusedConvBnRelu.
// One memory pass instead of three — major latency saving for CNNs.
//
// Re-wiring: conv's output slot is replaced with relu_out, so downstream
// consumers of relu_out continue to work without modification.  The
// intermediate conv_out and bn_out become orphans and are removed by compact().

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
            if (conv->outputs().size() != 1) continue;

            auto* conv_out = conv->output(0);
            if (conv_out->consumers().size() != 1) continue;

            auto* bn = conv_out->consumers()[0];
            if (bn->op() != graph::OpCode::BatchNorm || bn->outputs().size() != 1) continue;

            auto* bn_out = bn->output(0);
            if (bn_out->consumers().size() != 1) continue;

            auto* relu = bn_out->consumers()[0];
            if (relu->op() != graph::OpCode::Relu) continue;

            DAEDALUS_LOG_DEBUG("[ConvBnReluFusion] Fusing Conv[{}]+BN[{}]+Relu[{}]",
                conv->id(), bn->id(), relu->id());

            // Re-wire: conv now produces relu_out directly.
            // conv_out and bn_out become orphans; compact() removes them.
            auto* relu_out = relu->output(0);
            conv->outputs()[0] = relu_out;
            relu_out->set_producer(conv);

            graph.replace_output(bn_out,  relu_out);  // in case bn_out was a graph output
            graph.replace_output(conv_out, relu_out); // in case conv_out was a graph output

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
