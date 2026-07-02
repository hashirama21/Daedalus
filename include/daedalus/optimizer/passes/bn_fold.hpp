#pragma once
// daedalus/optimizer/passes/bn_fold.hpp
// Folds BatchNorm into the preceding Conv:
//   W_fused[k] = W[k] * gamma[k] / sqrt(var[k] + eps)
//   b_fused[k] = beta[k] - mean[k] * gamma[k] / sqrt(var[k] + eps)
// The Conv node keeps the BN parameters as extra inputs
// (x, w, [b], scale, bias, mean, var) plus attrs has_folded_bn/bn_epsilon;
// the weight absorption itself must be applied by a kernel at prepare() time.
// Opt-in pass: the CPU Conv kernel does not apply the fold yet, so it is
// NOT part of the default session pipeline.

#include "daedalus/optimizer/pass.hpp"
#include "daedalus/core/logger.hpp"

namespace daedalus::optimizer::passes {

class BatchNormFoldPass final : public Pass {
public:
    BatchNormFoldPass() : Pass("BatchNormFold", PassKind::Fuse) {}

    [[nodiscard]] core::Result<PassResult> run(graph::Graph& graph) override {
        PassResult result;
        DAEDALUS_ASSIGN_OR_RETURN(topo, graph.topological_order());

        for (auto* node : topo) {
            if (node->is_dead()) continue;
            if (node->op() != graph::OpCode::BatchNorm) continue;
            if (node->inputs().size() < 5) continue; // x, scale, bias, mean, var
            if (node->outputs().size() != 1) continue;
            if (node->has_attr("has_folded_bn")) continue;

            auto* x_val = node->input(0);
            auto* conv  = x_val->producer();
            if (!conv || conv->is_dead() || conv->op() != graph::OpCode::Conv) continue;
            if (conv->outputs().size() != 1) continue;
            if (x_val->consumers().size() != 1 || x_val->is_graph_output()) continue;

            DAEDALUS_LOG_DEBUG("[BNFold] Folding BN {} into Conv {}", node->id(), conv->id());

            for (std::size_t i = 1; i < node->inputs().size(); ++i) {
                auto* param = node->input(i);
                param->remove_consumer(node);
                conv->add_input(param);
                param->add_consumer(conv);
            }
            if (node->has_attr("epsilon"))
                conv->set_attr("bn_epsilon", node->attr<float>("epsilon"));
            conv->set_attr("has_folded_bn", true);

            auto* bn_out = node->output(0);
            conv->outputs()[0] = bn_out;
            bn_out->set_producer(conv);
            x_val->set_producer(nullptr);
            x_val->remove_consumer(node);

            node->mark_dead();
            ++result.nodes_fused;
            result.changed = true;
        }
        return result;
    }
};

} // namespace daedalus::optimizer::passes
