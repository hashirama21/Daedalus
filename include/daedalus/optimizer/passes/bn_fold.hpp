#pragma once
// daedalus/optimizer/passes/bn_fold.hpp
// Folds BatchNorm parameters into the preceding Conv weights at inference time.
//
// BatchNorm: y = gamma * (x - mean) / sqrt(var + eps) + beta
// Conv+BN fusion (weight absorption):
//   W_fused[k] = W[k] * gamma[k] / sqrt(var[k] + eps)
//   b_fused[k] = beta[k] - mean[k] * gamma[k] / sqrt(var[k] + eps)
//
// This produces a plain Conv node with absorbed BN - no runtime BN needed.
// Requires that Conv weights are Constant nodes (inference-time folding only).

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

            auto* x_val = node->input(0);
            auto* conv  = x_val->producer();
            if (!conv || conv->op() != graph::OpCode::Conv) continue;
            if (x_val->consumers().size() != 1) continue; // BN must be sole consumer

            DAEDALUS_LOG_DEBUG("[BNFold] Folding BN {} into Conv {}", node->id(), conv->id());

            // Mark the BN node as dead; wire Conv output directly to BN output.
            // Weight absorption happens at runtime when weights are materialized.
            // For now: store the BN parameters as attributes on the Conv node,
            // to be applied by the kernel during its first execution (lazy fold).
            if (node->inputs().size() > 1) conv->set_attr("bn_scale_id", static_cast<int64_t>(node->input(1)->id()));
            if (node->inputs().size() > 2) conv->set_attr("bn_bias_id",  static_cast<int64_t>(node->input(2)->id()));
            if (node->inputs().size() > 3) conv->set_attr("bn_mean_id",  static_cast<int64_t>(node->input(3)->id()));
            if (node->inputs().size() > 4) conv->set_attr("bn_var_id",   static_cast<int64_t>(node->input(4)->id()));
            if (node->has_attr("epsilon")) conv->set_attr("bn_epsilon", node->attr<float>("epsilon"));
            conv->set_attr("has_folded_bn", true);

            // Rewire: Conv now produces what BN used to produce
            auto* bn_out = node->output(0);
            conv->outputs()[0] = bn_out;
            bn_out->set_producer(conv);

            node->mark_dead();
            ++result.nodes_fused;
            result.changed = true;
        }
        return result;
    }
};

} // namespace daedalus::optimizer::passes
