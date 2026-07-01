#pragma once
// daedalus/optimizer/passes/algebraic_simplification.hpp
// Simplifies algebraic identities:
//   Transpose(Transpose(x)) -> x
//   x + 0 -> x  (when 0 is a known constant scalar)
//   x * 1 -> x  (when 1 is a known constant scalar)

#include "daedalus/optimizer/pass.hpp"
#include "daedalus/core/logger.hpp"

namespace daedalus::optimizer::passes {

class AlgebraicSimplificationPass final : public Pass {
public:
    AlgebraicSimplificationPass() : Pass("AlgebraicSimplification", PassKind::Simplify) {}

    [[nodiscard]] core::Result<PassResult> run(graph::Graph& graph) override {
        PassResult result;

        DAEDALUS_ASSIGN_OR_RETURN(topo, graph.topological_order());
        for (auto* node : topo) {
            if (node->is_dead()) continue;

            // --- Transpose(Transpose(x)) -> x --------------------------------
            if (node->op() == graph::OpCode::Transpose) {
                if (node->inputs().size() == 1 && node->outputs().size() == 1) {
                    auto* inp = node->input(0);
                    auto* prod = inp->producer();
                    if (prod && prod->op() == graph::OpCode::Transpose &&
                        !prod->is_dead() &&
                        inp->consumers().size() == 1) {

                        // Check perm attributes cancel out
                        bool can_fold = !node->has_attr("perm") && !prod->has_attr("perm");
                        if (!can_fold && node->has_attr("perm") && prod->has_attr("perm")) {
                            auto p1 = prod->attr<std::vector<int64_t>>("perm");
                            auto p2 = node->attr<std::vector<int64_t>>("perm");
                            if (p1.size() == p2.size()) {
                                bool identity = true;
                                for (std::size_t i = 0; i < p1.size(); ++i)
                                    if (p1[p2[i]] != static_cast<int64_t>(i)) { identity = false; break; }
                                can_fold = identity;
                            }
                        }

                        if (can_fold) {
                            DAEDALUS_LOG_DEBUG("[AlgebraicSimplification] Transpose-Transpose pair {},{}", prod->id(), node->id());
                            graph.replace_all_uses(node->output(0), prod->input(0));
                            node->mark_dead();
                            prod->mark_dead();
                            result.nodes_removed += 2;
                            result.changed = true;
                            continue;
                        }
                    }
                }
            }

            // --- Identity elimination: x + 0 -> x, x * 1 -> x ---------------
            if ((node->op() == graph::OpCode::Add || node->op() == graph::OpCode::Mul) &&
                node->inputs().size() == 2 && node->outputs().size() == 1) {

                for (std::size_t side : {0u, 1u}) {
                    auto* const_val = node->input(side);
                    auto* other_val = node->input(1 - side);
                    auto* const_prod = const_val->producer();
                    if (!const_prod || const_prod->op() != graph::OpCode::Constant) continue;
                    if (!const_prod->has_attr("scalar_f32")) continue;

                    float scalar = const_prod->attr<float>("scalar_f32");
                    bool is_identity =
                        (node->op() == graph::OpCode::Add && scalar == 0.0f) ||
                        (node->op() == graph::OpCode::Mul && scalar == 1.0f);

                    if (is_identity) {
                        DAEDALUS_LOG_DEBUG("[AlgebraicSimplification] {}{} identity node {}",
                            to_string(node->op()), (node->op()==graph::OpCode::Add?"0":"1"), node->id());
                        graph.replace_all_uses(node->output(0), other_val);
                        node->mark_dead();
                        result.nodes_removed++;
                        result.changed = true;
                        break;
                    }
                }
            }
        }
        return result;
    }
};

} // namespace daedalus::optimizer::passes
