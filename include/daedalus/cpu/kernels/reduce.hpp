#pragma once
// daedalus/cpu/kernels/reduce.hpp
// ReduceSum, ReduceMean, ReduceMax, ReduceMin along a given axis.

#include "daedalus/cpu/kernel.hpp"
#include <algorithm>
#include <limits>
#include <numeric>
#include <cstring>

namespace daedalus::cpu::kernels {

enum class ReduceOp { Sum, Mean, Max, Min };

class ReduceKernel final : public IKernel {
public:
    explicit ReduceKernel(ReduceOp op, std::string_view nm) : op_(op), name_(nm) {}

    [[nodiscard]] std::string_view name() const noexcept override { return name_; }

    [[nodiscard]] core::Status prepare(const graph::Node& node) override {
        if (node.has_attr("axes")) {
            auto ax = node.attr<std::vector<int64_t>>("axes");
            if (!ax.empty()) axis_ = static_cast<int>(ax[0]);
        }
        keepdims_ = node.has_attr("keepdims") && node.attr<int64_t>("keepdims") != 0;
        return core::Status::make_ok();
    }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.empty() || ctx.outputs.empty())
            return core::Status::invalid_argument("Reduce: need 1 input 1 output");

        const float* in  = static_cast<const float*>(ctx.inputs[0]);
        float*       out = static_cast<float*>(ctx.outputs[0]);

        const auto& is = ctx.node->input(0)->shape();
        auto ne_in = is.num_elements();
        if (!ne_in) return core::Status::shape_error("Reduce: dynamic shape");

        if (is.rank() == 0 || axis_ < 0 || axis_ >= static_cast<int>(is.rank())) {
            // Reduce all elements
            return reduce_all(in, out, *ne_in);
        }

        int rank = static_cast<int>(is.rank());
        int ax   = axis_;
        int dim  = static_cast<int>(is[ax]);

        // outer = product of dims before axis, inner = product after
        int outer = 1, inner = 1;
        for (int i = 0; i < ax;   ++i) outer *= static_cast<int>(is[i]);
        for (int i = ax+1; i < rank; ++i) inner *= static_cast<int>(is[i]);

        for (int o = 0; o < outer; ++o)
            for (int i = 0; i < inner; ++i) {
                float acc = init_val();
                for (int d = 0; d < dim; ++d) {
                    float v = in[(o * dim + d) * inner + i];
                    acc = combine(acc, v);
                }
                if (op_ == ReduceOp::Mean) acc /= static_cast<float>(dim);
                out[o * inner + i] = acc;
            }
        return core::Status::make_ok();
    }

private:
    [[nodiscard]] float init_val() const noexcept {
        switch (op_) {
            case ReduceOp::Max: return -std::numeric_limits<float>::infinity();
            case ReduceOp::Min: return  std::numeric_limits<float>::infinity();
            default:            return 0.f;
        }
    }
    [[nodiscard]] float combine(float acc, float v) const noexcept {
        switch (op_) {
            case ReduceOp::Sum:
            case ReduceOp::Mean: return acc + v;
            case ReduceOp::Max:  return std::max(acc, v);
            case ReduceOp::Min:  return std::min(acc, v);
        }
        return acc;
    }
    [[nodiscard]] core::Status reduce_all(const float* in, float* out, std::size_t n) const {
        float acc = init_val();
        for (std::size_t i = 0; i < n; ++i) acc = combine(acc, in[i]);
        if (op_ == ReduceOp::Mean) acc /= static_cast<float>(n);
        out[0] = acc;
        return core::Status::make_ok();
    }

    ReduceOp    op_;
    std::string name_;
    int         axis_     = -1;
    bool        keepdims_ = false;
};

} // namespace daedalus::cpu::kernels
