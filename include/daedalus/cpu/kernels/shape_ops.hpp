#pragma once

// daedalus/cpu/kernels/shape_ops.hpp
// Shape-manipulation kernels. Reshape/Flatten/Squeeze/Unsqueeze/Identity are
// flat copies (tensors are row-major contiguous); Transpose gathers through
// permuted strides with a tiled 2-D fast path; Concat copies chunks along
// one axis.

#include "daedalus/cpu/kernel.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <vector>

namespace daedalus::cpu::kernels {

inline constexpr std::size_t kMaxShapeOpRank = 8;

// - CopyKernel: same element count, different logical shape -

class CopyKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::Copy"; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.empty() || ctx.outputs.empty())
            return core::Status::invalid_argument("Copy: need 1 input, 1 output");
        if (!ctx.node || ctx.node->inputs().empty() || ctx.node->outputs().empty())
            return core::Status::invalid_argument("Copy: node arity mismatch");

        auto ne_in  = ctx.node->input(0)->shape().num_elements();
        auto ne_out = ctx.node->output(0)->shape().num_elements();
        if (!ne_in || !ne_out)
            return core::Status::shape_error("Copy: dynamic shape at runtime");
        if (*ne_in != *ne_out)
            return core::Status::shape_error(
                "Copy: element count mismatch: " +
                ctx.node->input(0)->shape().to_string() + " vs " +
                ctx.node->output(0)->shape().to_string());

        const std::size_t elem = core::size_of(ctx.node->output(0)->dtype());
        if (elem == 0)
            return core::Status::invalid_argument("Copy: unknown output dtype");
        if (ctx.outputs[0] != ctx.inputs[0])
            std::memmove(ctx.outputs[0], ctx.inputs[0], *ne_out * elem);
        return core::Status::make_ok();
    }
};

// - TransposeKernel -

class TransposeKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::Transpose"; }

    [[nodiscard]] core::Status prepare(const graph::Node& node) override {
        return build_plan(node);
    }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.empty() || ctx.outputs.empty())
            return core::Status::invalid_argument("Transpose: need 1 input, 1 output");
        if (!ctx.node || ctx.node->inputs().empty() || ctx.node->outputs().empty())
            return core::Status::invalid_argument("Transpose: node arity mismatch");
        if (dims_.empty())
            DAEDALUS_RETURN_IF_ERROR(build_plan(*ctx.node));

        const auto* in  = static_cast<const float*>(ctx.inputs[0]);
        auto*       out = static_cast<float*>(ctx.outputs[0]);

        if (fast2d_) {
            constexpr std::size_t kTile = 32;
            const std::size_t rows = rows_, cols = cols_;
            for (std::size_t r0 = 0; r0 < rows; r0 += kTile) {
                for (std::size_t c0 = 0; c0 < cols; c0 += kTile) {
                    const std::size_t r_end = std::min(r0 + kTile, rows);
                    const std::size_t c_end = std::min(c0 + kTile, cols);
                    for (std::size_t r = r0; r < r_end; ++r)
                        for (std::size_t c = c0; c < c_end; ++c)
                            out[c * rows + r] = in[r * cols + c];
                }
            }
            return core::Status::make_ok();
        }

        const std::size_t rank   = dims_.size();
        const std::size_t inner  = dims_[rank - 1];
        const std::size_t s_last = src_stride_[rank - 1];
        const std::size_t spans  = total_ / inner;

        std::array<std::size_t, kMaxShapeOpRank> counter{};
        std::size_t src = 0, dst = 0;
        for (std::size_t s = 0; s < spans; ++s) {
            for (std::size_t i = 0; i < inner; ++i)
                out[dst++] = in[src + i * s_last];
            for (std::size_t d = rank - 1; d-- > 0;) {
                ++counter[d];
                src += src_stride_[d];
                if (counter[d] < dims_[d]) break;
                src -= src_stride_[d] * dims_[d];
                counter[d] = 0;
            }
        }
        return core::Status::make_ok();
    }

private:
    [[nodiscard]] core::Status build_plan(const graph::Node& node) {
        if (node.inputs().empty() || node.outputs().empty())
            return core::Status::invalid_argument("Transpose: node arity mismatch");
        const auto& in  = node.input(0)->shape();
        const auto& out = node.output(0)->shape();
        if (!in.fully_static() || !out.fully_static())
            return core::Status::shape_error("Transpose: dynamic shape at runtime");
        const std::size_t rank = in.rank();
        if (rank == 0 || rank > kMaxShapeOpRank)
            return core::Status::shape_error("Transpose: unsupported rank");
        if (out.rank() != rank)
            return core::Status::shape_error("Transpose: input/output rank mismatch");

        std::vector<int64_t> perm;
        if (node.has_attr("perm")) {
            perm = node.attr<std::vector<int64_t>>("perm");
            if (perm.size() != rank)
                return core::Status::shape_error("Transpose: perm size != rank");
        } else {
            perm.resize(rank);
            for (std::size_t i = 0; i < rank; ++i)
                perm[i] = static_cast<int64_t>(rank - 1 - i);
        }

        std::vector<std::size_t> in_stride(rank);
        std::size_t running = 1;
        for (std::size_t i = rank; i-- > 0;) {
            in_stride[i] = running;
            running *= static_cast<std::size_t>(in[i]);
        }

        dims_.resize(rank);
        src_stride_.resize(rank);
        std::vector<bool> seen(rank, false);
        total_ = 1;
        for (std::size_t i = 0; i < rank; ++i) {
            int64_t p = perm[i];
            if (p < 0) p += static_cast<int64_t>(rank);
            if (p < 0 || p >= static_cast<int64_t>(rank) || seen[static_cast<std::size_t>(p)])
                return core::Status::shape_error("Transpose: invalid perm");
            seen[static_cast<std::size_t>(p)] = true;
            const auto pi = static_cast<std::size_t>(p);
            if (out[i] != in[pi])
                return core::Status::shape_error(
                    "Transpose: output shape " + out.to_string() +
                    " does not match perm of " + in.to_string());
            dims_[i]       = static_cast<std::size_t>(out[i]);
            src_stride_[i] = in_stride[pi];
            total_ *= dims_[i];
        }

        fast2d_ = rank == 2 && src_stride_[0] == 1;
        if (fast2d_) {
            rows_ = static_cast<std::size_t>(in[0]);
            cols_ = static_cast<std::size_t>(in[1]);
        }
        return core::Status::make_ok();
    }

    std::vector<std::size_t> dims_;
    std::vector<std::size_t> src_stride_;
    std::size_t total_ = 0;
    bool        fast2d_ = false;
    std::size_t rows_ = 0, cols_ = 0;
};

// - ConcatKernel -

class ConcatKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::Concat"; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.empty() || ctx.outputs.empty())
            return core::Status::invalid_argument("Concat: need >= 1 input, 1 output");
        const auto* node = ctx.node;
        if (!node || node->inputs().size() != ctx.inputs.size() || node->outputs().empty())
            return core::Status::invalid_argument("Concat: node arity mismatch");
        if (!node->has_attr("axis"))
            return core::Status::invalid_argument("Concat: missing 'axis' attribute");

        const auto& out_shape = node->output(0)->shape();
        if (!out_shape.fully_static())
            return core::Status::shape_error("Concat: dynamic shape at runtime");
        const auto rank = static_cast<int64_t>(out_shape.rank());
        int64_t axis = node->attr<int64_t>("axis");
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank)
            return core::Status::shape_error("Concat: axis out of range");
        const auto ax = static_cast<std::size_t>(axis);

        std::size_t outer = 1, inner = 1;
        for (std::size_t d = 0; d < ax; ++d)
            outer *= static_cast<std::size_t>(out_shape[d]);
        for (std::size_t d = ax + 1; d < out_shape.rank(); ++d)
            inner *= static_cast<std::size_t>(out_shape[d]);

        const std::size_t elem = core::size_of(node->output(0)->dtype());
        if (elem == 0)
            return core::Status::invalid_argument("Concat: unknown output dtype");

        int64_t axis_sum = 0;
        for (std::size_t k = 0; k < ctx.inputs.size(); ++k) {
            const auto& s = node->input(k)->shape();
            if (!s.fully_static() || static_cast<int64_t>(s.rank()) != rank)
                return core::Status::shape_error("Concat: bad input shape " + s.to_string());
            for (std::size_t d = 0; d < s.rank(); ++d)
                if (d != ax && s[d] != out_shape[d])
                    return core::Status::shape_error(
                        "Concat: input shape " + s.to_string() +
                        " differs from output outside axis");
            axis_sum += s[ax];
        }
        if (axis_sum != out_shape[ax])
            return core::Status::shape_error("Concat: axis dims do not sum to output");

        const std::size_t out_chunk = static_cast<std::size_t>(out_shape[ax]) * inner * elem;
        auto* dst = static_cast<std::byte*>(ctx.outputs[0]);

        std::size_t dst_off = 0;
        for (std::size_t k = 0; k < ctx.inputs.size(); ++k) {
            const auto in_axis  = static_cast<std::size_t>(node->input(k)->shape()[ax]);
            const std::size_t in_chunk = in_axis * inner * elem;
            const auto* src = static_cast<const std::byte*>(ctx.inputs[k]);
            for (std::size_t o = 0; o < outer; ++o)
                std::memcpy(dst + o * out_chunk + dst_off, src + o * in_chunk, in_chunk);
            dst_off += in_chunk;
        }
        return core::Status::make_ok();
    }
};

// - SliceKernel: strided gather with per-axis start/step -

class SliceKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::Slice"; }

    [[nodiscard]] core::Status prepare(const graph::Node& node) override {
        return build_plan(node);
    }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.empty() || ctx.outputs.empty())
            return core::Status::invalid_argument("Slice: need 1 input, 1 output");
        if (!ctx.node || ctx.node->inputs().empty() || ctx.node->outputs().empty())
            return core::Status::invalid_argument("Slice: node arity mismatch");
        if (dims_.empty())
            DAEDALUS_RETURN_IF_ERROR(build_plan(*ctx.node));
        if (total_ == 0) return core::Status::make_ok();

        const auto* in  = static_cast<const float*>(ctx.inputs[0]);
        auto*       out = static_cast<float*>(ctx.outputs[0]);

        const std::size_t rank   = dims_.size();
        const std::size_t inner  = dims_[rank - 1];
        const std::size_t i_step = step_stride_[rank - 1];
        const std::size_t spans  = total_ / inner;

        std::array<std::size_t, kMaxShapeOpRank> counter{};
        std::size_t src = base_, dst = 0;
        for (std::size_t s = 0; s < spans; ++s) {
            for (std::size_t i = 0; i < inner; ++i)
                out[dst++] = in[src + i * i_step];
            for (std::size_t d = rank - 1; d-- > 0;) {
                ++counter[d];
                src += step_stride_[d];
                if (counter[d] < dims_[d]) break;
                src -= step_stride_[d] * dims_[d];
                counter[d] = 0;
            }
        }
        return core::Status::make_ok();
    }

private:
    [[nodiscard]] core::Status build_plan(const graph::Node& node) {
        const auto& in  = node.input(0)->shape();
        const auto& out = node.output(0)->shape();
        if (!in.fully_static() || !out.fully_static())
            return core::Status::shape_error("Slice: dynamic shape at runtime");
        const std::size_t rank = in.rank();
        if (rank == 0 || rank > kMaxShapeOpRank || out.rank() != rank)
            return core::Status::shape_error("Slice: unsupported rank");

        auto starts = graph::int_list_attr_or_input(node, "starts", 1);
        auto ends   = graph::int_list_attr_or_input(node, "ends",   2);
        if (!starts || !ends || starts->size() != ends->size())
            return core::Status::invalid_argument("Slice: missing starts/ends");
        auto axes  = graph::int_list_attr_or_input(node, "axes",  3);
        auto steps = graph::int_list_attr_or_input(node, "steps", 4);

        std::vector<int64_t> start(rank, 0), step(rank, 1);
        for (std::size_t i = 0; i < starts->size(); ++i) {
            int64_t axis = axes ? (*axes)[i] : static_cast<int64_t>(i);
            if (axis < 0) axis += static_cast<int64_t>(rank);
            if (axis < 0 || axis >= static_cast<int64_t>(rank))
                return core::Status::shape_error("Slice: axis out of range");
            const auto a = static_cast<std::size_t>(axis);
            const int64_t dim = in[a];
            const int64_t st  = steps ? (*steps)[i] : 1;
            if (st <= 0)
                return core::Status::unimplemented("Slice: non-positive steps not supported");
            int64_t s = (*starts)[i];
            if (s < 0) s += dim;
            start[a] = std::clamp<int64_t>(s, 0, dim);
            step[a]  = st;
        }

        std::vector<std::size_t> in_stride(rank);
        std::size_t running = 1;
        for (std::size_t d = rank; d-- > 0;) {
            in_stride[d] = running;
            running *= static_cast<std::size_t>(in[d]);
        }

        dims_.resize(rank);
        step_stride_.resize(rank);
        base_  = 0;
        total_ = 1;
        for (std::size_t d = 0; d < rank; ++d) {
            dims_[d] = static_cast<std::size_t>(out[d]);
            step_stride_[d] = static_cast<std::size_t>(step[d]) * in_stride[d];
            base_ += static_cast<std::size_t>(start[d]) * in_stride[d];
            total_ *= dims_[d];
        }
        return core::Status::make_ok();
    }

    std::vector<std::size_t> dims_;
    std::vector<std::size_t> step_stride_;
    std::size_t base_  = 0;
    std::size_t total_ = 0;
};

// - PadKernel (constant mode): fill with value, then copy the input block -

class PadKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::Pad"; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.empty() || ctx.outputs.empty())
            return core::Status::invalid_argument("Pad: need 1 input, 1 output");
        const auto* node = ctx.node;
        if (!node || node->inputs().empty() || node->outputs().empty())
            return core::Status::invalid_argument("Pad: node arity mismatch");
        if (node->has_attr("mode") && node->attr<std::string>("mode") != "constant")
            return core::Status::unimplemented("Pad: only 'constant' mode is supported");

        const auto& in  = node->input(0)->shape();
        const auto& out = node->output(0)->shape();
        if (!in.fully_static() || !out.fully_static())
            return core::Status::shape_error("Pad: dynamic shape at runtime");
        const std::size_t rank = in.rank();
        if (rank == 0 || rank > kMaxShapeOpRank || out.rank() != rank)
            return core::Status::shape_error("Pad: unsupported rank");

        auto pads = graph::int_list_attr_or_input(*node, "pads", 1);
        if (!pads || pads->size() != 2 * rank)
            return core::Status::invalid_argument("Pad: 'pads' must hold 2*rank values");
        for (std::size_t d = 0; d < rank; ++d) {
            if ((*pads)[d] < 0 || (*pads)[rank + d] < 0)
                return core::Status::unimplemented("Pad: negative pads not supported");
            if (out[d] != in[d] + (*pads)[d] + (*pads)[rank + d])
                return core::Status::shape_error("Pad: output shape does not match pads");
        }

        const float value =
            node->has_attr("value") ? node->attr<float>("value") : 0.0f;
        const auto* src = static_cast<const float*>(ctx.inputs[0]);
        auto*       dst = static_cast<float*>(ctx.outputs[0]);

        auto ne_out = out.num_elements();
        auto ne_in  = in.num_elements();
        std::fill_n(dst, *ne_out, value);
        if (*ne_in == 0) return core::Status::make_ok();

        std::vector<std::size_t> out_stride(rank);
        std::size_t running = 1;
        for (std::size_t d = rank; d-- > 0;) {
            out_stride[d] = running;
            running *= static_cast<std::size_t>(out[d]);
        }

        const std::size_t inner = static_cast<std::size_t>(in[rank - 1]);
        const std::size_t spans = *ne_in / inner;
        std::size_t dst_base = 0;
        for (std::size_t d = 0; d < rank; ++d)
            dst_base += static_cast<std::size_t>((*pads)[d]) * out_stride[d];

        std::array<std::size_t, kMaxShapeOpRank> counter{};
        std::size_t src_off = 0, dst_off = dst_base;
        for (std::size_t s = 0; s < spans; ++s) {
            std::memcpy(dst + dst_off, src + src_off, inner * sizeof(float));
            src_off += inner;
            for (std::size_t d = rank - 1; d-- > 0;) {
                ++counter[d];
                dst_off += out_stride[d];
                if (counter[d] < static_cast<std::size_t>(in[d])) break;
                dst_off -= out_stride[d] * static_cast<std::size_t>(in[d]);
                counter[d] = 0;
            }
        }
        return core::Status::make_ok();
    }
};

// - GatherKernel: slab copies indexed along one axis (int64 indices) -

class GatherKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::Gather"; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.size() < 2 || ctx.outputs.empty())
            return core::Status::invalid_argument("Gather: need data + indices, 1 output");
        const auto* node = ctx.node;
        if (!node || node->inputs().size() < 2 || node->outputs().empty())
            return core::Status::invalid_argument("Gather: node arity mismatch");

        const auto& data = node->input(0)->shape();
        const auto& idx  = node->input(1)->shape();
        if (!data.fully_static() || !idx.fully_static())
            return core::Status::shape_error("Gather: dynamic shape at runtime");
        if (node->input(1)->dtype() != core::DataType::Int64)
            return core::Status::unimplemented("Gather: only int64 indices are supported");

        const auto rank = static_cast<int64_t>(data.rank());
        int64_t axis = node->has_attr("axis") ? node->attr<int64_t>("axis") : 0;
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank)
            return core::Status::shape_error("Gather: axis out of range");
        const auto a = static_cast<std::size_t>(axis);

        std::size_t outer = 1, slab = 1;
        for (std::size_t d = 0; d < a; ++d)
            outer *= static_cast<std::size_t>(data[d]);
        for (std::size_t d = a + 1; d < data.rank(); ++d)
            slab *= static_cast<std::size_t>(data[d]);
        const auto D = static_cast<int64_t>(data[a]);
        const std::size_t K = *idx.num_elements();

        const auto* src = static_cast<const float*>(ctx.inputs[0]);
        const auto* ind = static_cast<const int64_t*>(ctx.inputs[1]);
        auto*       dst = static_cast<float*>(ctx.outputs[0]);

        for (std::size_t o = 0; o < outer; ++o) {
            for (std::size_t k = 0; k < K; ++k) {
                int64_t i = ind[k];
                if (i < 0) i += D;
                if (i < 0 || i >= D)
                    return core::Status::invalid_argument(
                        "Gather: index " + std::to_string(ind[k]) + " out of range [0, " +
                        std::to_string(D) + ")");
                std::memcpy(dst + (o * K + k) * slab,
                            src + (o * static_cast<std::size_t>(D) +
                                   static_cast<std::size_t>(i)) * slab,
                            slab * sizeof(float));
            }
        }
        return core::Status::make_ok();
    }
};

// - SplitKernel: inverse of Concat, one output per part -

class SplitKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::Split"; }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.empty() || ctx.outputs.empty())
            return core::Status::invalid_argument("Split: need 1 input, >= 1 output");
        const auto* node = ctx.node;
        if (!node || node->inputs().empty() ||
            node->outputs().size() != ctx.outputs.size())
            return core::Status::invalid_argument("Split: node arity mismatch");

        const auto& in = node->input(0)->shape();
        if (!in.fully_static())
            return core::Status::shape_error("Split: dynamic shape at runtime");
        const auto rank = static_cast<int64_t>(in.rank());
        int64_t axis = node->has_attr("axis") ? node->attr<int64_t>("axis") : 0;
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank)
            return core::Status::shape_error("Split: axis out of range");
        const auto a = static_cast<std::size_t>(axis);

        std::size_t outer = 1, inner = 1;
        for (std::size_t d = 0; d < a; ++d)
            outer *= static_cast<std::size_t>(in[d]);
        for (std::size_t d = a + 1; d < in.rank(); ++d)
            inner *= static_cast<std::size_t>(in[d]);

        const std::size_t in_chunk = static_cast<std::size_t>(in[a]) * inner;
        const auto* src = static_cast<const float*>(ctx.inputs[0]);

        int64_t axis_sum = 0;
        std::size_t src_off = 0;
        for (std::size_t k = 0; k < ctx.outputs.size(); ++k) {
            const auto& os = node->output(k)->shape();
            if (!os.fully_static() || static_cast<int64_t>(os.rank()) != rank)
                return core::Status::shape_error("Split: bad output shape " + os.to_string());
            for (std::size_t d = 0; d < os.rank(); ++d)
                if (d != a && os[d] != in[d])
                    return core::Status::shape_error(
                        "Split: output shape differs from input outside axis");
            const auto part = static_cast<std::size_t>(os[a]);
            axis_sum += os[a];

            auto* dst = static_cast<float*>(ctx.outputs[k]);
            const std::size_t out_chunk = part * inner;
            for (std::size_t o = 0; o < outer; ++o)
                std::memcpy(dst + o * out_chunk,
                            src + o * in_chunk + src_off,
                            out_chunk * sizeof(float));
            src_off += out_chunk;
        }
        if (axis_sum != in[a])
            return core::Status::shape_error("Split: output axis dims do not sum to input");
        return core::Status::make_ok();
    }
};

} // namespace daedalus::cpu::kernels
