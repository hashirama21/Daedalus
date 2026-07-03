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

// Elementwise: output shape follows the first input.
inline ShapeInferFn elementwise_shape() {
    return [](const graph::Node&,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.empty()) return core::Status::shape_error("Elementwise op needs >= 1 input");
        return std::vector<core::Shape>{ins[0]};
    };
}

// Binary elementwise with multidirectional broadcasting (Add, Sub, Mul, Div).
inline ShapeInferFn broadcast_binary_shape() {
    return [](const graph::Node&,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.size() < 2) return core::Status::shape_error("Binary op needs 2 inputs");
        auto out = core::broadcast_shapes(ins[0], ins[1]);
        if (!out)
            return core::Status::shape_error(
                "Cannot broadcast " + ins[0].to_string() + " and " + ins[1].to_string());
        return std::vector<core::Shape>{std::move(*out)};
    };
}

// MatMul: [..., M, K] x [..., K, N] → [broadcast batch..., M, N]
inline ShapeInferFn matmul_shape() {
    return [](const graph::Node&,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.size() < 2) return core::Status::shape_error("MatMul needs 2 inputs");
        const auto& a = ins[0];
        const auto& b = ins[1];
        if (a.rank() < 2 || b.rank() < 2) return core::Status::shape_error("MatMul: rank < 2");

        const int64_t K  = a[a.rank() - 1];
        const int64_t Kb = b[b.rank() - 2];
        if (K != Kb && K != core::kDynamic && Kb != core::kDynamic)
            return core::Status::shape_error(
                "MatMul: inner dimensions do not match: " + a.to_string() +
                " x " + b.to_string());

        core::Shape a_batch(std::span(a.dims()).first(a.rank() - 2));
        core::Shape b_batch(std::span(b.dims()).first(b.rank() - 2));
        auto batch = core::broadcast_shapes(a_batch, b_batch);
        if (!batch)
            return core::Status::shape_error(
                "MatMul: batch dimensions do not broadcast: " + a.to_string() +
                " x " + b.to_string());

        std::vector<int64_t> dims = batch->dims();
        dims.push_back(a[a.rank() - 2]);
        dims.push_back(b[b.rank() - 1]);
        return std::vector<core::Shape>{core::Shape(std::move(dims))};
    };
}

// Reshape: target from the "shape" attribute or the constant second input.
// ONNX semantics: 0 copies the input dimension, -1 is inferred from the
// remaining element count.
inline ShapeInferFn reshape_shape() {
    return [](const graph::Node& node,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        std::vector<int64_t> target;
        if (node.has_attr("shape")) {
            target = node.attr<std::vector<int64_t>>("shape");
        } else if (node.inputs().size() >= 2 && node.input(1)->has_constant_data() &&
                   node.input(1)->dtype() == core::DataType::Int64) {
            const auto* p = reinterpret_cast<const int64_t*>(node.input(1)->constant_data());
            target.assign(p, p + node.input(1)->constant_data_size() / sizeof(int64_t));
        } else {
            return core::Status::shape_error(
                "Reshape: missing 'shape' attribute or constant shape input");
        }
        if (ins.empty()) return core::Status::shape_error("Reshape: missing data input");
        const auto& in = ins[0];

        int64_t known    = 1;
        int64_t inferred = -1;
        for (std::size_t i = 0; i < target.size(); ++i) {
            if (target[i] == 0) {
                if (i >= in.rank())
                    return core::Status::shape_error("Reshape: dim 0 beyond input rank");
                target[i] = in[i];
            }
            if (target[i] == -1) {
                if (inferred >= 0)
                    return core::Status::shape_error("Reshape: more than one -1 dim");
                inferred = static_cast<int64_t>(i);
            } else if (target[i] != core::kDynamic) {
                known *= target[i];
            }
        }
        if (inferred >= 0) {
            auto ne = in.num_elements();
            target[static_cast<std::size_t>(inferred)] =
                (ne && known > 0) ? static_cast<int64_t>(*ne) / known : core::kDynamic;
        }
        return std::vector<core::Shape>{core::Shape(std::move(target))};
    };
}

// Transpose: "perm" attribute or dimension reversal by default.
inline ShapeInferFn transpose_shape() {
    return [](const graph::Node& node,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.empty()) return core::Status::shape_error("Transpose needs 1 input");
        const auto& in = ins[0];
        const auto rank = static_cast<int64_t>(in.rank());

        std::vector<int64_t> perm;
        if (node.has_attr("perm")) {
            perm = node.attr<std::vector<int64_t>>("perm");
            if (static_cast<int64_t>(perm.size()) != rank)
                return core::Status::shape_error("Transpose: perm size != rank");
        } else {
            perm.resize(static_cast<std::size_t>(rank));
            for (int64_t i = 0; i < rank; ++i)
                perm[static_cast<std::size_t>(i)] = rank - 1 - i;
        }

        std::vector<int64_t> dims(perm.size());
        for (std::size_t i = 0; i < perm.size(); ++i) {
            int64_t p = perm[i];
            if (p < 0) p += rank;
            if (p < 0 || p >= rank)
                return core::Status::shape_error("Transpose: perm index out of range");
            dims[i] = in[static_cast<std::size_t>(p)];
        }
        return std::vector<core::Shape>{core::Shape(std::move(dims))};
    };
}

// Flatten: [d0..dn] → [prod(d0..axis), prod(axis..dn)], axis defaults to 1.
inline ShapeInferFn flatten_shape() {
    return [](const graph::Node& node,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.empty()) return core::Status::shape_error("Flatten needs 1 input");
        const auto& in = ins[0];
        const auto rank = static_cast<int64_t>(in.rank());
        int64_t axis = node.has_attr("axis") ? node.attr<int64_t>("axis") : 1;
        if (axis < 0) axis += rank;
        if (axis < 0 || axis > rank)
            return core::Status::shape_error("Flatten: axis out of range");

        auto segment = [&in](int64_t from, int64_t to) -> int64_t {
            int64_t prod = 1;
            for (int64_t i = from; i < to; ++i) {
                if (in[static_cast<std::size_t>(i)] == core::kDynamic) return core::kDynamic;
                prod *= in[static_cast<std::size_t>(i)];
            }
            return prod;
        };
        return std::vector<core::Shape>{core::Shape({segment(0, axis), segment(axis, rank)})};
    };
}

// Squeeze: remove listed axes (must be 1) or every size-1 dim.
inline ShapeInferFn squeeze_shape() {
    return [](const graph::Node& node,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.empty()) return core::Status::shape_error("Squeeze needs 1 input");
        const auto& in = ins[0];
        const auto rank = static_cast<int64_t>(in.rank());

        std::vector<bool> drop(in.rank(), false);
        if (node.has_attr("axes")) {
            for (int64_t a : node.attr<std::vector<int64_t>>("axes")) {
                if (a < 0) a += rank;
                if (a < 0 || a >= rank)
                    return core::Status::shape_error("Squeeze: axis out of range");
                if (in[static_cast<std::size_t>(a)] != 1)
                    return core::Status::shape_error("Squeeze: axis dim != 1");
                drop[static_cast<std::size_t>(a)] = true;
            }
        } else {
            for (std::size_t i = 0; i < in.rank(); ++i) drop[i] = in[i] == 1;
        }

        std::vector<int64_t> dims;
        for (std::size_t i = 0; i < in.rank(); ++i)
            if (!drop[i]) dims.push_back(in[i]);
        return std::vector<core::Shape>{core::Shape(std::move(dims))};
    };
}

// Unsqueeze: insert size-1 dims at the listed axes (positions in the output).
inline ShapeInferFn unsqueeze_shape() {
    return [](const graph::Node& node,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.empty()) return core::Status::shape_error("Unsqueeze needs 1 input");
        if (!node.has_attr("axes"))
            return core::Status::shape_error("Unsqueeze: missing 'axes' attribute");
        const auto& in = ins[0];
        auto axes = node.attr<std::vector<int64_t>>("axes");
        const auto out_rank = static_cast<int64_t>(in.rank() + axes.size());

        std::vector<int64_t> dims(static_cast<std::size_t>(out_rank), 0);
        for (int64_t a : axes) {
            if (a < 0) a += out_rank;
            if (a < 0 || a >= out_rank || dims[static_cast<std::size_t>(a)] == 1)
                return core::Status::shape_error("Unsqueeze: bad axis");
            dims[static_cast<std::size_t>(a)] = 1;
        }
        std::size_t src = 0;
        for (auto& d : dims)
            if (d == 0) d = in[src++];
        return std::vector<core::Shape>{core::Shape(std::move(dims))};
    };
}

// Concat: same shapes except the (required) axis, which sums.
inline ShapeInferFn concat_shape() {
    return [](const graph::Node& node,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.empty()) return core::Status::shape_error("Concat needs >= 1 input");
        if (!node.has_attr("axis"))
            return core::Status::shape_error("Concat: missing 'axis' attribute");
        const auto& first = ins[0];
        const auto rank = static_cast<int64_t>(first.rank());
        int64_t axis = node.attr<int64_t>("axis");
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank)
            return core::Status::shape_error("Concat: axis out of range");

        std::vector<int64_t> dims = first.dims();
        for (std::size_t k = 1; k < ins.size(); ++k) {
            const auto& s = ins[k];
            if (static_cast<int64_t>(s.rank()) != rank)
                return core::Status::shape_error("Concat: rank mismatch");
            for (int64_t d = 0; d < rank; ++d) {
                const auto i = static_cast<std::size_t>(d);
                if (d == axis) {
                    dims[i] = (dims[i] == core::kDynamic || s[i] == core::kDynamic)
                                  ? core::kDynamic : dims[i] + s[i];
                } else if (dims[i] != s[i] && dims[i] != core::kDynamic &&
                           s[i] != core::kDynamic) {
                    return core::Status::shape_error(
                        "Concat: input shapes differ outside axis: " +
                        first.to_string() + " vs " + s.to_string());
                }
            }
        }
        return std::vector<core::Shape>{core::Shape(std::move(dims))};
    };
}

namespace detail {

struct ConvAttrs {
    int64_t stride_h = 1, stride_w = 1;
    int64_t pad_h = 0, pad_w = 0;
};

inline ConvAttrs conv_attrs(const graph::Node& node) {
    ConvAttrs a;
    if (node.has_attr("strides")) {
        auto s = node.attr<std::vector<int64_t>>("strides");
        if (s.size() >= 2) { a.stride_h = s[0]; a.stride_w = s[1]; }
    }
    if (node.has_attr("pads")) {
        auto p = node.attr<std::vector<int64_t>>("pads");
        if (p.size() >= 2) { a.pad_h = p[0]; a.pad_w = p[1]; }
    }
    return a;
}

} // namespace detail

// Conv (NCHW): x [N,C,H,W], w [C_out,C_in,kH,kW]
//   → [N, C_out, (H + 2p - kH)/s + 1, (W + 2p - kW)/s + 1]
inline ShapeInferFn conv_shape() {
    return [](const graph::Node& node,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.size() < 2) return core::Status::shape_error("Conv needs x + weight");
        const auto& x = ins[0];
        const auto& w = ins[1];
        if (x.rank() < 4 || w.rank() < 4)
            return core::Status::shape_error("Conv: expected 4D tensors");
        const auto a = detail::conv_attrs(node);

        auto spatial = [&a](int64_t in, int64_t k, bool height) -> int64_t {
            if (in == core::kDynamic) return core::kDynamic;
            const int64_t stride = height ? a.stride_h : a.stride_w;
            const int64_t pad    = height ? a.pad_h : a.pad_w;
            return (in + 2 * pad - k) / stride + 1;
        };
        return std::vector<core::Shape>{core::Shape({
            x[0], w[0], spatial(x[2], w[2], true), spatial(x[3], w[3], false)})};
    };
}

// ConvTranspose (NCHW): x [N,C,H,W], w [C_in,C_out,kH,kW]
//   → [N, C_out, (H-1)*s - 2p + kH, (W-1)*s - 2p + kW]
inline ShapeInferFn conv_transpose_shape() {
    return [](const graph::Node& node,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.size() < 2) return core::Status::shape_error("ConvTranspose needs x + weight");
        const auto& x = ins[0];
        const auto& w = ins[1];
        if (x.rank() < 4 || w.rank() < 4)
            return core::Status::shape_error("ConvTranspose: expected 4D tensors");
        const auto a = detail::conv_attrs(node);

        auto spatial = [&a](int64_t in, int64_t k, bool height) -> int64_t {
            if (in == core::kDynamic) return core::kDynamic;
            const int64_t stride = height ? a.stride_h : a.stride_w;
            const int64_t pad    = height ? a.pad_h : a.pad_w;
            return (in - 1) * stride - 2 * pad + k;
        };
        return std::vector<core::Shape>{core::Shape({
            x[0], w[1], spatial(x[2], w[2], true), spatial(x[3], w[3], false)})};
    };
}

// Slice: starts/ends/axes/steps from attributes or constant int64 inputs.
// Positive steps only; starts/ends are clamped ONNX-style.
inline ShapeInferFn slice_shape() {
    return [](const graph::Node& node,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.empty()) return core::Status::shape_error("Slice needs a data input");
        const auto& in = ins[0];
        const auto rank = static_cast<int64_t>(in.rank());

        auto starts = graph::int_list_attr_or_input(node, "starts", 1);
        auto ends   = graph::int_list_attr_or_input(node, "ends",   2);
        if (!starts || !ends || starts->size() != ends->size())
            return core::Status::shape_error("Slice: missing or mismatched starts/ends");
        auto axes  = graph::int_list_attr_or_input(node, "axes",  3);
        auto steps = graph::int_list_attr_or_input(node, "steps", 4);

        std::vector<int64_t> dims = in.dims();
        for (std::size_t i = 0; i < starts->size(); ++i) {
            int64_t axis = axes ? (*axes)[i] : static_cast<int64_t>(i);
            if (axis < 0) axis += rank;
            if (axis < 0 || axis >= rank)
                return core::Status::shape_error("Slice: axis out of range");
            const auto a = static_cast<std::size_t>(axis);
            if (in[a] == core::kDynamic) { dims[a] = core::kDynamic; continue; }

            const int64_t step = steps ? (*steps)[i] : 1;
            if (step <= 0)
                return core::Status::unimplemented("Slice: non-positive steps not supported");
            const int64_t dim = in[a];
            auto norm = [dim](int64_t v) {
                if (v < 0) v += dim;
                return std::clamp<int64_t>(v, 0, dim);
            };
            const int64_t s = norm((*starts)[i]);
            const int64_t e = norm((*ends)[i]);
            dims[a] = s < e ? (e - s + step - 1) / step : 0;
        }
        return std::vector<core::Shape>{core::Shape(std::move(dims))};
    };
}

// Pad (constant mode): "pads" holds rank begin values then rank end values.
inline ShapeInferFn pad_shape() {
    return [](const graph::Node& node,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.empty()) return core::Status::shape_error("Pad needs a data input");
        if (node.has_attr("mode") && node.attr<std::string>("mode") != "constant")
            return core::Status::unimplemented("Pad: only 'constant' mode is supported");
        const auto& in = ins[0];
        const std::size_t rank = in.rank();

        auto pads = graph::int_list_attr_or_input(node, "pads", 1);
        if (!pads || pads->size() != 2 * rank)
            return core::Status::shape_error("Pad: 'pads' must hold 2*rank values");

        std::vector<int64_t> dims = in.dims();
        for (std::size_t d = 0; d < rank; ++d) {
            if ((*pads)[d] < 0 || (*pads)[rank + d] < 0)
                return core::Status::unimplemented("Pad: negative pads not supported");
            if (dims[d] != core::kDynamic)
                dims[d] += (*pads)[d] + (*pads)[rank + d];
        }
        return std::vector<core::Shape>{core::Shape(std::move(dims))};
    };
}

// Gather: out = data[:axis] + indices.shape + data[axis+1:]
inline ShapeInferFn gather_shape() {
    return [](const graph::Node& node,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.size() < 2) return core::Status::shape_error("Gather needs data + indices");
        const auto& data = ins[0];
        const auto& idx  = ins[1];
        const auto rank = static_cast<int64_t>(data.rank());
        int64_t axis = node.has_attr("axis") ? node.attr<int64_t>("axis") : 0;
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank)
            return core::Status::shape_error("Gather: axis out of range");

        std::vector<int64_t> dims;
        for (int64_t d = 0; d < axis; ++d) dims.push_back(data[static_cast<std::size_t>(d)]);
        for (std::size_t d = 0; d < idx.rank(); ++d) dims.push_back(idx[d]);
        for (int64_t d = axis + 1; d < rank; ++d) dims.push_back(data[static_cast<std::size_t>(d)]);
        return std::vector<core::Shape>{core::Shape(std::move(dims))};
    };
}

// Split: one shape per node output; sizes from "split" or an equal division.
inline ShapeInferFn split_shape() {
    return [](const graph::Node& node,
              const std::vector<core::Shape>& ins) -> core::Result<std::vector<core::Shape>> {
        if (ins.empty()) return core::Status::shape_error("Split needs a data input");
        const auto& in = ins[0];
        const auto rank = static_cast<int64_t>(in.rank());
        int64_t axis = node.has_attr("axis") ? node.attr<int64_t>("axis") : 0;
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank)
            return core::Status::shape_error("Split: axis out of range");
        const auto a = static_cast<std::size_t>(axis);

        const std::size_t n_out = std::max<std::size_t>(node.outputs().size(), 1);
        std::vector<int64_t> sizes;
        if (auto s = graph::int_list_attr_or_input(node, "split", 1)) {
            sizes = std::move(*s);
        } else {
            if (in[a] == core::kDynamic || in[a] % static_cast<int64_t>(n_out) != 0)
                return core::Status::shape_error("Split: axis dim not divisible by output count");
            sizes.assign(n_out, in[a] / static_cast<int64_t>(n_out));
        }

        int64_t sum = 0;
        std::vector<core::Shape> outs;
        outs.reserve(sizes.size());
        for (int64_t sz : sizes) {
            std::vector<int64_t> dims = in.dims();
            dims[a] = sz;
            sum += sz;
            outs.emplace_back(std::move(dims));
        }
        if (in[a] != core::kDynamic && sum != in[a])
            return core::Status::shape_error("Split: sizes do not sum to the axis dim");
        return outs;
    };
}

} // namespace daedalus::analysis
