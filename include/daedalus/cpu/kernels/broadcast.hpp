#pragma once

// daedalus/cpu/kernels/broadcast.hpp
// Precomputed strided iteration plan for elementwise broadcasting.
// Dimensions are right-aligned, broadcast dimensions get stride 0, and
// adjacent dimensions are coalesced whenever every operand is contiguous
// across the pair, so the inner span is as long as possible.

#include "daedalus/core/shape.hpp"
#include "daedalus/core/status.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace daedalus::cpu::kernels {

inline constexpr std::size_t kMaxBroadcastRank = 8;

struct BroadcastPlan {
    std::vector<std::size_t> dims;
    std::vector<std::size_t> stride_a;
    std::vector<std::size_t> stride_b;
    std::size_t total = 0;

    [[nodiscard]] bool empty() const noexcept { return dims.empty(); }

    [[nodiscard]] static core::Result<BroadcastPlan>
    make(const core::Shape& a, const core::Shape& b, const core::Shape& out,
         std::string_view op)
    {
        if (!a.fully_static() || !b.fully_static() || !out.fully_static())
            return core::Status::shape_error(std::string(op) + ": dynamic shape at runtime");

        auto expected = core::broadcast_shapes(a, b);
        if (!expected || *expected != out)
            return core::Status::shape_error(
                std::string(op) + ": cannot broadcast " + a.to_string() + " and " +
                b.to_string() + " to " + out.to_string());

        const std::size_t rank = out.rank();

        auto padded_strides = [rank, &out](const core::Shape& s) {
            std::vector<std::size_t> st(rank, 0);
            std::size_t running = 1;
            for (std::size_t i = 0; i < s.rank(); ++i) {
                const std::size_t d   = rank - 1 - i;
                const auto        dim = static_cast<std::size_t>(s[s.rank() - 1 - i]);
                st[d] = (dim == 1 && out[d] != 1) ? 0 : running;
                running *= dim;
            }
            return st;
        };
        const auto sa = padded_strides(a);
        const auto sb = padded_strides(b);

        BroadcastPlan plan;
        plan.total = 1;

        // Left-to-right walk; size-1 dims are dropped, adjacent dims merge
        // when prev_stride == cur_stride * cur_dim for both operands.
        for (std::size_t d = 0; d < rank; ++d) {
            const auto dim = static_cast<std::size_t>(out[d]);
            plan.total *= dim;
            if (dim == 1) continue;

            if (!plan.dims.empty() &&
                plan.stride_a.back() == sa[d] * dim &&
                plan.stride_b.back() == sb[d] * dim) {
                plan.dims.back() *= dim;
                plan.stride_a.back() = sa[d];
                plan.stride_b.back() = sb[d];
            } else {
                plan.dims.push_back(dim);
                plan.stride_a.push_back(sa[d]);
                plan.stride_b.push_back(sb[d]);
            }
        }

        if (plan.dims.empty()) {
            plan.dims     = {1};
            plan.stride_a = {1};
            plan.stride_b = {1};
        }
        if (plan.dims.size() > kMaxBroadcastRank)
            return core::Status::shape_error(
                std::string(op) + ": broadcast rank > " + std::to_string(kMaxBroadcastRank));
        return plan;
    }

    // Calls fn(off_out, off_a, off_b, count, stride_a, stride_b) once per
    // innermost span. Allocation-free (odometer over a fixed-size array).
    template <typename Fn>
    void for_each_span(Fn&& fn) const {
        const std::size_t rank  = dims.size();
        const std::size_t inner = dims[rank - 1];
        const std::size_t sa    = stride_a[rank - 1];
        const std::size_t sb    = stride_b[rank - 1];
        const std::size_t spans = total / inner;

        std::array<std::size_t, kMaxBroadcastRank> counter{};
        std::size_t off_a = 0, off_b = 0, off_out = 0;
        for (std::size_t s = 0; s < spans; ++s) {
            fn(off_out, off_a, off_b, inner, sa, sb);
            off_out += inner;
            for (std::size_t d = rank - 1; d-- > 0;) {
                ++counter[d];
                off_a += stride_a[d];
                off_b += stride_b[d];
                if (counter[d] < dims[d]) break;
                off_a -= stride_a[d] * dims[d];
                off_b -= stride_b[d] * dims[d];
                counter[d] = 0;
            }
        }
    }
};

} // namespace daedalus::cpu::kernels
