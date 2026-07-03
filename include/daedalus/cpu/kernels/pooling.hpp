#pragma once
// daedalus/cpu/kernels/pooling.hpp
// MaxPool2D and AvgPool2D CPU kernels.

#include "daedalus/cpu/kernel.hpp"
#include <algorithm>
#include <cstring>
#include <limits>

namespace daedalus::cpu::kernels {

//  MaxPool2dKernel 
class MaxPool2dKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::MaxPool2d"; }

    [[nodiscard]] core::Status prepare(const graph::Node& node) override {
        if (node.has_attr("kernel_shape")) {
            auto ks = node.attr<std::vector<int64_t>>("kernel_shape");
            if (ks.size() >= 2) { kH_ = static_cast<int>(ks[0]); kW_ = static_cast<int>(ks[1]); }
        }
        if (node.has_attr("strides")) {
            auto s = node.attr<std::vector<int64_t>>("strides");
            if (s.size() >= 2) { stride_h_ = static_cast<int>(s[0]); stride_w_ = static_cast<int>(s[1]); }
        }
        if (node.has_attr("pads")) {
            auto p = node.attr<std::vector<int64_t>>("pads");
            if (p.size() >= 2) { pad_h_ = static_cast<int>(p[0]); pad_w_ = static_cast<int>(p[1]); }
        }
        return core::Status::make_ok();
    }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.empty() || ctx.outputs.empty())
            return core::Status::invalid_argument("MaxPool: need 1 input 1 output");

        const auto* in  = static_cast<const float*>(ctx.inputs[0]);
        auto*       out = static_cast<float*>(ctx.outputs[0]);

        const auto& is = ctx.node->input(0)->shape();
        const auto& os = ctx.node->output(0)->shape();
        if (is.rank() < 4 || os.rank() < 4) return core::Status::shape_error("MaxPool: 4D required");

        int N=static_cast<int>(is[0]), C=static_cast<int>(is[1]);
        int H=static_cast<int>(is[2]), W=static_cast<int>(is[3]);
        int oH=static_cast<int>(os[2]), oW=static_cast<int>(os[3]);

        for (int n=0;n<N;++n) for (int c=0;c<C;++c)
          for (int oh=0;oh<oH;++oh) for (int ow=0;ow<oW;++ow) {
            float mx = -std::numeric_limits<float>::infinity();
            for (int kh=0;kh<kH_;++kh) for (int kw=0;kw<kW_;++kw) {
                int ih = oh*stride_h_ - pad_h_ + kh;
                int iw = ow*stride_w_ - pad_w_ + kw;
                if (ih>=0&&ih<H&&iw>=0&&iw<W)
                    mx = std::max(mx, in[((n*C+c)*H+ih)*W+iw]);
            }
            out[((n*C+c)*oH+oh)*oW+ow] = mx;
        }
        return core::Status::make_ok();
    }
private:
    int kH_=2,kW_=2,stride_h_=2,stride_w_=2,pad_h_=0,pad_w_=0;
};

//  AvgPool2dKernel 
class AvgPool2dKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::AvgPool2d"; }

    [[nodiscard]] core::Status prepare(const graph::Node& node) override {
        if (node.has_attr("kernel_shape")) {
            auto ks = node.attr<std::vector<int64_t>>("kernel_shape");
            if (ks.size() >= 2) { kH_=static_cast<int>(ks[0]); kW_=static_cast<int>(ks[1]); }
        }
        if (node.has_attr("strides")) {
            auto s = node.attr<std::vector<int64_t>>("strides");
            if (s.size() >= 2) { stride_h_=static_cast<int>(s[0]); stride_w_=static_cast<int>(s[1]); }
        }
        return core::Status::make_ok();
    }

    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.empty() || ctx.outputs.empty())
            return core::Status::invalid_argument("AvgPool: need 1 input 1 output");

        const auto* in  = static_cast<const float*>(ctx.inputs[0]);
        auto*       out = static_cast<float*>(ctx.outputs[0]);

        const auto& is = ctx.node->input(0)->shape();
        const auto& os = ctx.node->output(0)->shape();
        if (is.rank() < 4 || os.rank() < 4) return core::Status::shape_error("AvgPool: 4D required");

        int N=static_cast<int>(is[0]),C=static_cast<int>(is[1]);
        int H=static_cast<int>(is[2]),W=static_cast<int>(is[3]);
        int oH=static_cast<int>(os[2]),oW=static_cast<int>(os[3]);
        float inv = 1.f / static_cast<float>(kH_ * kW_);

        for (int n=0;n<N;++n) for (int c=0;c<C;++c)
          for (int oh=0;oh<oH;++oh) for (int ow=0;ow<oW;++ow) {
            float sum=0.f;
            for (int kh=0;kh<kH_;++kh) for (int kw=0;kw<kW_;++kw) {
                int ih=oh*stride_h_+kh, iw=ow*stride_w_+kw;
                if (ih<H&&iw<W) sum += in[((n*C+c)*H+ih)*W+iw];
            }
            out[((n*C+c)*oH+oh)*oW+ow] = sum * inv;
        }
        return core::Status::make_ok();
    }

    // GlobalAvgPool variant
    [[nodiscard]] static core::Status global_avg(const KernelContext& ctx) {
        const auto* in  = static_cast<const float*>(ctx.inputs[0]);
        auto*       out = static_cast<float*>(ctx.outputs[0]);
        const auto& is  = ctx.node->input(0)->shape();
        if (is.rank() < 4) return core::Status::shape_error("GlobalAvgPool: 4D required");
        int N=static_cast<int>(is[0]),C=static_cast<int>(is[1]);
        int H=static_cast<int>(is[2]),W=static_cast<int>(is[3]);
        float inv = 1.f / static_cast<float>(H * W);
        for (int n=0;n<N;++n) for (int c=0;c<C;++c) {
            float sum = 0.f;
            for (int i=0;i<H*W;++i) sum += in[(n*C+c)*H*W+i];
            out[n*C+c] = sum * inv;
        }
        return core::Status::make_ok();
    }

private:
    int kH_=2,kW_=2,stride_h_=2,stride_w_=2;
};

//  GlobalAvgPoolKernel
class GlobalAvgPoolKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::GlobalAvgPool"; }
    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        return AvgPool2dKernel::global_avg(ctx);
    }
};

//  GlobalMaxPoolKernel
class GlobalMaxPoolKernel final : public IKernel {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "cpu::GlobalMaxPool"; }
    [[nodiscard]] core::Status execute(const KernelContext& ctx) override {
        if (ctx.inputs.empty() || ctx.outputs.empty())
            return core::Status::invalid_argument("GlobalMaxPool: need 1 input 1 output");
        const auto* in  = static_cast<const float*>(ctx.inputs[0]);
        auto*       out = static_cast<float*>(ctx.outputs[0]);
        const auto& is  = ctx.node->input(0)->shape();
        if (is.rank() < 4) return core::Status::shape_error("GlobalMaxPool: 4D required");
        int N=static_cast<int>(is[0]),C=static_cast<int>(is[1]);
        int H=static_cast<int>(is[2]),W=static_cast<int>(is[3]);
        for (int n=0;n<N;++n) for (int c=0;c<C;++c) {
            float mx = -std::numeric_limits<float>::infinity();
            for (int i=0;i<H*W;++i) mx = std::max(mx, in[(n*C+c)*H*W+i]);
            out[n*C+c] = mx;
        }
        return core::Status::make_ok();
    }
};

} // namespace daedalus::cpu::kernels
