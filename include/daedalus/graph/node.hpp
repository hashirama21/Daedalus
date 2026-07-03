#pragma once

// daedalus/graph/node.hpp
// A computation node in the SSA graph.

#include "daedalus/core/types.hpp"
#include "daedalus/graph/operator.hpp"
#include "daedalus/graph/value.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace daedalus::graph {

using NodeId = uint32_t;
inline constexpr NodeId kInvalidNodeId = UINT32_MAX;

struct NodeCost {
    double flops        = 0.0;
    double memory_bytes = 0.0;
    double latency_us   = 0.0;
};

enum class FusionState : uint8_t { None = 0, Leader = 1, Member = 2 };

class Node {
public:
    Node(NodeId id, OpCode op, std::string name = {})
        : id_(id), op_(op), name_(std::move(name)) {}

    Node(const Node&)            = delete;
    Node& operator=(const Node&) = delete;
    Node(Node&&)                 = default;
    Node& operator=(Node&&)      = default;

    // - Identity -
    [[nodiscard]] NodeId             id()   const noexcept { return id_; }
    [[nodiscard]] OpCode             op()   const noexcept { return op_; }
    [[nodiscard]] const std::string& name() const noexcept { return name_; }
    void set_op(OpCode op)       { op_ = op; }
    void set_name(std::string n) { name_ = std::move(n); }

    // - Device -
    [[nodiscard]] core::Device device() const noexcept { return device_; }
    void set_device(core::Device d) { device_ = d; }

    // - Inputs / outputs -
    [[nodiscard]] const std::vector<Value*>& inputs()  const noexcept { return inputs_; }
    [[nodiscard]]       std::vector<Value*>& inputs()        noexcept { return inputs_; }
    [[nodiscard]] const std::vector<Value*>& outputs() const noexcept { return outputs_; }
    [[nodiscard]]       std::vector<Value*>& outputs()       noexcept { return outputs_; }

    void add_input(Value* v)  { inputs_.push_back(v); }
    void add_output(Value* v) { outputs_.push_back(v); }

    [[nodiscard]] Value* input(std::size_t i)  const { return inputs_.at(i); }
    [[nodiscard]] Value* output(std::size_t i) const { return outputs_.at(i); }

    // Replaces the input at position `idx`, updating consumer lists on both values.
    void replace_input(std::size_t idx, Value* new_val) {
        Value* old_val = inputs_.at(idx);
        if (old_val == new_val) return;
        old_val->remove_consumer(this);
        inputs_[idx] = new_val;
        new_val->add_consumer(this);
    }

    // Replaces all occurrences of `old_val` in inputs with `new_val`.
    void replace_input(Value* old_val, Value* new_val) {
        for (std::size_t i = 0; i < inputs_.size(); ++i)
            if (inputs_[i] == old_val) replace_input(i, new_val);
    }

    // - Attributes -
    [[nodiscard]] const AttributeMap& attrs() const noexcept { return attrs_; }
    [[nodiscard]]       AttributeMap& attrs()       noexcept { return attrs_; }

    template <typename T>
    void set_attr(const std::string& key, T value) {
        attrs_[key] = Attribute{AttributeValue{std::move(value)}};
    }

    template <typename T>
    [[nodiscard]] T attr(const std::string& key) const { return attrs_.at(key).template get<T>(); }

    [[nodiscard]] bool has_attr(const std::string& key) const { return attrs_.contains(key); }

    // - Cost -
    [[nodiscard]] const NodeCost& cost() const noexcept { return cost_; }
    [[nodiscard]]       NodeCost& cost()       noexcept { return cost_; }

    // - Fusion -
    [[nodiscard]] FusionState fusion_state() const noexcept { return fusion_state_; }
    void set_fusion_state(FusionState s) { fusion_state_ = s; }

    // - Liveness -
    [[nodiscard]] bool is_dead() const noexcept { return dead_; }
    void mark_dead() { dead_ = true; }

    // - Scheduling -
    [[nodiscard]] uint32_t schedule_order() const noexcept { return schedule_order_; }
    void set_schedule_order(uint32_t o) { schedule_order_ = o; }

    [[nodiscard]] std::string debug_string() const {
        std::string s = std::string(to_string(op_)) + "[" + name_ + "]";
        s += " inputs(";
        for (auto* v : inputs_) s += v->debug_string() + " ";
        s += ") outputs(";
        for (auto* v : outputs_) s += v->debug_string() + " ";
        s += ")";
        return s;
    }

private:
    NodeId       id_;
    OpCode       op_;
    std::string  name_;
    core::Device device_         = core::Device::CPU;
    FusionState  fusion_state_   = FusionState::None;
    bool         dead_           = false;
    uint32_t     schedule_order_ = 0;

    std::vector<Value*> inputs_;
    std::vector<Value*> outputs_;
    AttributeMap        attrs_;
    NodeCost            cost_;
};

// Reads an int64 list from an attribute or, failing that, from a constant
// int64 input at input_idx (the ONNX opset >= 10 tensor-input form).
[[nodiscard]] inline std::optional<std::vector<int64_t>>
int_list_attr_or_input(const Node& node, const std::string& attr, std::size_t input_idx) {
    if (node.has_attr(attr)) return node.attr<std::vector<int64_t>>(attr);
    if (node.inputs().size() > input_idx) {
        const auto* v = node.input(input_idx);
        if (v->has_constant_data() && v->dtype() == core::DataType::Int64) {
            const auto n = v->constant_data_size() / sizeof(int64_t);
            std::vector<int64_t> out(n);
            std::memcpy(out.data(), v->constant_data(), n * sizeof(int64_t));
            return out;
        }
    }
    return std::nullopt;
}

} // namespace daedalus::graph
