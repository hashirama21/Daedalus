#pragma once
// daedalus/graph/value.hpp
// An SSA Value: a typed, shaped edge in the computation graph.

#include "daedalus/core/shape.hpp"
#include "daedalus/core/types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace daedalus::graph {

class Node;

using ValueId = uint32_t;
inline constexpr ValueId kInvalidValueId = UINT32_MAX;

// ---- TensorType -------------------------------------------------------------
struct TensorType {
    core::DataType dtype   = core::DataType::Unknown;
    core::DataType compute = core::DataType::Unknown;
    core::Shape    shape;
    core::Layout   layout  = core::Layout::Unknown;

    [[nodiscard]] bool is_valid() const noexcept { return dtype != core::DataType::Unknown; }

    [[nodiscard]] std::string to_string() const {
        return std::string(core::to_string(dtype)) +
               shape.to_string() + "[" + std::string(core::to_string(layout)) + "]";
    }
};

// ---- Value ------------------------------------------------------------------
class Value {
public:
    explicit Value(ValueId id, std::string name = {})
        : id_(id), name_(std::move(name)) {}

    Value(const Value&)            = delete;
    Value& operator=(const Value&) = delete;
    Value(Value&&)                 = default;
    Value& operator=(Value&&)      = default;

    [[nodiscard]] ValueId            id()   const noexcept { return id_; }
    [[nodiscard]] const std::string& name() const noexcept { return name_; }
    void set_name(std::string n) { name_ = std::move(n); }

    [[nodiscard]] const TensorType& type() const noexcept { return type_; }
    [[nodiscard]]       TensorType& type()       noexcept { return type_; }
    void set_type(TensorType t) { type_ = std::move(t); }

    [[nodiscard]] core::DataType      dtype()  const noexcept { return type_.dtype; }
    [[nodiscard]] const core::Shape&  shape()  const noexcept { return type_.shape; }

    [[nodiscard]] Node*                    producer()   const noexcept { return producer_; }
    [[nodiscard]] const std::vector<Node*>& consumers() const noexcept { return consumers_; }

    void set_producer(Node* n)  { producer_ = n; }
    void add_consumer(Node* n)  { consumers_.push_back(n); }
    void clear_consumers()      { consumers_.clear(); }
    void remove_consumer(Node* n) {
        consumers_.erase(std::remove(consumers_.begin(), consumers_.end(), n), consumers_.end());
    }

    [[nodiscard]] bool is_graph_input()  const noexcept { return producer_ == nullptr; }
    [[nodiscard]] bool is_graph_output() const noexcept { return is_output_; }
    void mark_as_output(bool v = true)  { is_output_ = v; }

    // Weight/initializer bytes owned by the value (e.g. ONNX initializers).
    // Constant values are bound directly to this storage at inference time
    // instead of receiving an arena slot.
    void set_constant_data(std::vector<std::byte> data) { const_data_ = std::move(data); }
    [[nodiscard]] bool has_constant_data() const noexcept { return const_data_.has_value(); }
    [[nodiscard]] std::byte*       constant_data()       noexcept { return const_data_->data(); }
    [[nodiscard]] const std::byte* constant_data() const noexcept { return const_data_->data(); }
    [[nodiscard]] std::size_t constant_data_size() const noexcept {
        return const_data_ ? const_data_->size() : 0;
    }

    [[nodiscard]] std::string debug_string() const {
        return "%" + (name_.empty() ? std::to_string(id_) : name_) + ":" + type_.to_string();
    }

private:
    ValueId            id_;
    std::string        name_;
    TensorType         type_;
    Node*              producer_  = nullptr;
    std::vector<Node*> consumers_;
    bool               is_output_ = false;
    std::optional<std::vector<std::byte>> const_data_;
};

} // namespace daedalus::graph
