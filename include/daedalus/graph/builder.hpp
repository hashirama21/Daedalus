#pragma once

// daedalus/graph/builder.hpp
// Fluent builder that eliminates the 5-step manual node-wiring ceremony.
// All pointer linkage (producer, consumer, graph I/O) is handled internally.

#include "daedalus/graph/graph.hpp"

namespace daedalus::graph {

class GraphBuilder {
public:
    explicit GraphBuilder(Graph& g) : graph_(g) {}

    // Create and register a typed graph input.
    Value* input(std::string name,
                 core::DataType  dtype,
                 core::Shape     shape,
                 core::Layout    layout = core::Layout::Unknown)
    {
        auto* v = graph_.create_value(std::move(name));
        v->set_type({dtype, dtype, std::move(shape), layout});
        graph_.add_input(v);
        return v;
    }

    // Create a single-output node, wire all inputs, and return the output Value.
    Value* op(OpCode               opcode,
              std::vector<Value*>  inputs,
              core::DataType       out_dtype,
              core::Shape          out_shape,
              std::string          name = {})
    {
        auto* out  = graph_.create_value();
        out->set_type({out_dtype, out_dtype, std::move(out_shape), core::Layout::Unknown});

        auto* node = graph_.create_node(opcode, std::move(name));
        for (auto* v : inputs) {
            node->add_input(v);
            v->add_consumer(node);
        }
        node->add_output(out);
        out->set_producer(node);
        return out;
    }

    // Mark a value as a graph output.
    void output(Value* v) { graph_.add_output(v); }

private:
    Graph& graph_;
};

} // namespace daedalus::graph
