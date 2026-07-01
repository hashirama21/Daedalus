#pragma once

// daedalus/optimizer/pass.hpp
// Abstract base for all graph transformation passes.
// Follows the Visitor / Strategy pattern: each pass is a self-contained unit
// that transforms the graph and reports whether it made any changes.

#include "daedalus/core/status.hpp"
#include "daedalus/graph/graph.hpp"

#include <string>
#include <string_view>

namespace daedalus::optimizer {

// - PassKind -

enum class PassKind : uint8_t {
    Analysis      = 0,  // read-only, collects metadata
    Canonicalize  = 1,  // normalises representations
    Simplify      = 2,  // algebraic simplification / constant folding
    Eliminate     = 3,  // removes dead / redundant nodes
    Fuse          = 4,  // merges multiple nodes into one
    Layout        = 5,  // changes tensor memory layout
    Quantize      = 6,  // precision lowering
    MemoryPlan    = 7,  // buffer assignment
    KernelSelect  = 8,  // picks backend implementation
};

// - PassResult -

struct PassResult {
    bool     changed = false;  // true if the pass modified the graph
    unsigned nodes_removed   = 0;
    unsigned nodes_added     = 0;
    unsigned nodes_fused     = 0;
};

// - Pass (abstract base) -

class Pass {
public:
    explicit Pass(std::string name, PassKind kind)
        : name_(std::move(name)), kind_(kind) {}

    virtual ~Pass() = default;

    // Non-copyable
    Pass(const Pass&)            = delete;
    Pass& operator=(const Pass&) = delete;

    // - Identity -

    [[nodiscard]] std::string_view name() const noexcept { return name_; }
    [[nodiscard]] PassKind         kind() const noexcept { return kind_; }

    // - Entry point -
    // Implementations return an error Status only for unrecoverable failures.
    // Ordinary "nothing to do" should be encoded as PassResult{.changed=false}.

    [[nodiscard]] virtual core::Result<PassResult>
    run(graph::Graph& graph) = 0;

    // Optional: called before/after each full pipeline run.
    virtual void on_pipeline_begin(graph::Graph&) {}
    virtual void on_pipeline_end(graph::Graph&)   {}

private:
    std::string name_;
    PassKind    kind_;
};

} // namespace daedalus::optimizer
