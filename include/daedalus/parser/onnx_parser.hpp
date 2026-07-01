#pragma once
// daedalus/parser/onnx_parser.hpp
// ONNX frontend: reads a .onnx file and populates a Graph.
//
// ONNX uses protobuf as its binary format. This parser reads the raw bytes
// using a lightweight hand-rolled protobuf reader (no external libprotobuf
// dependency) to keep the build self-contained.
//
// Supported ONNX opset: 11-18 (subset used for inference).

#include "daedalus/core/status.hpp"
#include "daedalus/graph/graph.hpp"

#include <filesystem>
#include <memory>
#include <vector>

namespace daedalus::parser {

// ---- OnnxParser -------------------------------------------------------------
class OnnxParser {
public:
    OnnxParser() = default;

    // Parse a .onnx file and return a populated Graph.
    [[nodiscard]] core::Result<std::unique_ptr<graph::Graph>>
    parse_file(const std::filesystem::path& path);

    // Parse from an in-memory buffer (e.g. downloaded model).
    [[nodiscard]] core::Result<std::unique_ptr<graph::Graph>>
    parse_buffer(const std::vector<std::byte>& data);

private:
    struct Impl;

    [[nodiscard]] core::Result<std::unique_ptr<graph::Graph>>
    parse_bytes(const std::byte* data, std::size_t size);

    [[nodiscard]] core::Status read_graph(
        const std::byte* data, std::size_t size,
        graph::Graph& graph);

    [[nodiscard]] core::Status read_node(
        const std::byte* data, std::size_t size,
        graph::Graph& graph,
        std::unordered_map<std::string, graph::Value*>& value_map);

    [[nodiscard]] core::Status read_initializer(
        const std::byte* data, std::size_t size,
        graph::Graph& graph,
        std::unordered_map<std::string, graph::Value*>& value_map);

    [[nodiscard]] core::Status read_value_info(
        const std::byte* data, std::size_t size,
        graph::Graph& graph,
        std::unordered_map<std::string, graph::Value*>& value_map,
        bool is_input, bool is_output);

    // OpCode mapping
    [[nodiscard]] static graph::OpCode op_from_string(std::string_view name) noexcept;
};

} // namespace daedalus::parser
