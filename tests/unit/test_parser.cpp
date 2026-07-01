// tests/unit/test_parser.cpp
// Parser tests using synthetic raw protobuf bytes (no .onnx file needed).
// We construct the minimal ModelProto bytes by hand to test the parser logic.
#include "daedalus/parser/onnx_parser.hpp"
#include <gtest/gtest.h>
#include <vector>

using namespace daedalus;

// Helper: write a protobuf varint
static void write_varint(std::vector<std::byte>& buf, uint64_t val) {
    do {
        uint8_t b = val & 0x7F;
        val >>= 7;
        if (val) b |= 0x80;
        buf.push_back(static_cast<std::byte>(b));
    } while (val);
}

// Helper: write a length-delimited field
static void write_ld(std::vector<std::byte>& buf, uint32_t field, const std::vector<std::byte>& data) {
    write_varint(buf, (static_cast<uint64_t>(field) << 3) | 2);
    write_varint(buf, data.size());
    for (auto b : data) buf.push_back(b);
}

static void write_string_field(std::vector<std::byte>& buf, uint32_t field, std::string_view s) {
    write_varint(buf, (static_cast<uint64_t>(field) << 3) | 2);
    write_varint(buf, s.size());
    for (char c : s) buf.push_back(static_cast<std::byte>(c));
}

// Build a minimal ModelProto with one Add node
static std::vector<std::byte> make_model() {
    // NodeProto: field1=input "x", field1=input "w", field2=output "z", field4=op_type "Add"
    std::vector<std::byte> node_bytes;
    write_string_field(node_bytes, 1, "x");
    write_string_field(node_bytes, 1, "w");
    write_string_field(node_bytes, 2, "z");
    write_string_field(node_bytes, 4, "Add");

    // GraphProto: field1=node, field11=input "x", field11=input "w", field12=output "z"
    std::vector<std::byte> input_x, input_w, output_z;
    write_string_field(input_x, 1, "x");
    write_string_field(input_w, 1, "w");
    write_string_field(output_z, 1, "z");

    std::vector<std::byte> graph_bytes;
    write_ld(graph_bytes, 1, node_bytes);
    write_ld(graph_bytes, 11, input_x);
    write_ld(graph_bytes, 11, input_w);
    write_ld(graph_bytes, 12, output_z);

    // ModelProto: field7=graph
    std::vector<std::byte> model;
    write_ld(model, 7, graph_bytes);
    return model;
}

TEST(OnnxParser, ParseSyntheticModel) {
    auto model = make_model();
    parser::OnnxParser p;
    auto result = p.parse_buffer(model);
    ASSERT_TRUE(result.is_ok()) << result.status().message();

    auto& g = result.value();
    EXPECT_EQ(g->num_nodes(), 1);  // 1 Add node (no initializers)
    EXPECT_EQ(g->inputs().size(), 2);
    EXPECT_EQ(g->outputs().size(), 1);

    auto topo_r = g->topological_order();
    ASSERT_TRUE(topo_r.is_ok());
    ASSERT_FALSE(topo_r.value().empty());
    EXPECT_EQ(topo_r.value()[0]->op(), graph::OpCode::Add);
}

TEST(OnnxParser, UnknownOpMapsToUnknown) {
    std::vector<std::byte> node_bytes;
    write_string_field(node_bytes, 1, "x");
    write_string_field(node_bytes, 2, "y");
    write_string_field(node_bytes, 4, "FutureOp2099");

    std::vector<std::byte> input_x, output_y;
    write_string_field(input_x, 1, "x");
    write_string_field(output_y, 1, "y");

    std::vector<std::byte> graph_bytes;
    write_ld(graph_bytes, 1, node_bytes);
    write_ld(graph_bytes, 11, input_x);
    write_ld(graph_bytes, 12, output_y);

    std::vector<std::byte> model;
    write_ld(model, 7, graph_bytes);

    parser::OnnxParser p;
    auto result = p.parse_buffer(model);
    ASSERT_TRUE(result.is_ok());
    auto topo_r = result.value()->topological_order();
    ASSERT_TRUE(topo_r.is_ok());
    ASSERT_FALSE(topo_r.value().empty());
    EXPECT_EQ(topo_r.value()[0]->op(), graph::OpCode::Unknown);
}

TEST(OnnxParser, EmptyBufferFails) {
    std::vector<std::byte> empty;
    parser::OnnxParser p;
    auto result = p.parse_buffer(empty);
    EXPECT_FALSE(result.is_ok());
}
