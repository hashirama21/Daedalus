// tests/unit/test_parser.cpp
// Parser tests using synthetic raw protobuf bytes (no .onnx file needed).
// We construct the minimal ModelProto bytes by hand to test the parser logic.
#include "daedalus/parser/onnx_parser.hpp"
#include <gtest/gtest.h>
#include <cstring>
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

// Helper: write a varint-typed field (wire 0)
static void write_varint_field(std::vector<std::byte>& buf, uint32_t field, uint64_t val) {
    write_varint(buf, (static_cast<uint64_t>(field) << 3) | 0);
    write_varint(buf, val);
}

// Helper: write a fixed32 float field (wire 5)
static void write_float_field(std::vector<std::byte>& buf, uint32_t field, float val) {
    write_varint(buf, (static_cast<uint64_t>(field) << 3) | 5);
    std::byte raw[4];
    std::memcpy(raw, &val, 4);
    for (auto b : raw) buf.push_back(b);
}

TEST(OnnxParser, InitializerRawDataIsRead) {
    // TensorProto: dims=[2,2] (field 1), data_type=1/float (field 2),
    // name="W" (field 8), raw_data (field 9)
    const float weights[] = {1.f, 2.f, 3.f, 4.f};
    std::vector<std::byte> raw(sizeof(weights));
    std::memcpy(raw.data(), weights, sizeof(weights));

    std::vector<std::byte> tensor;
    write_varint_field(tensor, 1, 2);
    write_varint_field(tensor, 1, 2);
    write_varint_field(tensor, 2, 1);
    write_string_field(tensor, 8, "W");
    write_ld(tensor, 9, raw);

    std::vector<std::byte> graph_bytes;
    write_ld(graph_bytes, 5, tensor);
    std::vector<std::byte> model;
    write_ld(model, 7, graph_bytes);

    parser::OnnxParser p;
    auto result = p.parse_buffer(model);
    ASSERT_TRUE(result.is_ok()) << result.status().message();

    auto& g = result.value();
    ASSERT_EQ(g->num_nodes(), 1);
    auto* const_node = g->nodes()[0].get();
    EXPECT_EQ(const_node->op(), graph::OpCode::Constant);

    auto* v = const_node->output(0);
    ASSERT_TRUE(v->has_constant_data());
    ASSERT_EQ(v->constant_data_size(), sizeof(weights));
    EXPECT_EQ(v->shape(), core::Shape({2, 2}));
    EXPECT_EQ(v->dtype(), core::DataType::Float32);

    float parsed[4];
    std::memcpy(parsed, v->constant_data(), sizeof(parsed));
    EXPECT_FLOAT_EQ(parsed[0], 1.f);
    EXPECT_FLOAT_EQ(parsed[3], 4.f);
}

TEST(OnnxParser, NodeAttributesUseOnnxFieldNumbers) {
    // AttributeProto: 1=name, 2=f, 3=i, 8=ints (packed), 20=type
    std::vector<std::byte> attr_alpha;
    write_string_field(attr_alpha, 1, "alpha");
    write_float_field(attr_alpha, 2, 2.5f);
    write_varint_field(attr_alpha, 20, 1);

    std::vector<std::byte> attr_transb;
    write_string_field(attr_transb, 1, "transB");
    write_varint_field(attr_transb, 3, 1);
    write_varint_field(attr_transb, 20, 2);

    std::vector<std::byte> attr_neg;
    write_string_field(attr_neg, 1, "neg");
    write_varint_field(attr_neg, 3, static_cast<uint64_t>(int64_t{-1}));
    write_varint_field(attr_neg, 20, 2);

    std::vector<std::byte> perm_payload;
    write_varint(perm_payload, 0);
    write_varint(perm_payload, 2);
    write_varint(perm_payload, 1);
    std::vector<std::byte> attr_perm;
    write_string_field(attr_perm, 1, "perm");
    write_ld(attr_perm, 8, perm_payload);
    write_varint_field(attr_perm, 20, 7);

    std::vector<std::byte> node_bytes;
    write_string_field(node_bytes, 1, "x");
    write_string_field(node_bytes, 2, "y");
    write_string_field(node_bytes, 4, "Gemm");
    write_ld(node_bytes, 5, attr_alpha);
    write_ld(node_bytes, 5, attr_transb);
    write_ld(node_bytes, 5, attr_neg);
    write_ld(node_bytes, 5, attr_perm);

    std::vector<std::byte> graph_bytes;
    write_ld(graph_bytes, 1, node_bytes);
    std::vector<std::byte> model;
    write_ld(model, 7, graph_bytes);

    parser::OnnxParser p;
    auto result = p.parse_buffer(model);
    ASSERT_TRUE(result.is_ok()) << result.status().message();

    auto topo_r = result.value()->topological_order();
    ASSERT_TRUE(topo_r.is_ok());
    ASSERT_FALSE(topo_r.value().empty());
    auto* n = topo_r.value()[0];
    EXPECT_EQ(n->op(), graph::OpCode::Gemm);
    ASSERT_TRUE(n->has_attr("alpha"));
    EXPECT_FLOAT_EQ(n->attr<float>("alpha"), 2.5f);
    ASSERT_TRUE(n->has_attr("transB"));
    EXPECT_EQ(n->attr<int64_t>("transB"), 1);
    ASSERT_TRUE(n->has_attr("neg"));
    EXPECT_EQ(n->attr<int64_t>("neg"), -1);
    ASSERT_TRUE(n->has_attr("perm"));
    EXPECT_EQ(n->attr<std::vector<int64_t>>("perm"), (std::vector<int64_t>{0, 2, 1}));
}

TEST(OnnxParser, OverlongLengthPrefixFails) {
    std::vector<std::byte> model;
    write_varint(model, (7ULL << 3) | 2);
    write_varint(model, 1000);  // length prefix far beyond the buffer
    parser::OnnxParser p;
    auto result = p.parse_buffer(model);
    EXPECT_FALSE(result.is_ok());
}

TEST(OnnxParser, TruncatedPrefixesNeverCrash) {
    auto model = make_model();
    for (std::size_t n = 0; n < model.size(); ++n) {
        std::vector<std::byte> prefix(model.begin(),
                                      model.begin() + static_cast<std::ptrdiff_t>(n));
        parser::OnnxParser p;
        auto result = p.parse_buffer(prefix);
        (void)result;  // any status is fine; reading past the buffer is not
    }
}
