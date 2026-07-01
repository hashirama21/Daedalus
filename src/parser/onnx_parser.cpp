// daedalus/parser/onnx_parser.cpp
// Lightweight ONNX protobuf parser - no external libprotobuf needed.
//
// ONNX protobuf wire format (proto3):
//   field_number << 3 | wire_type
//   wire types: 0=varint, 1=64bit, 2=length-delimited, 5=32bit
//
// ModelProto field numbers (onnx.proto3):
//   7 = graph (GraphProto)
//
// GraphProto field numbers:
//   1 = node (NodeProto repeated)
//   11 = input (ValueInfoProto repeated)
//   12 = output (ValueInfoProto repeated)
//   5 = initializer (TensorProto repeated)
//
// NodeProto field numbers:
//   1 = input (string repeated)
//   2 = output (string repeated)
//   3 = name (string)
//   4 = op_type (string)
//   5 = attribute (AttributeProto repeated)
//
// This parser handles the subset needed for CNN/Transformer inference.

#include "daedalus/parser/onnx_parser.hpp"
#include "daedalus/core/logger.hpp"
#include "daedalus/graph/operator.hpp"

#include <cstring>
#include <fstream>
#include <unordered_map>
#include <string>

namespace daedalus::parser {

// ---- Protobuf wire reader ---------------------------------------------------

struct ProtoReader {
    const std::byte* p;
    const std::byte* end;

    bool at_end() const noexcept { return p >= end; }
    std::size_t remaining() const noexcept { return static_cast<std::size_t>(end - p); }

    // Read a varint (up to 64-bit).
    uint64_t read_varint() {
        uint64_t result = 0;
        int shift = 0;
        while (p < end) {
            uint8_t b = static_cast<uint8_t>(*p++);
            result |= static_cast<uint64_t>(b & 0x7F) << shift;
            if (!(b & 0x80)) break;
            shift += 7;
        }
        return result;
    }

    // Read a length-delimited field (returns a sub-reader).
    ProtoReader read_length_delimited() {
        uint64_t len = read_varint();
        const std::byte* start = p;
        p += len;
        if (p > end) p = end;
        return {start, start + len};
    }

    // Read a raw string.
    std::string read_string() {
        uint64_t len = read_varint();
        std::string s(reinterpret_cast<const char*>(p), len);
        p += std::min<std::size_t>(len, remaining());
        return s;
    }

    // Skip a field of given wire type.
    void skip_field(int wire_type) {
        switch (wire_type) {
            case 0: read_varint(); break;
            case 1: p += 8; break;
            case 2: { uint64_t l=read_varint(); p+=l; break; }
            case 5: p += 4; break;
            default: p = end; // corrupt - stop
        }
    }

    // Parse the next tag: returns {field_number, wire_type}.
    std::pair<uint32_t, int> next_tag() {
        uint64_t tag = read_varint();
        return {static_cast<uint32_t>(tag >> 3), static_cast<int>(tag & 7)};
    }
};

// ---- OpCode mapping ---------------------------------------------------------

graph::OpCode OnnxParser::op_from_string(std::string_view name) noexcept {
    // clang-format off
    static const std::unordered_map<std::string_view, graph::OpCode> kMap = {
        {"Add",             graph::OpCode::Add},
        {"Sub",             graph::OpCode::Sub},
        {"Mul",             graph::OpCode::Mul},
        {"Div",             graph::OpCode::Div},
        {"Neg",             graph::OpCode::Neg},
        {"Abs",             graph::OpCode::Abs},
        {"Sqrt",            graph::OpCode::Sqrt},
        {"Exp",             graph::OpCode::Exp},
        {"Log",             graph::OpCode::Log},
        {"MatMul",          graph::OpCode::MatMul},
        {"Gemm",            graph::OpCode::Gemm},
        {"Conv",            graph::OpCode::Conv},
        {"ConvTranspose",   graph::OpCode::ConvTranspose},
        {"BatchNormalization", graph::OpCode::BatchNorm},
        {"LayerNormalization", graph::OpCode::LayerNorm},
        {"InstanceNormalization", graph::OpCode::InstanceNorm},
        {"GroupNormalization", graph::OpCode::GroupNorm},
        {"Relu",            graph::OpCode::Relu},
        {"Relu6",           graph::OpCode::Relu6},
        {"LeakyRelu",       graph::OpCode::LeakyRelu},
        {"Prelu",           graph::OpCode::Prelu},
        {"Sigmoid",         graph::OpCode::Sigmoid},
        {"Tanh",            graph::OpCode::Tanh},
        {"Gelu",            graph::OpCode::Gelu},
        {"Silu",            graph::OpCode::Silu},
        {"HardSwish",       graph::OpCode::HardSwish},
        {"Softmax",         graph::OpCode::Softmax},
        {"LogSoftmax",      graph::OpCode::LogSoftmax},
        {"ReduceSum",       graph::OpCode::ReduceSum},
        {"ReduceMean",      graph::OpCode::ReduceMean},
        {"ReduceMax",       graph::OpCode::ReduceMax},
        {"ReduceMin",       graph::OpCode::ReduceMin},
        {"ReduceProd",      graph::OpCode::ReduceProd},
        {"MaxPool",         graph::OpCode::MaxPool},
        {"AveragePool",     graph::OpCode::AvgPool},
        {"GlobalAveragePool", graph::OpCode::GlobalAvgPool},
        {"GlobalMaxPool",   graph::OpCode::GlobalMaxPool},
        {"Reshape",         graph::OpCode::Reshape},
        {"Flatten",         graph::OpCode::Flatten},
        {"Transpose",       graph::OpCode::Transpose},
        {"Squeeze",         graph::OpCode::Squeeze},
        {"Unsqueeze",       graph::OpCode::Unsqueeze},
        {"Expand",          graph::OpCode::Expand},
        {"Gather",          graph::OpCode::Gather},
        {"Scatter",         graph::OpCode::Scatter},
        {"Slice",           graph::OpCode::Slice},
        {"Concat",          graph::OpCode::Concat},
        {"Split",           graph::OpCode::Split},
        {"Pad",             graph::OpCode::Pad},
        {"Tile",            graph::OpCode::Tile},
        {"Identity",        graph::OpCode::Identity},
        {"If",              graph::OpCode::If},
        {"Loop",            graph::OpCode::Loop},
        {"Scan",            graph::OpCode::Scan},
    };
    // clang-format on
    auto it = kMap.find(name);
    return it != kMap.end() ? it->second : graph::OpCode::Unknown;
}

// ---- read_node --------------------------------------------------------------

core::Status OnnxParser::read_node(
    const std::byte* data, std::size_t size,
    graph::Graph& graph,
    std::unordered_map<std::string, graph::Value*>& value_map)
{
    ProtoReader r{data, data + size};
    std::string   op_type, node_name;
    std::vector<std::string> inputs, outputs;

    // AttributeProto field numbers: 1=name, 4=f (float), 7=i (int), 8=s (string),
    //   6=floats, 7=ints
    std::unordered_map<std::string, graph::Attribute> attrs;

    while (!r.at_end()) {
        auto [field, wire] = r.next_tag();
        if (wire == 2) {
            auto sub = r.read_length_delimited();
            switch (field) {
                case 1: inputs.push_back(std::string(reinterpret_cast<const char*>(sub.p), sub.remaining())); break;
                case 2: outputs.push_back(std::string(reinterpret_cast<const char*>(sub.p), sub.remaining())); break;
                case 3: node_name = std::string(reinterpret_cast<const char*>(sub.p), sub.remaining()); break;
                case 4: op_type   = std::string(reinterpret_cast<const char*>(sub.p), sub.remaining()); break;
                case 5: {
                    // AttributeProto
                    ProtoReader ar = sub;
                    std::string attr_name;
                    graph::AttributeValue attr_val;
                    bool has_val = false;
                    while (!ar.at_end()) {
                        auto [af, aw] = ar.next_tag();
                        if (aw == 2) {
                            auto as2 = ar.read_length_delimited();
                            if (af == 1) attr_name = std::string(reinterpret_cast<const char*>(as2.p), as2.remaining());
                            else if (af == 8) { attr_val = std::string(reinterpret_cast<const char*>(as2.p), as2.remaining()); has_val=true; }
                            else if (af == 6) { // repeated float
                                std::vector<float> fs;
                                ProtoReader fr=as2;
                                while (!fr.at_end()) { uint32_t raw; std::memcpy(&raw, fr.p, 4); fr.p+=4; float f; std::memcpy(&f,&raw,4); fs.push_back(f); }
                                attr_val = fs; has_val=true;
                            }
                        } else if (aw == 5) { // 32-bit float
                            uint32_t raw; std::memcpy(&raw, ar.p, 4); ar.p+=4;
                            float f; std::memcpy(&f, &raw, 4);
                            if (af == 4) { attr_val = f; has_val=true; }
                        } else if (aw == 0) {
                            uint64_t iv = ar.read_varint();
                            if (af == 7) { attr_val = static_cast<int64_t>(iv); has_val=true; }
                        } else ar.skip_field(aw);
                    }
                    if (has_val && !attr_name.empty())
                        attrs[attr_name] = graph::Attribute{attr_val};
                    break;
                }
                default: break; // ignore unknown sub-fields
            }
        } else if (wire == 0) {
            r.read_varint(); // skip varint
        } else {
            r.skip_field(wire);
        }
    }

    if (op_type.empty()) return core::Status::make_ok(); // skip empty nodes

    auto op = op_from_string(op_type);
    auto* node = graph.create_node(op, node_name.empty() ? op_type : node_name);
    node->attrs() = std::move(attrs);

    for (auto& inp : inputs) {
        if (inp.empty()) continue;
        auto& vptr = value_map[inp];
        if (!vptr) {
            vptr = graph.create_value(inp);
        }
        node->add_input(vptr);
        vptr->add_consumer(node);
    }

    for (auto& out : outputs) {
        if (out.empty()) continue;
        auto& vptr = value_map[out];
        if (!vptr) vptr = graph.create_value(out);
        node->add_output(vptr);
        vptr->set_producer(node);
    }

    return core::Status::make_ok();
}

// ---- read_initializer -------------------------------------------------------

core::Status OnnxParser::read_initializer(
    const std::byte* data, std::size_t size,
    graph::Graph& graph,
    std::unordered_map<std::string, graph::Value*>& value_map)
{
    ProtoReader r{data, data + size};
    std::string name;
    std::vector<int64_t> dims;
    int32_t data_type = 0;

    while (!r.at_end()) {
        auto [field, wire] = r.next_tag();
        if (wire == 2) {
            auto sub = r.read_length_delimited();
            switch (field) {
                case 1: { // dims (repeated int64)
                    ProtoReader dr = sub;
                    while (!dr.at_end()) dims.push_back(static_cast<int64_t>(dr.read_varint()));
                    break;
                }
                case 8: name = std::string(reinterpret_cast<const char*>(sub.p), sub.remaining()); break;
                default: break;
            }
        } else if (wire == 0) {
            uint64_t v = r.read_varint();
            if (field == 2) data_type = static_cast<int32_t>(v);
        } else r.skip_field(wire);
    }

    if (name.empty()) return core::Status::make_ok();

    // Create or get the Value and mark it as a constant graph input
    auto& vptr = value_map[name];
    if (!vptr) vptr = graph.create_value(name);

    core::DataType dt = core::DataType::Float32;
    if (data_type == 6) dt = core::DataType::Int32;
    else if (data_type == 7) dt = core::DataType::Int64;

    vptr->set_type({dt, dt, core::Shape(dims), core::Layout::Unknown});

    // Create a Constant node for this initializer
    auto* const_node = graph.create_node(graph::OpCode::Constant, "init_" + name);
    const_node->add_output(vptr);
    vptr->set_producer(const_node);

    return core::Status::make_ok();
}

// ---- read_value_info --------------------------------------------------------

core::Status OnnxParser::read_value_info(
    const std::byte* data, std::size_t size,
    graph::Graph& graph,
    std::unordered_map<std::string, graph::Value*>& value_map,
    bool is_input, bool is_output)
{
    ProtoReader r{data, data + size};
    std::string name;
    std::vector<int64_t> dims;

    while (!r.at_end()) {
        auto [field, wire] = r.next_tag();
        if (wire == 2) {
            auto sub = r.read_length_delimited();
            switch (field) {
                case 1: name = std::string(reinterpret_cast<const char*>(sub.p), sub.remaining()); break;
                case 2: {
                    // TypeProto
                    ProtoReader tr = sub;
                    while (!tr.at_end()) {
                        auto [tf, tw] = tr.next_tag();
                        if (tw == 2) {
                            auto ts = tr.read_length_delimited();
                            if (tf == 1) {
                                // TensorTypeProto
                                ProtoReader tt = ts;
                                while (!tt.at_end()) {
                                    auto [ttf, ttw] = tt.next_tag();
                                    if (ttw == 2 && ttf == 2) {
                                        // TensorShapeProto
                                        ProtoReader sp = tt.read_length_delimited();
                                        while (!sp.at_end()) {
                                            auto [sf, sw] = sp.next_tag();
                                            if (sw == 2) {
                                                auto dim_sub = sp.read_length_delimited();
                                                // dim value or symbolic
                                                ProtoReader dv = dim_sub;
                                                while (!dv.at_end()) {
                                                    auto [dvf, dvw] = dv.next_tag();
                                                    if (dvw == 0 && dvf == 1) dims.push_back(static_cast<int64_t>(dv.read_varint()));
                                                    else dv.skip_field(dvw);
                                                }
                                            } else sp.skip_field(sw);
                                        }
                                    } else tt.skip_field(ttw);
                                }
                            } else tr.skip_field(tw);
                        } else tr.skip_field(tw);
                    }
                    break;
                }
                default: break;
            }
        } else r.skip_field(wire);
    }

    if (name.empty()) return core::Status::make_ok();

    auto& vptr = value_map[name];
    if (!vptr) vptr = graph.create_value(name);
    if (!dims.empty())
        vptr->type().shape = core::Shape(dims);

    if (is_input  && !vptr->producer()) graph.add_input(vptr);
    if (is_output)                       graph.add_output(vptr);

    return core::Status::make_ok();
}

// ---- read_graph -------------------------------------------------------------

core::Status OnnxParser::read_graph(
    const std::byte* data, std::size_t size,
    graph::Graph& graph)
{
    std::unordered_map<std::string, graph::Value*> value_map;
    ProtoReader r{data, data + size};

    // Two passes: first read initializers to populate constants,
    // then read nodes so their input Values already exist.

    // Pass 1: initializers (field 5)
    {
        ProtoReader r2{data, data + size};
        while (!r2.at_end()) {
            auto [field, wire] = r2.next_tag();
            if (wire == 2) {
                auto sub = r2.read_length_delimited();
                if (field == 5) {
                    DAEDALUS_RETURN_IF_ERROR(read_initializer(sub.p, sub.remaining(), graph, value_map));
                }
            } else r2.skip_field(wire);
        }
    }

    // Pass 2: inputs, nodes, outputs
    while (!r.at_end()) {
        auto [field, wire] = r.next_tag();
        if (wire == 2) {
            auto sub = r.read_length_delimited();
            switch (field) {
                case 1:  DAEDALUS_RETURN_IF_ERROR(read_node(sub.p, sub.remaining(), graph, value_map)); break;
                case 11: DAEDALUS_RETURN_IF_ERROR(read_value_info(sub.p, sub.remaining(), graph, value_map, true, false)); break;
                case 12: DAEDALUS_RETURN_IF_ERROR(read_value_info(sub.p, sub.remaining(), graph, value_map, false, true)); break;
                default: break; // skip unknown
            }
        } else r.skip_field(wire);
    }

    return core::Status::make_ok();
}

// ---- parse_bytes ------------------------------------------------------------

core::Result<std::unique_ptr<graph::Graph>>
OnnxParser::parse_bytes(const std::byte* data, std::size_t size) {
    auto graph = std::make_unique<graph::Graph>("onnx");
    ProtoReader r{data, data + size};

    bool found_graph = false;
    while (!r.at_end()) {
        auto [field, wire] = r.next_tag();
        if (wire == 2) {
            auto sub = r.read_length_delimited();
            if (field == 7) { // ModelProto.graph
                auto st = read_graph(sub.p, sub.remaining(), *graph);
                if (!st.is_ok()) return st;
                found_graph = true;
            }
        } else r.skip_field(wire);
    }

    if (!found_graph)
        return core::Status::parse_error("No graph found in ONNX model");

    DAEDALUS_LOG_INFO("[OnnxParser] Parsed: {} nodes, {} values",
        graph->num_nodes(), graph->num_values());
    return graph;
}

// ---- Public API -------------------------------------------------------------

core::Result<std::unique_ptr<graph::Graph>>
OnnxParser::parse_file(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return core::Status::parse_error("Cannot open: " + path.string());

    auto sz = static_cast<std::size_t>(f.tellg());
    f.seekg(0);
    std::vector<std::byte> buf(sz);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    if (!f) return core::Status::parse_error("Read error: " + path.string());

    return parse_bytes(buf.data(), sz);
}

core::Result<std::unique_ptr<graph::Graph>>
OnnxParser::parse_buffer(const std::vector<std::byte>& data) {
    return parse_bytes(data.data(), data.size());
}

} // namespace daedalus::parser
