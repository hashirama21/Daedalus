// daedalus/parser/onnx_parser.cpp
// Lightweight ONNX protobuf parser - no external libprotobuf needed.
//
// ONNX protobuf wire format:
//   tag = field_number << 3 | wire_type
//   wire types: 0=varint, 1=64bit, 2=length-delimited, 5=32bit
//
// Field numbers (onnx.proto):
//   ModelProto:     7=graph
//   GraphProto:     1=node, 5=initializer, 11=input, 12=output
//   NodeProto:      1=input, 2=output, 3=name, 4=op_type, 5=attribute
//   AttributeProto: 1=name, 2=f, 3=i, 4=s, 7=floats, 8=ints, 20=type
//   TensorProto:    1=dims, 2=data_type, 4=float_data, 5=int32_data,
//                   7=int64_data, 8=name, 9=raw_data
//
// This parser handles the subset needed for CNN/Transformer inference.

#include "daedalus/parser/onnx_parser.hpp"
#include "daedalus/core/logger.hpp"
#include "daedalus/graph/operator.hpp"

#include <bit>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>

namespace daedalus::parser {

namespace {

// ---- Protobuf wire reader ---------------------------------------------------
// All reads are bounds-checked; any truncation or malformed field clears `ok`
// and pins the cursor to `end` so parsing stops instead of reading past the
// buffer.

struct ProtoReader {
    const std::byte* p   = nullptr;
    const std::byte* end = nullptr;
    bool             ok  = true;

    [[nodiscard]] bool at_end() const noexcept { return p >= end; }
    [[nodiscard]] std::size_t remaining() const noexcept {
        return at_end() ? 0 : static_cast<std::size_t>(end - p);
    }

    void fail() noexcept { ok = false; p = end; }

    uint64_t read_varint() {
        uint64_t result = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            if (at_end()) { fail(); return 0; }
            const auto b = static_cast<uint8_t>(*p++);
            result |= static_cast<uint64_t>(b & 0x7F) << shift;
            if (!(b & 0x80)) return result;
        }
        fail();  // varint longer than 10 bytes
        return 0;
    }

    ProtoReader read_length_delimited() {
        const uint64_t len = read_varint();
        if (!ok || len > remaining()) { fail(); return {end, end, false}; }
        const std::byte* start = p;
        p += len;
        return {start, start + len, true};
    }

    [[nodiscard]] std::string as_string() const {
        return {reinterpret_cast<const char*>(p), remaining()};
    }

    float read_fixed32_float() {
        if (remaining() < 4) { fail(); return 0.0f; }
        uint32_t raw;
        std::memcpy(&raw, p, 4);
        p += 4;
        return std::bit_cast<float>(raw);
    }

    void skip_bytes(std::size_t n) {
        if (n > remaining()) fail();
        else p += n;
    }

    void skip_field(int wire_type) {
        switch (wire_type) {
            case 0: read_varint(); break;
            case 1: skip_bytes(8); break;
            case 2: read_length_delimited(); break;
            case 5: skip_bytes(4); break;
            default: fail();  // wire types 3/4 (groups) are not used by ONNX
        }
    }

    std::pair<uint32_t, int> next_tag() {
        const uint64_t tag = read_varint();
        return {static_cast<uint32_t>(tag >> 3), static_cast<int>(tag & 7)};
    }
};

std::vector<float> read_packed_floats(ProtoReader r) {
    std::vector<float> out;
    out.reserve(r.remaining() / 4);
    while (!r.at_end() && r.ok) out.push_back(r.read_fixed32_float());
    return out;
}

std::vector<int64_t> read_packed_varints(ProtoReader r) {
    std::vector<int64_t> out;
    while (!r.at_end() && r.ok) out.push_back(static_cast<int64_t>(r.read_varint()));
    return out;
}

core::DataType dtype_from_onnx(int32_t onnx_type) noexcept {
    switch (onnx_type) {
        case 1:  return core::DataType::Float32;
        case 2:  return core::DataType::UInt8;
        case 3:  return core::DataType::Int8;
        case 6:  return core::DataType::Int32;
        case 7:  return core::DataType::Int64;
        case 9:  return core::DataType::Bool;
        case 10: return core::DataType::Float16;
        case 11: return core::DataType::Float64;
        default: return core::DataType::Unknown;
    }
}

template <typename T, typename Src>
std::vector<std::byte> to_bytes(const std::vector<Src>& src) {
    std::vector<std::byte> out(src.size() * sizeof(T));
    for (std::size_t i = 0; i < src.size(); ++i) {
        const T v = static_cast<T>(src[i]);
        std::memcpy(out.data() + i * sizeof(T), &v, sizeof(T));
    }
    return out;
}

} // namespace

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

namespace {

// AttributeProto: 1=name, 2=f, 3=i, 4=s, 7=floats, 8=ints, 20=type.
// Repeated scalars appear packed (wire 2) or unpacked depending on the writer;
// both encodings are accepted.
core::Status read_attribute(ProtoReader r,
                            std::string& name, graph::AttributeValue& value,
                            bool& has_value)
{
    std::optional<float>    f;
    std::optional<int64_t>  i;
    std::optional<std::string> s;
    std::vector<float>      floats;
    std::vector<int64_t>    ints;
    int64_t type = 0;

    while (!r.at_end() && r.ok) {
        auto [field, wire] = r.next_tag();
        if (!r.ok) break;
        if (wire == 2) {
            auto sub = r.read_length_delimited();
            switch (field) {
                case 1: name = sub.as_string(); break;
                case 4: s = sub.as_string(); break;
                case 7: {
                    auto fs = read_packed_floats(sub);
                    floats.insert(floats.end(), fs.begin(), fs.end());
                    break;
                }
                case 8: {
                    auto is = read_packed_varints(sub);
                    ints.insert(ints.end(), is.begin(), is.end());
                    break;
                }
                default: break;
            }
        } else if (wire == 5) {
            const float v = r.read_fixed32_float();
            if (field == 2)      f = v;
            else if (field == 7) floats.push_back(v);
        } else if (wire == 0) {
            const auto v = static_cast<int64_t>(r.read_varint());
            if (field == 3)       i = v;
            else if (field == 8)  ints.push_back(v);
            else if (field == 20) type = v;
        } else {
            r.skip_field(wire);
        }
    }
    if (!r.ok) return core::Status::parse_error("Truncated AttributeProto");

    // AttributeType enum: 1=FLOAT, 2=INT, 3=STRING, 6=FLOATS, 7=INTS.
    has_value = true;
    switch (type) {
        case 1: if (f) { value = *f; return core::Status::make_ok(); } break;
        case 2: if (i) { value = *i; return core::Status::make_ok(); } break;
        case 3: if (s) { value = std::move(*s); return core::Status::make_ok(); } break;
        case 6: value = std::move(floats); return core::Status::make_ok();
        case 7: value = std::move(ints);   return core::Status::make_ok();
        default: break;
    }
    if (f)                  value = *f;
    else if (i)             value = *i;
    else if (s)             value = std::move(*s);
    else if (!floats.empty()) value = std::move(floats);
    else if (!ints.empty())   value = std::move(ints);
    else has_value = false;
    return core::Status::make_ok();
}

} // namespace

core::Status OnnxParser::read_node(
    const std::byte* data, std::size_t size,
    graph::Graph& graph,
    std::unordered_map<std::string, graph::Value*>& value_map)
{
    ProtoReader r{data, data + size};
    std::string op_type, node_name;
    std::vector<std::string> inputs, outputs;
    std::unordered_map<std::string, graph::Attribute> attrs;

    while (!r.at_end() && r.ok) {
        auto [field, wire] = r.next_tag();
        if (!r.ok) break;
        if (wire == 2) {
            auto sub = r.read_length_delimited();
            switch (field) {
                case 1: inputs.push_back(sub.as_string()); break;
                case 2: outputs.push_back(sub.as_string()); break;
                case 3: node_name = sub.as_string(); break;
                case 4: op_type   = sub.as_string(); break;
                case 5: {
                    std::string attr_name;
                    graph::AttributeValue attr_val;
                    bool has_val = false;
                    DAEDALUS_RETURN_IF_ERROR(
                        read_attribute(sub, attr_name, attr_val, has_val));
                    if (has_val && !attr_name.empty())
                        attrs[attr_name] = graph::Attribute{std::move(attr_val)};
                    break;
                }
                default: break;
            }
        } else {
            r.skip_field(wire);
        }
    }
    if (!r.ok) return core::Status::parse_error("Truncated NodeProto");

    if (op_type.empty()) return core::Status::make_ok(); // skip empty nodes

    auto op = op_from_string(op_type);
    auto* node = graph.create_node(op, node_name.empty() ? op_type : node_name);
    node->attrs() = std::move(attrs);

    for (auto& inp : inputs) {
        if (inp.empty()) continue;
        auto& vptr = value_map[inp];
        if (!vptr) vptr = graph.create_value(inp);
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
    std::string          name;
    std::vector<int64_t> dims;
    int32_t              data_type = 0;
    std::vector<std::byte> raw;
    std::vector<float>     float_data;
    std::vector<int64_t>   int_data;

    while (!r.at_end() && r.ok) {
        auto [field, wire] = r.next_tag();
        if (!r.ok) break;
        if (wire == 2) {
            auto sub = r.read_length_delimited();
            switch (field) {
                case 1: {
                    auto ds = read_packed_varints(sub);
                    dims.insert(dims.end(), ds.begin(), ds.end());
                    break;
                }
                case 4: {
                    auto fs = read_packed_floats(sub);
                    float_data.insert(float_data.end(), fs.begin(), fs.end());
                    break;
                }
                case 5:
                case 7: {
                    auto is = read_packed_varints(sub);
                    int_data.insert(int_data.end(), is.begin(), is.end());
                    break;
                }
                case 8: name = sub.as_string(); break;
                case 9: raw.assign(sub.p, sub.p + sub.remaining()); break;
                default: break;
            }
        } else if (wire == 0) {
            const uint64_t v = r.read_varint();
            switch (field) {
                case 1: dims.push_back(static_cast<int64_t>(v)); break;
                case 2: data_type = static_cast<int32_t>(v); break;
                default: break;
            }
        } else if (wire == 5) {
            const float v = r.read_fixed32_float();
            if (field == 4) float_data.push_back(v);
        } else {
            r.skip_field(wire);
        }
    }
    if (!r.ok) return core::Status::parse_error("Truncated TensorProto");
    if (name.empty()) return core::Status::make_ok();

    const core::DataType dt = dtype_from_onnx(data_type);
    if (dt == core::DataType::Unknown)
        return core::Status::parse_error(
            "Initializer '" + name + "': unsupported ONNX data type " +
            std::to_string(data_type));

    std::vector<std::byte> bytes;
    if (!raw.empty()) {
        bytes = std::move(raw);
    } else if (!float_data.empty()) {
        bytes = to_bytes<float>(float_data);
    } else if (!int_data.empty()) {
        if (dt == core::DataType::Int32)      bytes = to_bytes<int32_t>(int_data);
        else if (dt == core::DataType::Int64) bytes = to_bytes<int64_t>(int_data);
        else                                  bytes = to_bytes<int64_t>(int_data);
    }

    core::Shape shape(dims);
    if (auto ne = shape.num_elements()) {
        const std::size_t expected = *ne * core::size_of(dt);
        if (!bytes.empty() && bytes.size() != expected)
            return core::Status::parse_error(
                "Initializer '" + name + "': data size " + std::to_string(bytes.size()) +
                " != expected " + std::to_string(expected) + " bytes");
    }

    auto& vptr = value_map[name];
    if (!vptr) vptr = graph.create_value(name);
    vptr->set_type({dt, dt, std::move(shape), core::Layout::Linear});
    if (!bytes.empty()) vptr->set_constant_data(std::move(bytes));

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
    bool has_shape = false;

    // ValueInfoProto: 1=name, 2=type (TypeProto).
    // TypeProto: 1=tensor_type; TensorTypeProto: 2=shape (TensorShapeProto);
    // TensorShapeProto: 1=dim; Dimension: 1=dim_value, 2=dim_param (symbolic).
    while (!r.at_end() && r.ok) {
        auto [field, wire] = r.next_tag();
        if (!r.ok) break;
        if (wire == 2) {
            auto sub = r.read_length_delimited();
            if (field == 1) {
                name = sub.as_string();
            } else if (field == 2) {
                ProtoReader tr = sub;
                while (!tr.at_end() && tr.ok) {
                    auto [tf, tw] = tr.next_tag();
                    if (tw == 2 && tf == 1) {
                        ProtoReader tt = tr.read_length_delimited();
                        while (!tt.at_end() && tt.ok) {
                            auto [ttf, ttw] = tt.next_tag();
                            if (ttw == 2 && ttf == 2) {
                                has_shape = true;
                                ProtoReader sp = tt.read_length_delimited();
                                while (!sp.at_end() && sp.ok) {
                                    auto [sf, sw] = sp.next_tag();
                                    if (sw == 2 && sf == 1) {
                                        ProtoReader dv = sp.read_length_delimited();
                                        int64_t dim = core::kDynamic;
                                        while (!dv.at_end() && dv.ok) {
                                            auto [dvf, dvw] = dv.next_tag();
                                            if (dvw == 0 && dvf == 1)
                                                dim = static_cast<int64_t>(dv.read_varint());
                                            else dv.skip_field(dvw);
                                        }
                                        dims.push_back(dim);
                                    } else sp.skip_field(sw);
                                }
                            } else tt.skip_field(ttw);
                        }
                    } else tr.skip_field(tw);
                }
            }
        } else {
            r.skip_field(wire);
        }
    }
    if (!r.ok) return core::Status::parse_error("Truncated ValueInfoProto");
    if (name.empty()) return core::Status::make_ok();

    auto& vptr = value_map[name];
    if (!vptr) vptr = graph.create_value(name);
    if (has_shape)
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

    // Pass 1: initializers (field 5), so node inputs resolve to constants.
    {
        ProtoReader r{data, data + size};
        while (!r.at_end() && r.ok) {
            auto [field, wire] = r.next_tag();
            if (!r.ok) break;
            if (wire == 2) {
                auto sub = r.read_length_delimited();
                if (field == 5)
                    DAEDALUS_RETURN_IF_ERROR(
                        read_initializer(sub.p, sub.remaining(), graph, value_map));
            } else r.skip_field(wire);
        }
        if (!r.ok) return core::Status::parse_error("Truncated GraphProto");
    }

    // Pass 2: inputs, nodes, outputs.
    ProtoReader r{data, data + size};
    while (!r.at_end() && r.ok) {
        auto [field, wire] = r.next_tag();
        if (!r.ok) break;
        if (wire == 2) {
            auto sub = r.read_length_delimited();
            switch (field) {
                case 1:  DAEDALUS_RETURN_IF_ERROR(read_node(sub.p, sub.remaining(), graph, value_map)); break;
                case 11: DAEDALUS_RETURN_IF_ERROR(read_value_info(sub.p, sub.remaining(), graph, value_map, true, false)); break;
                case 12: DAEDALUS_RETURN_IF_ERROR(read_value_info(sub.p, sub.remaining(), graph, value_map, false, true)); break;
                default: break;
            }
        } else r.skip_field(wire);
    }
    if (!r.ok) return core::Status::parse_error("Truncated GraphProto");

    return core::Status::make_ok();
}

// ---- parse_bytes ------------------------------------------------------------

core::Result<std::unique_ptr<graph::Graph>>
OnnxParser::parse_bytes(const std::byte* data, std::size_t size) {
    auto graph = std::make_unique<graph::Graph>("onnx");
    ProtoReader r{data, data + size};

    bool found_graph = false;
    while (!r.at_end() && r.ok) {
        auto [field, wire] = r.next_tag();
        if (!r.ok) break;
        if (wire == 2) {
            auto sub = r.read_length_delimited();
            if (field == 7) { // ModelProto.graph
                auto st = read_graph(sub.p, sub.remaining(), *graph);
                if (!st.is_ok()) return st;
                found_graph = true;
            }
        } else r.skip_field(wire);
    }
    if (!r.ok)
        return core::Status::parse_error("Truncated or corrupt ONNX model");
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
