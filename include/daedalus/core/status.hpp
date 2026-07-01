#pragma once

// daedalus/core/status.hpp
// Lightweight Result<T, Status> pattern - no exceptions on the hot path.

#include <cstdint>
#include <cassert>
#include <string>
#include <string_view>
#include <variant>

namespace daedalus::core {

// - StatusCode -

enum class StatusCode : uint8_t {
    Ok              = 0,
    InvalidArgument = 1,
    OutOfMemory     = 2,
    NotFound        = 3,
    Unimplemented   = 4,
    InternalError   = 5,
    ParseError      = 6,
    ShapeError      = 7,
    TypeMismatch    = 8,
    UnsupportedOp   = 9,
    RuntimeError    = 10,
};

// - Status -

class Status {
public:
    // Default-constructed = OK
    Status() = default;

    Status(StatusCode code, std::string message)
        : code_(code), message_(std::move(message)) {}

    // - Named constructors -
    [[nodiscard]] static Status make_ok()    noexcept { return {}; }
    [[nodiscard]] static Status invalid_argument(std::string msg) { return {StatusCode::InvalidArgument, std::move(msg)}; }
    [[nodiscard]] static Status out_of_memory(std::string msg)    { return {StatusCode::OutOfMemory,     std::move(msg)}; }
    [[nodiscard]] static Status unimplemented(std::string msg)    { return {StatusCode::Unimplemented,   std::move(msg)}; }
    [[nodiscard]] static Status parse_error(std::string msg)      { return {StatusCode::ParseError,      std::move(msg)}; }
    [[nodiscard]] static Status shape_error(std::string msg)      { return {StatusCode::ShapeError,      std::move(msg)}; }
    [[nodiscard]] static Status internal(std::string msg)         { return {StatusCode::InternalError,   std::move(msg)}; }
    [[nodiscard]] static Status unsupported_op(std::string msg)   { return {StatusCode::UnsupportedOp,   std::move(msg)}; }

    // - Queries -
    [[nodiscard]] bool           is_ok()    const noexcept { return code_ == StatusCode::Ok; }
    [[nodiscard]] bool           is_error() const noexcept { return !is_ok(); }
    [[nodiscard]] StatusCode     code()     const noexcept { return code_; }
    [[nodiscard]] std::string_view message()const noexcept { return message_; }

    explicit operator bool() const noexcept { return is_ok(); }

    [[nodiscard]] std::string to_string() const {
        if (is_ok()) return "OK";
        return "[" + std::to_string(static_cast<int>(code_)) + "] " + message_;
    }

private:
    StatusCode  code_    = StatusCode::Ok;
    std::string message_;
};

// - Result<T> -

template <typename T>
class Result {
public:
    Result(T value) : storage_(std::move(value)) {}   // NOLINT
    Result(Status status) : storage_(std::move(status)) {  // NOLINT
        assert(std::get<Status>(storage_).is_error());
    }

    [[nodiscard]] bool is_ok() const noexcept { return std::holds_alternative<T>(storage_); }

    [[nodiscard]] const T& value() const& { assert(is_ok()); return std::get<T>(storage_); }
    [[nodiscard]]       T& value() &      { assert(is_ok()); return std::get<T>(storage_); }
    [[nodiscard]]       T  value() &&     { assert(is_ok()); return std::move(std::get<T>(storage_)); }

    [[nodiscard]] const Status& status() const& { assert(!is_ok()); return std::get<Status>(storage_); }

    const T& operator*()  const& { return value(); }
    T&       operator*()  &      { return value(); }
    const T* operator->() const  { return &value(); }
    T*       operator->()        { return &value(); }

    explicit operator bool() const noexcept { return is_ok(); }

private:
    std::variant<T, Status> storage_;
};

// - Macros -

#define DAEDALUS_RETURN_IF_ERROR(expr)          \
    do {                                        \
        auto _s = (expr);                       \
        if (!_s.is_ok()) return _s;             \
    } while (false)

// Two-level indirection so __LINE__ is expanded before concatenation.
#define DAEDALUS_DETAIL_CONCAT_IMPL(x, y) x##y
#define DAEDALUS_DETAIL_CONCAT(x, y)      DAEDALUS_DETAIL_CONCAT_IMPL(x, y)

// Unique hidden variable per call site (different lines) — avoids shadowing
// when the same `var` name is used twice in the same scope.
#define DAEDALUS_ASSIGN_OR_RETURN(var, expr)                                   \
    auto DAEDALUS_DETAIL_CONCAT(_r_, __LINE__) = (expr);                       \
    if (!DAEDALUS_DETAIL_CONCAT(_r_, __LINE__).is_ok())                        \
        return DAEDALUS_DETAIL_CONCAT(_r_, __LINE__).status();                 \
    auto& var = DAEDALUS_DETAIL_CONCAT(_r_, __LINE__).value()

} // namespace daedalus::core
