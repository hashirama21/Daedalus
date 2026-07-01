#pragma once
// daedalus/runtime/tensor.hpp
// Runtime Tensor: owns or views a contiguous buffer of typed data.
// Used to pass data in and out of InferenceSession::run().

#include "daedalus/core/shape.hpp"
#include "daedalus/core/status.hpp"
#include "daedalus/core/types.hpp"

#include <cstddef>
#include <cstring>
#include <memory>
#include <span>

namespace daedalus::runtime {

// ---- Tensor -----------------------------------------------------------------
class Tensor {
public:
    Tensor() = default;

    // Owning constructor: allocates aligned storage.
    Tensor(core::Shape shape, core::DataType dtype)
        : shape_(std::move(shape)), dtype_(dtype)
    {
        auto ne = shape_.num_elements();
        if (ne) {
            bytes_ = *ne * core::size_of(dtype_);
            data_  = std::make_unique<std::byte[]>(bytes_);
            std::memset(data_.get(), 0, bytes_);
        }
    }

    // Non-owning view over external memory (e.g. arena).
    static Tensor view(void* ptr, core::Shape shape, core::DataType dtype) {
        Tensor t;
        t.shape_    = std::move(shape);
        t.dtype_    = dtype;
        t.view_ptr_ = ptr;
        auto ne = t.shape_.num_elements();
        t.bytes_ = ne ? (*ne * core::size_of(dtype)) : 0;
        return t;
    }

    // ---- Accessors ----------------------------------------------------------
    [[nodiscard]] void*       data()      noexcept { return view_ptr_ ? view_ptr_ : data_.get(); }
    [[nodiscard]] const void* data() const noexcept { return view_ptr_ ? view_ptr_ : data_.get(); }

    template <typename T> [[nodiscard]] T*       data_as()       noexcept { return static_cast<T*>(data()); }
    template <typename T> [[nodiscard]] const T* data_as() const noexcept { return static_cast<const T*>(data()); }

    template <typename T>
    [[nodiscard]] std::span<T> span() noexcept {
        auto ne = shape_.num_elements();
        return ne ? std::span<T>(data_as<T>(), *ne) : std::span<T>{};
    }

    [[nodiscard]] const core::Shape&  shape()      const noexcept { return shape_; }
    [[nodiscard]] core::DataType      dtype()      const noexcept { return dtype_; }
    [[nodiscard]] std::size_t         num_bytes()  const noexcept { return bytes_; }
    [[nodiscard]] bool                is_valid()   const noexcept { return data() != nullptr; }

    [[nodiscard]] std::optional<std::size_t> num_elements() const noexcept {
        return shape_.num_elements();
    }

    // ---- Fill helpers -------------------------------------------------------
    void fill_zero() { if (data()) std::memset(data(), 0, bytes_); }

    void fill_f32(float val) {
        auto* p = data_as<float>();
        auto ne = shape_.num_elements();
        if (p && ne) for (std::size_t i = 0; i < *ne; ++i) p[i] = val;
    }

    // ---- Copy ---------------------------------------------------------------
    [[nodiscard]] core::Status copy_from(const Tensor& other) {
        if (other.bytes_ != bytes_)
            return core::Status::invalid_argument("Tensor size mismatch in copy_from");
        if (data() && other.data()) std::memcpy(data(), other.data(), bytes_);
        return core::Status::make_ok();
    }

private:
    core::Shape             shape_;
    core::DataType          dtype_    = core::DataType::Float32;
    std::size_t             bytes_    = 0;
    std::unique_ptr<std::byte[]> data_;
    void*                   view_ptr_ = nullptr;
};

} // namespace daedalus::runtime
