#pragma once

// daedalus/core/shape.hpp
// Tensor shape supporting both concrete and symbolic (dynamic) dimensions.

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace daedalus::core {

// Sentinel value representing a dynamic (unknown at compile-time) dimension.
inline constexpr int64_t kDynamic = -1;

// - Shape -

class Shape {
public:
    Shape() = default;

    explicit Shape(std::initializer_list<int64_t> dims)
        : dims_(dims) {}

    explicit Shape(std::vector<int64_t> dims)
        : dims_(std::move(dims)) {}

    explicit Shape(std::span<const int64_t> dims)
        : dims_(dims.begin(), dims.end()) {}

    // - Accessors -

    [[nodiscard]] std::size_t rank() const noexcept { return dims_.size(); }
    [[nodiscard]] bool        empty() const noexcept { return dims_.empty(); }
    [[nodiscard]] bool        is_scalar() const noexcept { return dims_.empty(); }

    [[nodiscard]] int64_t operator[](std::size_t i) const {
        assert(i < dims_.size());
        return dims_[i];
    }

    [[nodiscard]] int64_t& operator[](std::size_t i) {
        assert(i < dims_.size());
        return dims_[i];
    }

    [[nodiscard]] const std::vector<int64_t>& dims() const noexcept { return dims_; }

    // - Dynamic dimension checks -

    [[nodiscard]] bool is_dynamic(std::size_t i) const {
        return dims_[i] == kDynamic;
    }

    [[nodiscard]] bool fully_static() const noexcept {
        return std::none_of(dims_.begin(), dims_.end(),
                            [](int64_t d) { return d == kDynamic; });
    }

    [[nodiscard]] bool has_dynamic_dims() const noexcept {
        return !fully_static();
    }

    // - Element count -

    // Returns nullopt if any dimension is dynamic.
    [[nodiscard]] std::optional<std::size_t> num_elements() const noexcept {
        if (has_dynamic_dims()) return std::nullopt;
        if (dims_.empty()) return 1UZ;  // scalar
        return static_cast<std::size_t>(
            std::reduce(dims_.begin(), dims_.end(), int64_t{1}, std::multiplies<>{}));
    }

    // - Mutation -

    void set_dim(std::size_t i, int64_t value) { dims_[i] = value; }

    Shape with_batch(int64_t batch) const {
        Shape s = *this;
        if (!s.dims_.empty()) s.dims_[0] = batch;
        return s;
    }

    // - Comparison -

    [[nodiscard]] bool operator==(const Shape& other) const noexcept {
        return dims_ == other.dims_;
    }
    [[nodiscard]] bool operator!=(const Shape& other) const noexcept {
        return !(*this == other);
    }

    // - String representation -

    [[nodiscard]] std::string to_string() const {
        std::string s = "[";
        for (std::size_t i = 0; i < dims_.size(); ++i) {
            if (i) s += ", ";
            if (dims_[i] == kDynamic) s += "?";
            else s += std::to_string(dims_[i]);
        }
        s += "]";
        return s;
    }

    // - Iterators -

    auto begin() const noexcept { return dims_.begin(); }
    auto end()   const noexcept { return dims_.end(); }

private:
    std::vector<int64_t> dims_;
};

// - Static factories -

[[nodiscard]] inline Shape scalar_shape() { return Shape{}; }
[[nodiscard]] inline Shape dynamic_batch(std::initializer_list<int64_t> spatial) {
    std::vector<int64_t> dims{kDynamic};
    dims.insert(dims.end(), spatial.begin(), spatial.end());
    return Shape{dims};
}

// - Broadcasting (ONNX / NumPy multidirectional semantics) -
// Shapes are right-aligned; each dimension pair must be equal or contain a 1.
// A dynamic dimension paired with anything but 1 stays dynamic.
// Returns nullopt when the shapes are incompatible.
[[nodiscard]] inline std::optional<Shape> broadcast_shapes(const Shape& a, const Shape& b) {
    const std::size_t rank = std::max(a.rank(), b.rank());
    std::vector<int64_t> dims(rank, 1);
    for (std::size_t i = 0; i < rank; ++i) {
        const int64_t da = i < a.rank() ? a[a.rank() - 1 - i] : 1;
        const int64_t db = i < b.rank() ? b[b.rank() - 1 - i] : 1;
        int64_t d = 0;
        if (da == db)      d = da;
        else if (da == 1)  d = db;
        else if (db == 1)  d = da;
        else if (da == kDynamic || db == kDynamic) d = kDynamic;
        else return std::nullopt;
        dims[rank - 1 - i] = d;
    }
    return Shape(std::move(dims));
}

} // namespace daedalus::core
