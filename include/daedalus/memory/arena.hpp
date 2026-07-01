#pragma once

// daedalus/memory/arena.hpp
// A bump-pointer arena allocator.
// Pre-allocates a large contiguous block; individual allocations are O(1).
// Zero deallocations during inference - the entire arena is freed at once.

#include "daedalus/core/status.hpp"

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <cassert>
#include <new>

namespace daedalus::memory {

// - ArenaAllocator -

class ArenaAllocator {
public:
    static constexpr std::size_t kDefaultAlignment = 64;  // cache-line aligned

    explicit ArenaAllocator(std::size_t capacity)
        : capacity_(capacity)
    {
        // Allocate aligned memory.
        storage_ = static_cast<std::byte*>(
            std::aligned_alloc(kDefaultAlignment, capacity));
        if (!storage_) throw std::bad_alloc{};
        std::memset(storage_, 0, capacity);
    }

    ~ArenaAllocator() {
        std::free(storage_);
    }

    // Non-copyable, movable.
    ArenaAllocator(const ArenaAllocator&)            = delete;
    ArenaAllocator& operator=(const ArenaAllocator&) = delete;

    ArenaAllocator(ArenaAllocator&& other) noexcept
        : storage_(other.storage_), capacity_(other.capacity_), offset_(other.offset_) {
        other.storage_ = nullptr;
    }

    // - Allocation -

    // Returns a pointer aligned to `alignment` bytes, or nullptr on OOM.
    [[nodiscard]] void* allocate(std::size_t bytes,
                                  std::size_t alignment = kDefaultAlignment) noexcept
    {
        const std::size_t aligned_offset = align_up(offset_, alignment);
        if (aligned_offset + bytes > capacity_) return nullptr;
        void* ptr = storage_ + aligned_offset;
        offset_   = aligned_offset + bytes;
        ++num_allocs_;
        return ptr;
    }

    // Typed helper.
    template <typename T>
    [[nodiscard]] T* allocate_typed(std::size_t count) noexcept {
        return static_cast<T*>(allocate(sizeof(T) * count, alignof(T)));
    }

    // - Reset (without freeing the backing store) -
    void reset() noexcept {
        offset_     = 0;
        num_allocs_ = 0;
    }

    // - Placement at explicit offset (for MemoryPlan integration) -
    [[nodiscard]] void* at(std::size_t offset) noexcept {
        assert(offset < capacity_);
        return storage_ + offset;
    }

    // - Statistics -
    [[nodiscard]] std::size_t capacity()    const noexcept { return capacity_; }
    [[nodiscard]] std::size_t used()        const noexcept { return offset_; }
    [[nodiscard]] std::size_t available()   const noexcept { return capacity_ - offset_; }
    [[nodiscard]] std::size_t num_allocs()  const noexcept { return num_allocs_; }

private:
    static std::size_t align_up(std::size_t v, std::size_t a) noexcept {
        return (v + a - 1) & ~(a - 1);
    }

    std::byte*  storage_    = nullptr;
    std::size_t capacity_   = 0;
    std::size_t offset_     = 0;
    std::size_t num_allocs_ = 0;
};

} // namespace daedalus::memory
