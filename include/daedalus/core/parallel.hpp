#pragma once

// daedalus/core/parallel.hpp
// Minimal fork-join helper. Splits [0, total) into contiguous ranges and
// runs fn(begin, end) on worker std::jthreads; the calling thread executes
// the first range. `grain` is the minimum item count per worker so small
// workloads never pay thread overhead. num_threads == 0 means "use the
// hardware concurrency"; num_threads <= 1 runs inline.

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

namespace daedalus::core {

template <typename Fn>
void parallel_for(std::size_t total, std::size_t grain, int num_threads, Fn&& fn) {
    if (total == 0) return;
    grain = std::max<std::size_t>(grain, 1);

    const std::size_t hw = std::max<std::size_t>(std::thread::hardware_concurrency(), 1);
    std::size_t n = num_threads == 0 ? hw
                  : num_threads < 0  ? 1
                                     : static_cast<std::size_t>(num_threads);
    n = std::min({n, hw, total / grain});
    if (n <= 1) {
        fn(std::size_t{0}, total);
        return;
    }

    const std::size_t chunk = (total + n - 1) / n;
    std::vector<std::thread> workers;
    workers.reserve(n - 1);
    for (std::size_t t = 1; t < n; ++t) {
        const std::size_t begin = t * chunk;
        const std::size_t end   = std::min(total, begin + chunk);
        if (begin >= end) break;
        workers.emplace_back([&fn, begin, end] { fn(begin, end); });
    }
    fn(std::size_t{0}, std::min(chunk, total));
    for (auto& w : workers) w.join();
}

} // namespace daedalus::core
