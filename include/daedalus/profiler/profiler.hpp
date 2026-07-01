#pragma once

// daedalus/profiler/profiler.hpp
// RAII-based profiler: records wall-clock time per operator.
// Outputs a sorted timeline at the end of inference.

#include "daedalus/graph/operator.hpp"

#include <chrono>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <iostream>
#include <iomanip>

namespace daedalus::profiler {

// - Event -

struct Event {
    std::string name;
    double      elapsed_us = 0.0;
};

// - ScopedTimer -

class ScopedTimer {
    using Clock = std::chrono::steady_clock;
public:
    explicit ScopedTimer(double& dest)
        : dest_(dest), start_(Clock::now()) {}

    ~ScopedTimer() {
        auto end = Clock::now();
        dest_ = std::chrono::duration<double, std::micro>(end - start_).count();
    }

private:
    double&                            dest_;
    std::chrono::steady_clock::time_point start_;
};

// - Profiler -

class Profiler {
public:
    void reset() { events_.clear(); }

    // Record an event with a known duration.
    void record(std::string name, double elapsed_us) {
        events_.push_back({std::move(name), elapsed_us});
    }

    // Print a human-readable summary sorted by elapsed time (descending).
    void print_summary(std::ostream& out = std::cout) const {
        auto sorted = events_;
        std::sort(sorted.begin(), sorted.end(),
                  [](const Event& a, const Event& b) {
                      return a.elapsed_us > b.elapsed_us;
                  });

        double total = 0.0;
        for (auto& e : events_) total += e.elapsed_us;

        out << "\n- Daedalus profiler summary -\n";
        out << std::left << std::setw(36) << "Op"
            << std::right << std::setw(10) << "us"
            << std::right << std::setw(8)  << "%\n";
        out << std::string(56, '-') << "\n";

        for (auto& e : sorted) {
            double pct = total > 0 ? (e.elapsed_us / total * 100.0) : 0.0;
            out << std::left  << std::setw(36) << e.name
                << std::right << std::setw(10) << std::fixed << std::setprecision(1) << e.elapsed_us
                << std::right << std::setw(7)  << std::fixed << std::setprecision(1) << pct << "%\n";
        }

        out << std::string(56, '-') << "\n";
        out << std::left  << std::setw(36) << "TOTAL"
            << std::right << std::setw(10) << std::fixed << std::setprecision(1) << total << "\n\n";
    }

    [[nodiscard]] const std::vector<Event>& events() const noexcept { return events_; }

private:
    std::vector<Event> events_;
};

} // namespace daedalus::profiler
