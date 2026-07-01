// tools/inspect.cpp
// daedalus-inspect: CLI tool to load, optimise, and inspect a graph.
// Usage:  daedalus-inspect <model.onnx>  [--no-opt] [--profile]

#include "daedalus/core/logger.hpp"
#include "daedalus/runtime/session.hpp"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: daedalus-inspect <model.onnx> [--no-opt] [--profile]\n";
        return EXIT_FAILURE;
    }

    std::filesystem::path model_path = argv[1];
    bool no_opt  = false;
    bool profile = false;
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--no-opt")  no_opt  = true;
        if (arg == "--profile") profile = true;
    }

    daedalus::runtime::SessionOptions opts;
    opts.optimise        = !no_opt;
    opts.enable_profiler = profile;

    daedalus::runtime::InferenceSession session{opts};

    DAEDALUS_LOG_INFO("Loading: {}", model_path.string());
    auto st = session.load_onnx(model_path);
    if (!st.is_ok()) {
        DAEDALUS_LOG_ERROR("Load failed: {}", st.message());
        return EXIT_FAILURE;
    }

    if (opts.optimise) {
        st = session.optimise();
        if (!st.is_ok()) {
            DAEDALUS_LOG_ERROR("Optimise failed: {}", st.message());
            return EXIT_FAILURE;
        }
    }

    if (auto* g = session.graph()) {
        std::cout << g->debug_string() << "\n";
    }

    if (profile) session.print_profile();

    return EXIT_SUCCESS;
}
