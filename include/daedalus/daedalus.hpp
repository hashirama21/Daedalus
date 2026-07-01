#pragma once
// daedalus/daedalus.hpp
// Public umbrella header - include this to get the full Daedalus API.

// Core
#include "daedalus/core/core.hpp"

// IR
#include "daedalus/graph/builder.hpp"
#include "daedalus/graph/graph.hpp"
#include "daedalus/graph/node.hpp"
#include "daedalus/graph/operator.hpp"
#include "daedalus/graph/value.hpp"

// Parser
#include "daedalus/parser/onnx_parser.hpp"

// Analysis
#include "daedalus/analysis/analysis.hpp"

// Optimizer
#include "daedalus/optimizer/pipeline.hpp"
#include "daedalus/optimizer/passes/algebraic_simplification.hpp"
#include "daedalus/optimizer/passes/bn_fold.hpp"
#include "daedalus/optimizer/passes/constant_folding.hpp"
#include "daedalus/optimizer/passes/conv_bn_relu_fusion.hpp"
#include "daedalus/optimizer/passes/cse.hpp"
#include "daedalus/optimizer/passes/dead_node_elimination.hpp"
#include "daedalus/optimizer/passes/identity_elimination.hpp"
#include "daedalus/optimizer/passes/layout_optimization.hpp"

// Memory
#include "daedalus/memory/arena.hpp"
#include "daedalus/memory/planner.hpp"

// Scheduler
#include "daedalus/scheduler/scheduler.hpp"

// CPU backend
#include "daedalus/cpu/backend.hpp"
#include "daedalus/cpu/kernels/conv.hpp"
#include "daedalus/cpu/kernels/elementwise.hpp"
#include "daedalus/cpu/kernels/matmul.hpp"
#include "daedalus/cpu/kernels/pooling.hpp"
#include "daedalus/cpu/kernels/reduce.hpp"
#include "daedalus/cpu/kernels/softmax.hpp"

// Profiler
#include "daedalus/profiler/profiler.hpp"

// Runtime
#include "daedalus/runtime/tensor.hpp"
#include "daedalus/runtime/session.hpp"
