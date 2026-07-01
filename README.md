# Daedalus — AI Inference Compiler Engine

**Daedalus** is a from-scratch inference compiler engine written in **C++23**, structured like an industrial compiler (TVM, XLA, TensorRT) — not a simple runtime.

## Architecture

```mermaid
flowchart TD
    FE["ONNX / Buffer\n(OnnxParser)"]

    subgraph IR["SSA IR"]
        direction TB
        GB["GraphBuilder\n(fluent API)"]
        G["Graph · Node · Value · OpCode\nSSA — one producer per Value"]
        GB --> G
    end

    FE --> G

    subgraph Analysis["Static Analysis"]
        SI["ShapeInferenceEngine"]
    end

    G --> SI

    subgraph Opt["Optimizer  —  PassPipeline · run to fixpoint"]
        direction LR
        CF["ConstantFolding"]
        IE["IdentityElimination"]
        AS["AlgebraicSimplification"]
        CSE["CSE"]
        BNF["BatchNormFold"]
        FUS["ConvBnReluFusion"]
        DNE["DeadNodeElimination"]
        LO["LayoutOptimization"]
    end

    SI --> Opt

    subgraph Mem["Memory Planning"]
        direction TB
        LT["Lifetime Analysis\nfirst_use · last_use per Value"]
        COL["Interval Graph Coloring\nO(n log n) sorted-sweep + min-heap"]
        PACK["Offset Packing\n64-byte aligned · contiguous arena"]
        LT --> COL --> PACK
    end

    subgraph Sched["Scheduler"]
        TS["TopologicalScheduler"]
        PS["ParallelScheduler\n(level scheduling · N streams)"]
    end

    Opt --> Mem
    Opt --> Sched

    PACK --> Arena["ArenaAllocator\nbump-pointer · zero malloc at inference"]
    Sched --> EP["ExecutionPlan"]

    subgraph CPU["CPU Backend"]
        KR["KernelRegistry\nFactory · call_once thread-safe"]
        K["Conv · MatMul · Pool\nSoftmax · ElementWise · Reduce"]
        KR --> K
    end

    subgraph RT["Runtime"]
        IS["InferenceSession\nload_onnx · optimise · prepare · run"]
    end

    Arena --> RT
    EP --> RT
    RT --> CPU
```

## Quick start

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DDAEDALUS_BUILD_TESTS=ON           \
      -DDAEDALUS_BUILD_EXAMPLES=ON        \
      -DDAEDALUS_ENABLE_SIMD=ON

cmake --build build -j$(nproc)

ctest --test-dir build --output-on-failure

./build/bin/01_build_graph
./build/bin/02_run_optimizer
./build/bin/03_memory_planning
```

## CMake options

| Option | Default | Description |
|---|---|---|
| `DAEDALUS_BUILD_TESTS` | ON | Unit + integration tests |
| `DAEDALUS_BUILD_EXAMPLES` | ON | Example programs |
| `DAEDALUS_BUILD_BENCHMARKS` | OFF | Google Benchmark targets |
| `DAEDALUS_BUILD_TOOLS` | ON | `daedalus-inspect` CLI |
| `DAEDALUS_ENABLE_SIMD` | ON | AVX2 / AVX-512 |
| `DAEDALUS_ENABLE_OPENMP` | ON | OpenMP parallelism |
| `DAEDALUS_ENABLE_CUDA` | OFF | CUDA backend |
| `DAEDALUS_ENABLE_LTO` | OFF | Link-time optimisation |
| `DAEDALUS_ENABLE_ASAN` | OFF | AddressSanitizer |
| `DAEDALUS_ENABLE_TSAN` | OFF | ThreadSanitizer |

## Key design decisions

**SSA IR.** Every `Value` has exactly one producer `Node`. Graph mutations (`replace_all_uses`, `bypass_node`) maintain this invariant, making transformations composable and safe.

**Pass pipeline.** Each optimisation implements `Pass::run(Graph&) → Result<PassResult>`. A `PassPipeline` runs all passes to fixpoint, following the MLIR/LLVM model. New passes require no changes to existing code.

**Memory planning.** Lifetime analysis computes `[first_use, last_use]` per value in one topological sweep. Buffer slots are assigned via O(n log n) interval graph coloring (sorted sweep + min-heap). Slots are then packed into a contiguous arena with 64-byte alignment. Result: zero dynamic allocations at inference time.

**Kernel registry.** `KernelRegistry` is a thread-safe singleton (Factory pattern, `std::call_once` registration). New kernels are added without touching existing dispatch code (Open/Closed Principle).

**Error propagation.** `Result<T>` / `Status` propagate errors without exceptions. `DAEDALUS_ASSIGN_OR_RETURN` uses `__LINE__`-based name uniquification to compose safely across multiple calls in the same scope.

## Roadmap

- [x] SSA IR graph with cycle-detecting topological sort
- [x] Graph mutation API (`replace_all_uses`, `bypass_node`, `replace_input`)
- [x] O(n log n) interval graph coloring memory planner
- [x] Pass pipeline + 8 built-in passes
- [x] CPU backend with thread-safe kernel registry
- [x] Prototype ONNX parser (hand-rolled protobuf, no generated code)
- [ ] Full ONNX opset coverage (protobuf / flatbuffers)
- [ ] Tensor constant evaluator (real constant folding for weights)
- [ ] Layout transpose insertion / removal pass
- [ ] Conv kernel (Direct, Winograd, im2col+GEMM)
- [ ] CUDA backend (cuBLAS, cuDNN + custom kernels)
- [ ] INT8 quantisation pass (PTQ with calibration)
- [ ] JIT code generation for hot sub-graphs
