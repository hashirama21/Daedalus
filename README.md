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
        SI["ShapeInferenceEngine\nbroadcasting · batched MatMul · shape ops"]
    end

    G --> SI

    subgraph Opt["Optimizer  —  PassPipeline · run to fixpoint"]
        direction LR
        CF["ConstantFolding\n(tensor evaluator, injected CPU kernels)"]
        IE["IdentityElimination"]
        AS["AlgebraicSimplification"]
        CSE["CSE"]
        DNE["DeadNodeElimination"]
        FUS["ConvBnReluFusion"]
        BNF["BatchNormFold"]
        LO["LayoutOptimization (opt-in)"]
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

    PACK --> Arena["ArenaAllocator\nbump-pointer · reserved prefix for planned tensors\nconstants bound to their own storage"]
    Sched --> EP["ExecutionPlan"]

    subgraph CPU["CPU Backend"]
        KR["KernelRegistry\nFactory · call_once thread-safe"]
        K["Conv / FusedConvBnRelu · BatchNorm · LayerNorm\nMatMul (batched) · Gemm · Softmax · Reduce · Pool\nElementWise + activations (broadcast, AVX2, threaded)\nTranspose · Concat · Slice · Pad · Gather · Split · Copy"]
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
./build/bin/04_full_inference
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

**Pass pipeline.** Each optimisation implements `Pass::run(Graph&) → Result<PassResult>`. A `PassPipeline` runs all passes to fixpoint, following the MLIR/LLVM model. The default session pipeline: ConstantFolding (tensor evaluator), IdentityElimination, AlgebraicSimplification, CSE, ConvBnReluFusion, BatchNormFold, DeadNodeElimination. Fused nodes carry the BN parameters as extra inputs and the Conv kernel applies the per-channel affine (and ReLU clamp) in the same pass over the output. LayoutOptimization stays opt-in until transpose insertion lands.

**Memory planning.** Lifetime analysis computes `[first_use, last_use]` per value in one topological sweep. Buffer slots are assigned via O(n log n) interval graph coloring (sorted sweep + min-heap). Slots are then packed into a contiguous arena with 64-byte alignment. Constant values (weights) are bound directly to their own storage and never receive an arena slot; kernel scratch (e.g. Conv im2col) is reserved past the planned prefix so it can never overwrite planned tensors. Result: zero dynamic allocations at inference time.

**Kernel registry.** `KernelRegistry` is a thread-safe singleton (Factory pattern, `std::call_once` registration). New kernels are added without touching existing dispatch code (Open/Closed Principle).

**Broadcasting.** Binary elementwise ops and batched MatMul share one `BroadcastPlan`: shapes are right-aligned, broadcast dimensions get stride 0, adjacent dimensions are coalesced whenever every operand is contiguous across the pair, and iteration is an allocation-free odometer over a fixed-size array. Inner spans dispatch to SIMD loops (contiguous/contiguous and scalar-splat) with a strided scalar fallback. The plan is built once in `IKernel::prepare()`.

**Tensor constant folding.** `cpu::evaluate_node` runs a single node through the registered CPU kernels with a temporary scratch arena. `ConstantFoldingPass` receives it as an injected `NodeEvaluator` (Strategy/DI), so compile-time evaluation and runtime execution share one kernel implementation and the optimizer module keeps no CPU-backend dependency. Any op that gains a kernel becomes foldable for free; a 1M-element guard bounds memory. Without an evaluator the pass falls back to scalar arithmetic.

**Error propagation.** `Result<T>` / `Status` propagate errors without exceptions. `DAEDALUS_ASSIGN_OR_RETURN` uses `__LINE__`-based name uniquification to compose safely across multiple calls in the same scope. Kernels validate shapes and fail with a typed `Status` (ShapeError, Unimplemented) instead of computing garbage.

## Roadmap

- [x] SSA IR graph with cycle-detecting topological sort
- [x] Graph mutation API (`replace_all_uses`, `bypass_node`, `replace_input`)
- [x] O(n log n) interval graph coloring memory planner
- [x] Pass pipeline (5 default + 3 opt-in passes)
- [x] CPU backend with thread-safe kernel registry
- [x] ONNX parser: nodes, attributes, initializer weights (`raw_data` + typed arrays), bounds-checked wire reader
- [x] End-to-end numeric inference (MLP: MatMul/Relu/Softmax, verified in tests)
- [x] Elementwise broadcasting (multidirectional, stride-coalesced plans, SIMD splat paths)
- [x] Batched MatMul (rank > 2, batch-dimension broadcasting)
- [x] Shape-op kernels: Reshape / Flatten / Squeeze / Unsqueeze / Identity / Transpose (tiled 2-D) / Concat
- [x] Tensor constant evaluator (folds any op with a CPU kernel over constant inputs)
- [x] Slice / Pad / Gather / Split kernels (attrs or constant tensor inputs)
- [x] BatchNorm kernel + fused Conv+BN(+Relu) — fusion passes in the default pipeline
- [x] Activation kernels: LeakyRelu / Prelu (broadcast) / Gelu / Silu / HardSwish + LayerNorm + GlobalMaxPool
- [x] Multi-threaded execution (`parallel_for` fork-join: elementwise spans, GEMM rows, Conv output channels, norm rows)
- [x] ConvTranspose, InstanceNorm, GroupNorm kernels + Conv/ConvTranspose shape inference
- [ ] Full ONNX opset coverage (Expand/Tile, attention, integer dtypes…)
- [ ] Layout transpose insertion / removal pass
- [ ] CUDA backend (cuBLAS, cuDNN + custom kernels)
- [ ] INT8 quantisation pass (PTQ with calibration)
- [ ] JIT code generation for hot sub-graphs
