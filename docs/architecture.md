# Daedalus - Architecture Reference

## Design philosophy

Daedalus is an **inference compiler**, not a runtime. The distinction:

| Runtime | Compiler |
|---------|----------|
| Load model → execute node by node | Load model → transform IR → generate optimised execution plan |
| Fixed execution cost | Pays up-front in compile time to reduce inference latency |
| Easy to extend | Harder to extend, but highly optimisable |

The architecture mirrors LLVM: multiple frontends, a stable IR, a multi-pass
optimiser, and swappable backends.

## Layer diagram

```
+----------------------------------------------------+
|  Frontends                                         |
|  ONNX parser  |  (TorchScript stub)  |  set_graph |
+----------------------------------------------------+
         |
         v
+----------------------------------------------------+
|  IR Layer  (include/daedalus/graph/)               |
|  Graph  Node  Value  OpCode  Attribute             |
|  SSA form: every Value produced by exactly 1 Node  |
+----------------------------------------------------+
         |
         v
+----------------------------------------------------+
|  Analysis Passes  (include/daedalus/analysis/)     |
|  ShapeInferenceEngine  (TypeSystem, AliasAnalysis) |
+----------------------------------------------------+
         |
         v
+----------------------------------------------------+
|  Graph Optimizer  (include/daedalus/optimizer/)    |
|  PassPipeline runs passes to fixpoint              |
|  Passes: ConstFolding | CSE | AlgebraicSimplify   |
|          IdentityElim | BatchNormFold              |
|          ConvBnReluFusion | DeadNodeElim           |
|          LayoutOptimization                        |
+----------------------------------------------------+
         |
    +----+----+
    |         |
    v         v
+--------+ +----------+
| Memory | | Scheduler|
| Planner| |          |
| Lifetime| | Topo sort|
| Buffer  | | Parallel |
| Coloring| | streams  |
| Arena   | |          |
+--------+ +----------+
    |         |
    +---------+
         |
         v
+----------------------------------------------------+
|  Backends                                          |
|  CpuBackend   |  (CudaBackend stub)               |
|  KernelRegistry: OpCode -> IKernel factory        |
|  Kernels: Add Relu Sigmoid MatMul Softmax Conv2d  |
|           MaxPool AvgPool GlobalAvgPool           |
|           ReduceSum ReduceMean ReduceMax ReduceMin |
+----------------------------------------------------+
         |
         v
+----------------------------------------------------+
|  Runtime  (include/daedalus/runtime/)              |
|  InferenceSession  Tensor  TensorBindings          |
|  run() -> build_bindings() -> cpu_backend_.execute |
+----------------------------------------------------+
```

## Key design decisions

### SSA IR
Every `Value` is produced by exactly one `Node` and may be consumed by many.
This invariant makes graph transformations safe and composable.

### Pass pipeline
Each optimisation is a self-contained `Pass` implementing
`run(Graph&) -> Result<PassResult>`. Passes run in registration order
and the pipeline loops until no pass makes changes (fixpoint iteration).

### Memory planning
1. **Lifetime analysis** - compute `[first_use, last_use]` per Value
2. **Interference graph** - two Values interfere if lifetimes overlap
3. **Graph colouring** - assign buffer slots (colours) to non-interfering Values
4. **Offset packing** - lay slots contiguously in the arena with 64-byte alignment

Result: zero dynamic allocations during inference.

### Arena allocator
One aligned allocation (`operator new` + `std::align_val_t`) sized exactly
from the memory plan, performed in `prepare()`.
All intermediate buffers are sub-allocated with bump-pointer O(1) allocation.
`reset()` brings the pointer back to zero - no `free()` calls during inference.

### Kernel registry
`KernelRegistry` maps `OpCode -> Factory` (Strategy pattern).
Kernels are registered at `CpuBackend` construction.
New kernels can be added without modifying existing code (Open/Closed Principle).

### TensorBindings
`TensorBindings` (map `ValueId -> void*`) connects the MemoryPlan to the
KernelContext. At run-time, `build_bindings()`:
1. Places intermediate tensors in the arena at planned offsets
2. Overrides with caller-supplied input/output tensor pointers

## Module dependency graph

```
daedalus (umbrella INTERFACE)
  core        <- spdlog, fmt
  graph       <- core
  parser      <- graph
  analysis    <- graph
  optimizer   <- graph
  memory      <- graph
  scheduler   <- graph
  cpu         <- graph, scheduler, memory
  runtime     <- graph, parser, analysis, optimizer, memory, scheduler, cpu, profiler
  profiler    <- core
```

## Adding a new operator

1. Add the `OpCode` to `include/daedalus/graph/operator.hpp`
2. Add shape inference rule in `src/analysis/analysis.cpp`
3. Implement `IKernel` in `include/daedalus/cpu/kernels/`
4. Register in `CpuBackend` constructor in `src/cpu/backend.cpp`
5. Add ONNX op_type mapping in `src/parser/onnx_parser.cpp`
6. Add unit test in `tests/unit/test_cpu_kernels.cpp`

## Adding a new optimisation pass

1. Create `include/daedalus/optimizer/passes/my_pass.hpp`
   implementing `Pass` (override `run(Graph&)`)
2. Register in `src/runtime/session.cpp` inside `optimise()`
3. Add test in `tests/unit/test_optimizer_passes.cpp`

## Roadmap

| Chapter | Topic |
|---------|-------|
| 1 | IR, Shape, Status (done) |
| 2 | ONNX parser (done, protobuf-lite) |
| 3 | Graph mutation API (done) |
| 4 | Constant evaluator (done, scalars) |
| 5 | Layout optimisation (done, metadata) |
| 6 | Arena binding + session::run() (done) |
| 7 | Conv im2col + GEMM (done) |
| 8 | Pooling + Reduce kernels (done) |
| 9 | CUDA backend (stub) |
| 10 | INT8 quantisation pass |
| 11 | Winograd / FFT conv |
| 12 | JIT code generation |
| 13 | Multi-device scheduling |
| 14 | Transformer ops (Attention, LayerNorm) |
| 15 | Dynamic shapes + control flow |
