<p align="center">
  <img src="docs/musa.png" alt="MUSA" width="120">
</p>

<h1 align="center">tensorplay-musa</h1>

<p align="center">
  <a href="https://github.com/bluemoon-o2/TensorPlay">TensorPlay</a> 的摩尔线程 <b>MUSA</b> 原生加速后端 —— 隶属 <a href="https://www.tensorplay.cn/zh-CN/">TensorPlay Mega</a> 开放全栈。<br>
  <sub>轻装上阵，直抵前沿。</sub>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python"></a>
</p>

<p align="center">
  <a href="./README.md">English</a> ·
  <a href="./README.zh.md"><strong>中文</strong></a> ·
  <a href="https://www.tensorplay.cn/docs/backends/musa/">后端手册</a> ·
  <a href="https://www.tensorplay.cn/zh-CN/">官网</a> ·
  <a href="https://mega.tensorplay.cn/">MegaHub</a>
</p>

---

面向生产环境的树外设备后端，基于完整 MUSA SDK 软件栈让 TensorPlay 高性能运行在摩尔线程
MUSA 显卡（MTT S80/S4000 及之后）上：**muBLAS / muBLASLt** 负责稠密、FP8 与融合
epilogue 矩阵乘，**muDNN** 负责 NCHW/NHWC 卷积与 FlashAttention（含变长序列），
**muFFT** 负责频谱变换，**muSOLVER** 负责稠密线性代数，**muSPARSE** 负责稀疏矩阵乘，
**MCCL** 负责分布式集合通信。它填充 TensorPlay 的 `PrivateUse1` 设备槽并注册 `"musa"`
设备；后端契约见 [Adding a device backend]。

```python
import tensorplay as tp
import tensorplay_musa

x = tp.randn(64, 64, device="musa", dtype=tp.bfloat16)
y = (x @ x.t()).relu().sum()
print(y.item())
```

## 安装

需要 TensorPlay、MUSA SDK（`>= 5.2`，位于 `MUSA_HOME`，默认 `/usr/local/musa`）、
主机 C++ 编译器与 `mcc`。

```bash
pip install tensorplay
pip install .
```

原生 C++ 与 `.mu` 设备源码在首次 import 时针对已安装的 SDK 编译并缓存到
`~/.cache/tensorplay_extensions`。可通过 `TP_MUSA_ARCH_LIST`（如 MTT S4000 使用 `22`，多卡用 `22;31`）、
`MAX_JOBS`、`TP_MUSA_MCC` 调整构建参数。

## 核心能力

- **运行时、多流与事件**：设备属性与算力查询（`get_device_properties`、`get_device_capability`、
  `is_bf16_supported`），多流与事件原语（`Stream`、`Event`、`stream()`、`wait_event`、
  `wait_stream`、`elapsed_time`、`record_stream`），跨卡 P2P 拷贝，以及 TF32 开关
  （`allow_tf32` / `set_allow_tf32`）。
- **显存管理、VMM 与计算图**：支持切分合并与 **MUSA VMM `expandable_segments`**
  弹性虚拟内存扩展的 `CachingAllocator`（通过 `TP_MUSA_ALLOC_CONF=expandable_segments:True`
  或 `set_allocator_settings(expandable_segments=True)` 启用，含 `memory_stats`、
  `memory_snapshot`、`memory_summary`、`set_per_process_memory_fraction`），页锁定主机内存
  （`pin_memory`、`is_pinned` 与异步 H2D/D2H），以及支持共享内存池的多实例 `MUSAGraph`
  （`graph()`、`graph_pool_handle()`、`make_graphed_callables`）。
- **STAX 自动融合编译器（`tensorplay.compile`）**：
  - `backend="musa_stax"`（别名 `"musa"`）：FX 图 GEMM+激活 Epilogue 融合（`linear/addmm + gelu/relu`
    → 单核 muBLASLt）与最大连通逐元素 DAG 自动融合，经 `mcc` JIT 编译为 128-bit `float4`
    向量化 `.mu` 内核（内存与磁盘双级缓存）。
  - `backend="musa_stax_graphs"` 与 `backend="musagraphs"`：将自动融合与形状键控的
    `MUSAGraph` 整图捕获回放串联。
- **核心算子、大模型与稀疏内核**：
  - **BLAS / muBLASLt**：FP16、BF16、TF32、FP32、FP64、Complex64/128 GEMM；单次发射的
    N 维 strided-batched 与广播 `matmul`；融合 muBLASLt `BIAS` / `RELU_BIAS` / `GELU_BIAS`
    epilogue 的 3D/N-D `linear` 与 `_addmm_activation`；原生 muBLASLt FP8 缩放 GEMM
    （`_scaled_mm`）；MoE `grouped_mm` / `_grouped_mm` / `_scaled_grouped_mm`；`addmm`、
    `baddbmm`、`mv`、`dot`、`outer`。
  - **LLM 与注意力**：基于 muDNN FlashAttention 的 `scaled_dot_product_attention` 前/反向
    （FP16/BF16 + GQA）、**变长 FlashAttention**（`tensorplay_musa.ops.flash_attn_varlen`
    前/反向）、融合 `rms_norm` 前/反向、`rotary_embedding`（RoPE）与融合 SwiGLU
    （`silu_mul`、`silu_and_mul`）。
  - **神经网络、NHWC 卷积、归一化与选择排序**：带启发式算法缓存及 **原生 `NHWC` / `NDHWC`
    Channels-Last** 前/反向的 muDNN 卷积、单趟融合 `layer_norm` 前/反向、BF16/FP16/FP32
    池化、`embedding`、`dropout`、`cross_entropy`/`nll_loss`、`upsample`、CUB 基数排序
    `sort`/`argsort`、`topk`、`cumsum`/`cumprod`、`nonzero`、`unique`、32×33 共享内存分块二维转置、
    精确 `int64`/bool 归约、任意维度 `softmax`/`log_softmax`，以及 Philox4x32-10 设备侧 RNG。
  - **频谱、线性代数、稀疏与量化**：Complex64/128 算子、带计划缓存的 `muFFT` 1D/2D/ND
    C2C/R2C/C2R 及反向、`muSOLVER` 稠密线性代数（`cholesky`、`lu_factor`、`lu_solve`、`solve`、
    `solve_triangular`、`inv`、`det`/`slogdet`、`qr`、`svd`、`eigh`）、`muSPARSE` CSR SpMM
    （`tensorplay_musa.ops.csr_spmm`），以及 FP8（`float8_e4m3fn` / `float8_e5m2`）与 INT8 量化。
- **混合精度与零同步融合优化器**：`tensorplay_musa.amp`（`autocast`、`GradScaler`），
  零主机同步、128-bit `float4` 向量化、支持 `MUSAGraph` 捕获的多张量 `_fused_adam_` /
  `_fused_adamw_`（含 `tensor_lr`）与 `_foreach_*` 系列算子。
- **分布式（`mccl`）**：`dist.init_process_group("mccl")` 采用独立高优先级通信流与事件同步，
  支持 BF16/FP16/FP32/FP64/Int8/Int64 集合通信（`all_reduce`、`broadcast`、`reduce`、
  `all_gather`、`reduce_scatter`、`all_to_all`、`send`/`recv`、`barrier`）、`async_op=True`
  及 `coalescing_manager()`。
- **自定义扩展与迁移**：`tensorplay_musa.utils.cpp_extension` 提供 `MUSAExtension` +
  `BuildExtension`（`setup.py`）与 `load` / `load_inline`（JIT），编译 `.mu` / `.cpp`；
  `load_custom_ops` 注册预编译算子库，`resolve_symbol` 做全局符号解析；另有
  `tensorplay_musa.migrate.transfer_to_musa`。

原生内核未覆盖的算子或数据类型会自动回退至 TensorPlay 的主机实现。

## 自定义算子

Python 声明层由 `tensorplay_musa.library` 提供：它包了 `tensorplay.library` 的
`custom_op` / `register_kernel` / `register_fake` / `register_autograd` /
`register_vmap` / `register_autocast`，并把 `"musa"`、`"privateuseone"`、
`"PrivateUse1"` 统一成同一个设备槽。算子只需声明一次，参考实现与 MUSA 内核可以共存：

```python
import tensorplay as tp
from tensorplay_musa import library

@library.custom_op("acme::scaled_relu", mutates_args=())
def scaled_relu(x: tp.Tensor, scale: float) -> tp.Tensor:
    return (x * scale).relu()

@library.register_kernel("acme::scaled_relu")   # 默认注册到 MUSA 槽
def _scaled_relu_musa(x, scale):
    return (x * scale).relu()

@library.register_fake("acme::scaled_relu")
def _scaled_relu_meta(x, scale):
    return x.new_empty(x.shape)
```

**JIT**：`load_inline` 默认按 Python 模块导入，纯 ctypes 入口需显式传
`is_python_module=False`。每个源文件单独编译并缓存：源文件、其 depfile 里的
头文件、编译参数、编译器与 `libp10` 任一变化才会重编，其余对象直接复用。

```python
import tensorplay_musa

lib = tensorplay_musa.utils.load_inline(
    name="my_mul",
    musa_sources=r'''
extern "C" int my_mul(int a, int b) { return a * b; }
''',
    is_python_module=False,
)
```

**AOT**：`MUSAExtension` 与 `BuildExtension` 处理 `setup.py`。`.mu` / `.cu` 交给
`mcc`，`.cpp` 交给宿主编译器；`.cpp` 里出现 `half` 时在 `cxx` 参数中加字面量
`"force_mcc"`，整份源码改走 `mcc -x musa`。跨翻译单元共享 `__device__` 符号时
`dlink=True`，由 `mcc -dlink` 生成设备链接对象。

```python
from setuptools import setup
from tensorplay_musa.utils.cpp_extension import MUSAExtension, BuildExtension

setup(
    name="my_ops",
    ext_modules=[MUSAExtension(
        "my_ops",
        sources=["bindings.cpp", "my_ops.mu"],
        extra_compile_args={"cxx": ["-O2"], "mcc": ["-O3", "-rdc=true"]},
        dlink=True,
    )],
    cmdclass={"build_ext": BuildExtension},
)
```

**预编译库**：`tensorplay_musa.load_custom_ops(path)` 以 `RTLD_GLOBAL` 加载外部
`.so`，其 `TENSORPLAY_LIBRARY_IMPL` 静态注册立即生效；`tensorplay_musa.resolve_symbol`
按 `dlsym(RTLD_DEFAULT)` 语义取入口。后端加载时也会读取 `TP_MUSA_CUSTOM_OPS`
（冒号分隔的库列表）。

## 性能

在 **MTT S4000**（`arch 2.2`，56 MPs）上使用 `benchmarks/bench_ops.py` 实测（每项预热并按批排空，
为真实设备执行时间）：

| 用例 | 耗时 | 吞吐 |
| --- | ---: | ---: |
| `matmul` 4096³ bf16 | 1.783 ms | **77.07 TFLOP/s** |
| `matmul` 4096³ fp16 | 1.799 ms | **76.38 TFLOP/s** |
| `linear` 8×512×4096 fp16 + bias（muBLASLt） | 2.631 ms | **52.23 TFLOP/s** |
| `addmm + gelu` 4096³ fp16（muBLASLt epilogue） | 2.637 ms | **52.12 TFLOP/s** |
| `matmul` 4096³ fp32（TF32） | 4.143 ms | **33.17 TFLOP/s** |
| `matmul` 4096³ fp32（严格 FP32） | 9.173 ms | **14.98 TFLOP/s** |
| FlashAttention SDPA 4×16×1024×64 fp16 | 0.359 ms | **23.91 TFLOP/s** |
| FlashAttention SDPA 4×16×1024×64 bf16 | 0.363 ms | **23.67 TFLOP/s** |
| `conv2d` 8×64×56² fp16 | 0.158 ms | **11.72 TFLOP/s** |
| `conv2d` 8×64×56² fp32 | 0.181 ms | **10.25 TFLOP/s** |
| 7 算子逐元素 DAG（`musa_stax` 融合，4M fp32） | 0.100 ms | **505.1 GB/s**（较 eager 加速 **22.1×**） |
| `transpose` 4096×4096 fp32（32×33 分块） | 0.324 ms | **413.8 GB/s** |
| `sum` 16M fp32 | 0.199 ms | **336.6 GB/s** |
| `rfft` 1024×4096 fp32（muFFT） | 0.112 ms | **300.5 GB/s** |
| `fused_adamw` 4M fp32（零同步 `float4`） | 0.407 ms | **288.7 GB/s** |
| `softmax` 16M fp32 | 0.528 ms | **254.1 GB/s** |
| `rms_norm` 4096×4096 fp16（融合） | 0.288 ms | **232.7 GB/s** |
| `layer_norm` 4096×4096 fp16（融合） | 0.433 ms | **155.1 GB/s** |

连续的逐元素与标量仿射内核已采用 128-bit（`float32`）与 32-bit（`float16`）向量化访存，
仿射路径吞吐可达 428 GB/s（`float32`）与 330 GB/s（`float16`）。

## Profiling

`tensorplay.profiler` 通过 MUSA 事件报告每个算子的设备耗时，并将 kernel 记录关联到发起它的算子。

## 开发

```bash
pip install pytest
TP_MUSA_ARCH_LIST=22 pytest tests
```

全部 445 项测试（`test_musa.py`、`test_musa_distributed.py`、`test_musa_production.py`）均已在
MTT S4000 实机通过。

## 许可证

[Apache License 2.0](LICENSE)。Moore Threads、MUSA 是摩尔线程（Moore Threads
Technology Co., Ltd.）的商标；本项目与摩尔线程无从属关系，亦未获其背书。

[Adding a device backend]: https://github.com/bluemoon-o2/TensorPlay/blob/main/docs/source/notes/backends.md
