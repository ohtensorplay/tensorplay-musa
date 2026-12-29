<p align="center">
  <img src="docs/musa.png" alt="MUSA" width="120">
</p>

<h1 align="center">tensorplay-musa</h1>

<p align="center">
  面向 <a href="https://github.com/bluemoon-o2/TensorPlay">TensorPlay</a> 的新一代摩尔线程 <b>MUSA</b> 原生加速后端 ——
  纯 <code>PrivateUse1</code> / StableABI v1.0 架构，专为 <b>MTT S4000（<code>mp_22</code>）</b>
  与 <b>MTT S5000 / PH1（<code>mp_31</code>+）</b>打造，隶属
  <a href="https://www.tensorplay.cn/zh-CN/">TensorPlay Mega</a> 全栈生态。<br>
  <sub>轻装上阵，直抵前沿。</sub>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python"></a>
</p>

<p align="center">
  <a href="./README.md">English</a> ·
  <a href="./README.zh.md"><strong>中文</strong></a> ·
  <a href="https://www.tensorplay.cn/docs/backends/musa/">后端手册</a> ·
  <a href="https://www.tensorplay.cn/zh-CN/">官网</a> ·
  <a href="https://mega.tensorplay.cn/">MegaHub</a>
</p>

---

```python
import tensorplay as tp
import tensorplay_musa

x = tp.randn(64, 64, device="musa", dtype=tp.bfloat16)
y = (x @ x.t()).relu().sum()
print(y.item())
```

## 核心架构特性

`tensorplay-musa` 基于 TensorPlay **StableABI v1.0** 零包袱构建——零主仓补丁、
确定性词法级转换、零运行时猴子补丁：

| 维度 | 新一代 `tensorplay-musa` 架构设计 |
| :--- | :--- |
| **运行时与派发开销** | 极薄 StableABI v1.0 C++ 插件（零主仓补丁），完整接入 `pinned_allocator`/`record_stream`、`RTLD_GLOBAL` 裸分配器 ABI（`tp_musa_raw_alloc`/`delete`）及内置 **主机回退审计器**（`count_host_fallbacks` / `forbid_host_fallbacks`） |
| **构建与开发效率（磨刀）** | CMake + Ninja + `ccache`（覆盖宿主 C++ 与 `mcc`）+ 高速链接器（`mold`/`lld`/`gold`）+ Clang 懒加载 PCH + 拆分编译单元 + 架构裁剪（`TP_MUSA_ARCH_LIST`）+ `--offload-compress` + 确定性内容哈希 `musify` + 零冻结依赖审计 |
| **架构感知内核（`mp_22` vs `mp_31`）** | 一等运行时与编译期架构特征：`mp_22`（S4000，`warp_size=128`）与 `mp_31`/`mp_32`（S5000/PH1，`warp_size=32`、TME、SQMMA、原生 FP8），全链路 64-bit 索引防护（`>2^31` 安全）与动态 `load_custom_ops` 插件通道 |
| **编译栈与整图捕获** | 统一两阶段 `backend="musa"`：阶段一原生 `.mu` 逐元素链融合（`pointwise_fusion.py`）+ GEMM 残差 `addmm` 融合 + **Stax Gen-3**（可插拔 `MusaTileProvider`、面向 `mp_22`/`mp_31` 的 prefill 与 batched decode 解析 tile 选择器、懒加载 Triton-MUSA/TileLang-MUSA，启动零 `triton` 泄漏）+ 阶段二 **多形状 `MUSAGraph` 缓存**与共享私有 `MemPool`（支持 `tp.accelerator.Graph()`） |
| **Layer 0 生态注册（`mega_ops.py`）** | 自动向 `tensorplay.ops.mega` 注册全部 **13 个核心加速原语**（`paged_attention`、`varlen_flash_attn`、`rms_norm`、`fused_rope`、`swiglu`、`grouped_mm`、`w4a16_mm`、`fp8_mm`、`fused_ce`、`fused_adamw`、`deform_conv2d`、`pinned_host_alloc`、`dequantize_nf4`，底层由 **526 个原生算子 / 116 个 `.mu` 内核**驱动），向 `tp.accelerator.Graph()` 注册 `MUSAGraph`，向 `tensorplay.nn.cache` 注册 MUSA VMM 探测钩子，懒注册 `MusaTileProvider`，并向 `tensorplay.serve` 注册 `"musa"` 自动后端（支持 `GraphRuntime`、`GraphEnsemble`、`GpuVisionPreprocessor`） |
| **显存与分布式** | `CachingAllocator` + MUSA VMM `expandable_segments` + 引用计数图 `MemPool` + MTLink P2P 直传 + 独立高优通信流与事件池异步 `MCCL` |
| **Mega 全栈直连** | 通过 `tp.ops.mega` / `tp.accelerator` / `tp.serve` 无缝支撑 `MegaInfer`、`megaTrain` 与 `megaRL`，Layer 1 零厂商分支 |

## 支持的硬件架构

已彻底移除 `mp_10` / 桌面端 S80 历史包袱，聚焦数据中心 MUSA 架构：

| GPU 型号 | 架构代号 | `warp_size` | BF16 / TF32 | 原生 FP8（`e4m3`/`e5m2`） | TME / SQMMA | VMM 弹性显存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MTT S4000** | `mp_22`（`22`） | `128` | 支持 | 软件/模拟路径 | 否 | 支持 |
| **MTT S5000（PH1）** | `mp_31`（`31`） | `32` | 支持 | **原生硬件**（fp32 累加） | **支持** | 支持 |
| **MTT PH1S** | `mp_32`（`32`） | `32` | 支持 | **原生硬件**（fp32 累加） | **支持** | 支持 |

## 构建加速（磨刀）与安装

### 快速 CMake 预设

```bash
# 1. 极致性能单架构构建（宿主 C++ 与 .mu 均开启 -O3 -DNDEBUG，加载时优先选用）
cmake --preset musa-perf-mp31 && cmake --build --preset musa-perf-mp31   # MTT S5000 (mp_31)
cmake --preset musa-perf-mp22 && cmake --build --preset musa-perf-mp22   # MTT S4000 (mp_22)

# 2. 快速开发增量构建（宿主 -O1、设备 .mu -O3 + ccache + mcc_obj + mold）
cmake --preset musa-dev-mp31 && cmake --build --preset musa-dev-mp31     # MTT S5000
cmake --preset musa-dev-mp22 && cmake --build --preset musa-dev-mp22     # MTT S4000

# 3. 多架构发布包（mp_22;mp_31，支持时启用 --offload-compress）
cmake --preset musa-release && cmake --build --preset musa-release
```

MUSA SDK 5.2.0 实测构建加速（`ccache` 32/32 + `mcc_obj` 14/14 + `mold`）：热空编 **`0.294s`**、3 文件 `.cpp` 增量重链 **`6.99s`**、热缓存全量重建 **`4.386s`**（较冷编加速 **`135.7×`**）、46 个目标文件 **`0` 冻结依赖**。

### Python 可编辑安装与构建 Wheel

```bash
pip install --no-build-isolation -e .
pip wheel --no-build-isolation --no-deps .
```

### 工程工具链（`tools/`）

- `tools/musify/musify.py` 与 `cmake/MusifyStage.cmake`：确定性、词法感知的增量
  CUDA→MUSA 转换管道（`--incremental`、`--check-determinism`），未变更文件保持
  mtime 不变以保证 Ninja/`ccache` 100% 命中，且优先使用 `tensorplay_musa/kernels/`
  下的手写原生内核。
- `tools/check_depfiles.py`：审计 Ninja 依赖文件，确保 **0 个冻结对象**。
- `tools/check_symbol_contract.py`：校验 `csrc/` 所有 `extern "C"` 导出符号与 Python
  `ctypes` 绑定及 `MusaKernels.h` 声明完全一致。
- `tools/bench_build.py`：6 点构建耗时基准（冷编、热空编、单文件增量、ccache 命中）。
- `tools/musa_env.sh` 与 `tools/musa_sync.sh`：统一 `CCACHE_*`/`MAX_JOBS` 配置及保留
  mtime 的远程同步脚本。

## 编译栈、计算图与回退审计

### 两阶段混合编译器（`backend="musa"`）

```python
def block(x, w1, w2):
    return (tp.nn.functional.silu(x @ w1) @ w2) + x

compiled = tp.compile(block, backend="musa", mode="reduce-overhead")
out = compiled(x, w1, w2)
```

| 模式 | 阶段一（Stax Gen-3） | 阶段二（`MUSAGraph`） | 适用场景 |
| :--- | :---: | :---: | :--- |
| `"default"` | 开启 | 开启 | 融合与多形状图捕获均衡 |
| `"reduce-overhead"` | 开启 | 开启 | 最低稳态回放延迟 |
| `"max-autotune"` | 开启 + 自动调优 | 开启 | 极致内核吞吐 |
| `"max-autotune-no-musagraph"` | 开启 + 自动调优 | 关闭 | 动态控制流场景 |
| `"eager-graph"` | 关闭（原生 MUSA 算子） | 开启 | 无 Triton 依赖的极速图回放 |

### 零主机回退审计与精度控制

```python
with tensorplay_musa.count_host_fallbacks() as fb:
    y = model(x)
assert sum(fb.values()) == 0

with tensorplay_musa.forbid_host_fallbacks():  # 或设置 TP_MUSA_FORBID_HOST_FALLBACK=1
    y = model(x)

tp.backends.musa.matmul.allow_tf32 = True
tp.backends.musa.mudnn.allow_tf32 = True
tp.backends.musa.enable_flash_sdp(True)
```

## 验证分层与硬件准入清单

1. **静态与契约门禁（无卡，`<2s`）**：
   ```bash
   ruff check .
   python tools/check_symbol_contract.py
   pytest tests/offline
   ```
   覆盖代码规范、C/Python/`.mu` 符号契约一致性、`musify` 确定性与词法安全、Layer 0 `mega_ops`/`MUSAGraph`/VMM/`GraphRuntime` 注册、入口点配置及零急切 `triton` 导入。
2. **实机硬件门禁（需真实 MUSA SDK 与 MTT S4000 / S5000）**：
   - `mcc` 实机编译（`musa-dev-mp31`/`musa-dev-mp22`/`musa-release`、`mcc -dlink`、`--offload-compress`、`tools/check_depfiles.py` 0 冻结对象与 `tools/bench_build.py`）。
   - 全量数值精度与运行时测试：`pytest -m musa_hw tests/hardware`。
   - 真实多流并发、VMM 物理页、整图捕获、MTLink P2P 与多卡 `MCCL` 集合通信。
   - 对标 `torch_musa` 端到端基准：
     ```bash
     python benchmarks/bench_musa_vs_torch_musa.py --iters 30 --md results.md --json results.json
     ```

## 物理芯片实测性能（MTT S4000 `mp_22`，MUSA SDK 5.2.0）

在物理 **摩尔线程 MTT S4000（`mp_22`，48 GiB 显存，MUSA SDK 5.2.0，`musa-perf-mp22` `-O3 -DNDEBUG`）** 上实测验证：
- **硬件验收测试集（`tests/hardware/`）**：**462/462 全部通过**（0 失败，0 跳过）。
- **Layer 0 实机封存（`bench_mega_ops_bringup.py --device musa --dtype bf16 --seal-lock`）**：**9/9 通过**、**`0` 次主机回退**、`geo_mean_ms = 0.319 ms`，`evidence.lock.json` 密码学摘要验签通过（`f174e08bd430c711574e3927030817dfcf020cdddd245c63bf83dfc1c6481c43`）。
- **端到端对标 `torch_musa 2.11.0.post1+b431668`（`bench_musa_vs_torch_musa.py`）**：**35/35 配对用例，0 错误，`0` 次主机回退，几何平均加速 `1.015×`**：

| 类别 | 用例 | `torch_musa` (ms) | `tensorplay-musa` (ms) | 加速比 |
| :--- | :--- | ---: | ---: | ---: |
| Eager 派发 | `1000x add 16x16 fp32 (ms/1000)` | 9.6921 | **6.8795** | **1.41×** |
| LLM 核心算子 | `rope B2 H32 S2048 D128 bf16` | 0.6045 | **0.1222** | **4.95×** |
| LLM 核心算子 | `swiglu 4096x11008 bf16` | 1.0542 | **0.4004** | **2.63×** |
| 编译器融合 | `compile chain50 256x256 bf16` | 0.1442 | **0.0349** | **4.13×** |
| 编译器融合 | `compile mlp block 256x1024 bf16` | 0.2282 | **0.1193** | **1.91×** |
| 逐元素算子 | `add` / `relu` / `gelu` `4096^2 bf16` | 0.1536 / 0.1068 / 0.1203 | **0.1550 / 0.1082 / 0.1211** | **0.99×** |
| FlashAttention | `sdpa gqa fwd B4 Hq32 Hkv8 S1024 bf16` | 0.9972 | **0.9931** | **1.00×** |
| FlashAttention | `sdpa fwd+bwd B4 H32 S1024 D128 bf16` | 4.1642 | **4.1656** | **1.00×** |
| 矩阵乘 | `mm 4096x4096 bf16` / `fp32 (strict)` | 1.8687 / 9.1505 | **1.8851 / 9.1490** | **0.99× / 1.00×** |
| 显存传输 | `h2d pinned 64MiB` | 1.2246 | **1.2238** | **1.00×** |

## 上游 `tensorplay-main` 已知联动事项

以下 4 项轻量改进位于主仓 `tensorplay-main`，`tensorplay-musa` 已在树外做好兼容封装：
1. 优化器 `foreach`/capturable 设备白名单目前主仓硬编码 `["cuda"]`，加载时通过轻量注册钩子兼容 MUSA。
2. 主仓 `stax/target_registry.py` 静态 `mthreads-s4000` 条目指向 `mp_31`，`tensorplay_musa.compiler.stax_musa`
   在运行时覆盖为精确的实时硬件 `TargetSpec`（`mp_22` 128-lane vs `mp_31` 32-lane）。
3. 主仓 `tensorplay/utils/checkpoint.py` 目前遍历 `"privateuse1"` 而非重命名后的 `"musa"`。
4. `TP_DeviceTimerVTable` 已接入 StableABI v1.0，内核级 `DeviceActivityHooks` 仍暂走 C++ `Profiler.h` 接口。

## 许可证

[Apache License 2.0](LICENSE)。Moore Threads、MUSA 是摩尔线程（Moore Threads Technology Co., Ltd.）
的商标；本项目与摩尔线程无从属关系，亦未获其背书。
