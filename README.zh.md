<p align="center">
  <img src="docs/musa.png" alt="MUSA" width="300">
</p>

# TensorPlay 摩尔线程 MUSA 后端

[TensorPlay](https://github.com/lexing-2026/TensorPlay) 的摩尔线程 **MUSA**
设备后端。它接入 TensorPlay 的私有设备槽（private-use device slot），为 MTT
S80/S4000 及之后的显卡提供原生的内存分配器、逐元素与归约算子、muBLAS 矩阵乘，
以及为尚未实现设备内核的算子提供主机回退。后端基于 MUSA SDK 的 muBLAS 做矩阵乘、
muDNN 做神经网络层、MCCL 做分布式集合通信。

```python
import tensorplay as tp
import tensorplay_musa

x = tp.randn(4096, 4096, device="musa")
y = (x @ x.t()).relu().sum()
print(y.item())
```

## 原生算子

| 类别 | 算子 | 引擎 |
| --- | --- | --- |
| 分配 | `empty`、`empty_like`、`zeros_like`、`ones_like`、`full_like` | 基于 `musaMalloc` 的缓存分配器 |
| 拷贝 | `copy_`、`clone`、`contiguous`、`item` | `musaMemcpyAsync` 与步长内核 |
| 填充 | `fill_`、`zero_` | 设备填充内核 |
| 类型转换 | `to` 及 float/half/bfloat16/整数/bool 互转 | 设备转换内核 |
| 一元 | `neg`、`abs`、`exp`、`log`、`sqrt`、`rsqrt`、`sin`、`cos`、`tanh`、`sigmoid`、`relu`、`relu_`、`relu6`、`silu`、`gelu`、`hardswish`、`hardsigmoid`、`leaky_relu`、`hardtanh`、`elu`、`selu`、`mish`、`softplus`、`sign`、`square` | 设备内核 |
| 二元 | `add`、`sub`、`mul`、`div`、`maximum`、`minimum` 及原地形式 | 支持广播的设备内核 |
| 标量 | `add.Scalar`、`sub.Scalar`、`rsub.Scalar`、`mul.Scalar`、`div.Scalar` 及原地形式 | 融合仿射内核 |
| 归约 | `sum`、`mean`、`amax`、`amin` | 设备归约（块内树形） |
| Softmax | `softmax`、`log_softmax`、`_softmax`、`_log_softmax` | 设备行 Softmax |
| 矩阵乘 | `mm`、`bmm`、`matmul`、`addmm`、`linear` | muBLAS（`mublasGemmEx`） |
| 卷积 | `conv1d/2d/3d`、`conv_transpose1d/2d/3d` 及其反向 | muDNN 描述符与算法 |
| 池化 | `max_pool1d/2d/3d`、`avg_pool1d/2d/3d`、自适应形式及反向 | 设备窗口内核 |
| 归一化 | `batch_norm`、`layer_norm`、`group_norm`、`instance_norm` 及其反向、运行统计量 | 由设备端逐元素与归约内核组合 |
| 比较 | `eq`、`ne`、`lt`、`le`、`gt`、`ge` 的张量与标量形式、`logical_and/or/xor/not` | 支持广播的设备端比较内核 |
| 索引 | `index_select`、`take`、`gather`、`masked_select`、`masked_scatter`、`where`、`scatter`、`scatter_add`、`scatter_reduce` 求和、`index_add`、`index_copy`、`index_fill`、`put`、`index_put` | 支持广播、原子累加与确定性块扫描的设备端内核 |

其余算子——高级散射及其反向等——由 TensorPlay 的通用主机回退
执行：输入拷到主机、运行 CPU 内核、结果拷回设备。结果正确但速度慢；后续用
muDNN 与 muBLASLt 逐步替换。

## 安装

后端在首次加载时针对已安装的 MUSA SDK 自行编译，源码检出即可使用：

```bash
git clone https://github.com/ohtensorplay/tensorplay-musa
cd tensorplay-musa
pip install -e .
```

依赖：

- TensorPlay `>= 1.4`（`import tensorplay` 必须可用）；
- `$MUSA_HOME`（默认 `/usr/local/musa`）下的 MUSA SDK `>= 5.2`；
- 主机 C++ 编译器与 `mcc`。

首次 `import tensorplay_musa` 会用系统编译器编译主机翻译单元、用 `mcc` 编译设备
翻译单元，并把共享库缓存在 `~/.cache/tensorplay_extensions`。默认设备翻译单元
会打包 `mcc` 支持的全部架构，运行时按显卡自动选择；设置 `TP_MUSA_ARCH`
（例如 `mp_22`）可只编译单一架构。`MAX_JOBS` 限制并行编译数，`TP_MUSA_MCC`
指定具体的 `mcc`。

## 设备管理

```python
import tensorplay as tp
import tensorplay_musa

tp.musa.is_available()
tp.musa.device_count()
tp.musa.set_device(0)
tp.musa.synchronize()
tp.musa.memory_allocated()
tp.musa.empty_cache()
```

## 内存

分配器按设备缓存空闲块，1 MiB 以下按 512 B、以上按 2 MiB 向上取整。每个设备的
工作都排在同一个流上，因此空闲块无需同步即可复用；驱动内存不足时先归还缓存再
重试一次。当前与峰值占用可通过 `tp.musa.memory_stats()` 查询。

## Profiling

`tensorplay.profiler` 会为派发到 MUSA 的每个算子报告设备时间。活动采集器可用时，
会话通过 MUPTI 追踪 kernel、拷贝与填充，并把每条记录关联到发起它的算子；采集器
不可用或显式设置 `gpu_timing=True` 时，设备时间来自记录在设备流上的事件：

```python
from tensorplay.profiler import ProfilerActivity, profile

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]) as prof:
    y = (x @ w).relu()
print(prof.key_averages().table(sort_by="device_time_total"))
print(prof.device_kernels().table())  # 显卡实际执行的 kernel
```

## 状态

上述原生覆盖已在 MTT S4000 上实现并验证，包含图捕获、MCCL 集合通信与向量化 elementwise 内核。剩余的性能里程碑是
大张量多块归约与转置的调优 strided copy；参考实现的 muBLASLt 启发式仅用于 int8，浮点 GEMM
路径已对齐。详见 [`docs/roadmap.md`](docs/roadmap.md)。

## 许可证

Apache License 2.0，见 [LICENSE](LICENSE)。