<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lexing-2026/TensorPlay/main/docs/images/tensorplay-lockup-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/lexing-2026/TensorPlay/main/docs/images/tensorplay-lockup.png">
    <img src="https://raw.githubusercontent.com/lexing-2026/TensorPlay/main/docs/images/tensorplay-lockup.png" alt="TensorPlay" width="420">
  </picture>
</h1>

<p align="center">
  <a href="https://github.com/lexing-2026/TensorPlay">TensorPlay</a> 的摩尔线程 <b>MUSA</b> 设备后端
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python"></a>
</p>

<p align="center"><a href="./README.md">English</a> · <a href="./README.zh.md"><strong>中文</strong></a></p>

---

树外设备后端，通过 MUSA SDK 让 TensorPlay 跑在摩尔线程 MUSA 显卡（MTT S80/S4000
及之后）上：muBLAS 做矩阵乘、muDNN 做神经网络层、MCCL 做分布式集合通信。它填充
TensorPlay 的 `PrivateUse1` 设备槽，并把设备命名为 `"musa"`；后端契约见
[Adding a device backend]。

```python
import tensorplay as tp
import tensorplay_musa

x = tp.randn(64, 64, device="musa")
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

原生源码在首次 import 时针对已安装的 SDK 编译，并缓存到
`~/.cache/tensorplay_extensions`。`TP_MUSA_ARCH`、`MAX_JOBS`、`TP_MUSA_MCC` 用于
调整构建。

## 原生算子

原生实现：显存分配与内存、拷贝/类型转换/填充、一元/二元/标量逐元素、归约与
softmax、基于 muBLAS 的矩阵乘、基于 muDNN 的卷积、池化、归一化、比较、索引，以及
`mccl` 集合通信。其余算子，以及内核未覆盖的数据类型，都由 TensorPlay 的主机回退
执行。

## 分布式

`dist.init_process_group("mccl")` 在 MUSA 张量上通过 MCCL 运行集合通信
（`all_reduce`、`broadcast`、`reduce`、`all_gather`、`reduce_scatter`、
`all_to_all`、`send`/`recv`、`barrier`）。每张卡一个进程，使用常见的 `RANK` /
`WORLD_SIZE` / `MASTER_ADDR` / `MASTER_PORT` 环境变量。

## 性能

在 MTT S4000 上用 `benchmarks/` 里的脚本测得（每个用例把一批算子排入后统一排空，
因此是真实设备时间）：

| 用例 | 吞吐 |
| --- | ---: |
| matmul 2048³ fp32 | 13.7 TFLOP/s |
| conv2d 8×64×56² fp32 | 9.5 TFLOP/s |
| sum 16M fp32 | 334 GB/s |
| softmax 16M fp32 | 249 GB/s |

连续的逐元素与标量仿射内核已向量化（float32 128-bit、float16 32-bit 访问）；把同一
后端的标量构建与向量化构建做 A/B，仿射路径从 280 提升到 428 GB/s（float32）、从
138 提升到 330 GB/s（float16）。

## Profiling

`tensorplay.profiler` 报告每个算子的设备时间，并把 kernel 记录关联到发起它的算子。

## 开发

```bash
pip install pytest
pytest tests
```

## 许可证

[Apache License 2.0](LICENSE)。Moore Threads、MUSA 是摩尔线程（Moore Threads
Technology Co., Ltd.）的商标；本项目与摩尔线程无从属关系，亦未获其背书。

[Adding a device backend]: https://github.com/lexing-2026/TensorPlay/blob/main/docs/source/notes/backends.md
