# cuda-persistent-sync

探索在普通 AI 框架（以 PyTorch 为代表）计算过程中，如何以**低侵入、无 MPS 依赖、不阻塞主模型**的方式，在 GPU 上运行一个极小资源占用（默认 1 block / 256 threads）的常驻 Persistent Kernel，并通过 **HBM 直接同步协同**。

## 核心约束与目标

1. **极小资源常驻**：Persistent Kernel 默认仅占 `1 block, 256 threads`（低寄存器、极小共享内存），空闲时通过 `__nanosleep` 让出调度槽位。
2. **不阻塞主模型**：兼容常规 PyTorch 前向/反向算子，避免 Stream 0 隐式同步、Hyper-Q 队头阻塞、全 SM 占用死锁以及隐式 `cudaDeviceSynchronize` / `cudaFree`。
3. **HBM 直接协同**：主模型计算流（`compute_stream`）与常驻流（`persist_stream`）直接通过 HBM 无锁环形队列（`submit_seq` / `ack_seq`）交互，**前向过程 CPU 零往返同步**，支持主分支计算与常驻任务并发重叠。
4. **对底层低侵入**：**放弃 CUDA MPS + 独立进程方案**（避免容器 Sidecar、MPS Daemon、故障连坐及动态 Tensor 难以零拷贝的问题），重点探索同进程下的低侵入架构演进。

## 仓库结构

- [docs/architecture.md](docs/architecture.md)：根因分析、放弃 MPS 的原因，以及下一步待讨论和验证的低侵入架构方向。
- [examples/baseline_hbm_sync.py](examples/baseline_hbm_sync.py)：单文件可运行的 PyTorch + CUDA C++ 内联扩展基线原型（Non-blocking 双流 + HBM 无锁环形队列 + Startup Ready 握手 + Tensor 生命周期保活）。

## 快速运行基线原型

```bash
export PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
export CUDA_DEVICE_MAX_CONNECTIONS=32
python3 examples/baseline_hbm_sync.py
```

使用 Nsight Systems 验证真并发重叠：

```bash
nsys profile --trace=cuda -o persistent_test python3 examples/baseline_hbm_sync.py
```
