# 架构讨论：面向 PyTorch 的低侵入 GPU Persistent Kernel 与 HBM 协同

## 1. 问题背景：为什么 1 block / 256 threads 会卡死普通 PyTorch 模型？

常见根因分为 4 类：

1. **Legacy Default Stream（Stream 0）隐式全局同步**：PyTorch 默认跑在 Stream 0，向 Stream 0 提交算子会等待所有普通（blocking）流完成。
2. **同 Context 内的全设备同步**：`torch.cuda.synchronize()`、PyTorch Caching Allocator 触发 OOM 回收时的同步 `cudaFree()`、首次运行时的 cuBLAS/cuDNN 初始化，都会等待同一 CUDA Context 下的所有流退出。
3. **Hyper-Q 硬件队列冲突**：`CUDA_DEVICE_MAX_CONNECTIONS=1` 或多流哈希碰撞导致队头阻塞（False Dependency）。
4. **全 SM 驻留算子死锁**：`cudaLaunchCooperativeKernel`、NCCL AllReduce、部分按全卡 SM 数做跨块同步的 Persistent GEMM / FlashAttention，每个 CTA 吃满单个 SM，常驻 kernel 占住 1 个 SM 的一角即可导致凑不齐全部 Block 而死锁。

---

## 2. 为什么放弃「独立进程 + CUDA MPS + IPC」方案？

尽管 MPS + IPC 能彻底免疫同进程 `cudaDeviceSynchronize()` 和全 SM 死锁，但对底层 AI 软件架构与基础设施侵入性过大：

- **运维与编排侵入高**：依赖 `nvidia-cuda-mps-control` Daemon、K8s Sidecar 容器改造、共享 IPC namespace / 同 UID 约束；且与 MIG 互斥。
- **故障连坐**：任意一个客户端进程出现致命 GPU 错误，MPS Server 会拖垮同卡全部客户端。
- **显存管理侵入高**：无法在热路径对 PyTorch 动态 Tensor 直接 `cudaIpcGetMemHandle`（与 `cudaMallocAsync` / `expandable_segments` 也不直接兼容），被迫引入固定 Staging Buffer + D2D 拷贝或接管 Allocator。
- **可观测性变差**：`ncu` 等细粒度 Profiler 在 MPS 下受限。

---

## 3. 待继续讨论与演进的「非 MPS」低侵入方向

### 方向 A：同进程 CUDA Green Contexts（CUDA 12.4+）
- **核心思路**：通过 `cuDevSmResourceSplitByCount` 在同进程、同虚拟地址空间下把 GPU 的 SM 硬切为两块（最小粒度给常驻流，其余给 PyTorch 主流）。
- **收益**：
  - 运维零侵入（无需 MPS / Sidecar）；
  - PyTorch 任意动态 Tensor 零拷贝共享 `data_ptr()`；
  - 从硬件层面彻底消除全 SM 算子（FlashAttention / NCCL / Cooperative Launch）死锁与队列干扰。
- **待探讨问题**：
  - Hopper 最小切分粒度为 8 SM（Ampere/Ada 为 2 SM），对于仅需 1 block / 256 threads 的轻量常驻任务，划走 2~8 个 SM 的算力损耗是否可接受？
  - Green Context 与 PyTorch 内部触发的 `cudaDeviceSynchronize()` / `cudaFree()` 之间的实际交互边界测试（需要真机实测验证）。

### 方向 B：无常驻死锁风险的生命周期治理（「弹性常驻 / 按需退让」模式）
- **核心思路**：反思是否真的需要“进程级无限 `while(1)` 常驻”。
  - **Step / Window 级常驻**：在模型 forward/step 边界优雅退出，把 `torch.cuda.synchronize()`、显存回收、Checkpoint 留在窗口外；
  - **空闲自动休眠退出（Idle-Timeout Auto-Exit）**：Persistent Kernel 连续空闲超过阈值 $T$（例如 5~20ms）自动退出，并在 HBM 状态位标记 `DORMANT`；下一次需要协同且检测为 `DORMANT` 时由 Host 轻量重拉（~5us），彻底消除空闲期触发 `cudaFree` / `torch.cuda.synchronize` 死锁的风险；
  - **Allocator Hook 联动**：通过拦截/监听 PyTorch OOM 回调或显存回收时机，在真正调用 `cudaFree` 前先置 `stop_flag` 让常驻 kernel 毫秒内退场，回收后再拉起。
- **待探讨问题**：
  - 业务侧对常驻 kernel 的延迟敏感度（微秒级 vs 毫秒级）以及是否允许在空闲期自动退场？

### 方向 C：用硬件内存操作替代小 Kernel（`cuStreamWaitValue64` / `cuStreamWriteValue64`）
- **核心思路**：在基线原型中，`hbm_submit_kernel` 和 `hbm_wait_kernel` 各占 1 个 thread 发射到 `compute_stream`。如果目标设备支持 `CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS`，可以用驱动命令流直接做：
  - `cuStreamWaitValue64(compute_stream, &ctrl->ack_seq, seq, CU_STREAM_WAIT_VALUE_GEQ)`
  - 由 GPU 前端命令处理器（Command Processor）直接轮询 HBM，**不占用任何 SM 线程**，也没有额外 kernel launch 开销。
- **待探讨问题**：
  - 当任务需要同时写多个元信息字段（`in_ptr`、`out_ptr`、`numel`、`scale`）时，用多次 `cuStreamWriteValue64` 还是保留 1-thread `submit_kernel` + `cuStreamWaitValue64` 混合更优？

### 方向 D：CUDA Graph 兼容化改造
- **核心思路**：现代推理框架（vLLM / SGLang / TensorRT）重度依赖 CUDA Graph。如果把基线里由 Host 传入的 `seq_id` 改为 GPU 侧 HBM 原子自增计数器，就能把 `submit` + PyTorch 算子 + `wait` 整段捕获进 CUDA Graph 反复 replay，完全零 Host 调度开销。
- **待探讨问题**：
  - Graph 捕获期间的 Tensor 地址是静态的，如何与外部常驻 kernel 的 Ring Buffer 槽位优雅对齐？

---

## 4. 下一步讨论清单

欢迎针对具体业务场景补充以下信息，便于我们锁定下一版代码演进重点：
1. **实际目标硬件与 CUDA 版本**（例如 A100/H100/L40S/4090，CUDA 11.8 还是 12.4+）？
2. **Persistent Kernel 承担的具体职责**（例如：异步通信/RDMA、KV-Cache 搬运/压缩、算子级监控采样、还是自定义小算子调度）？
3. **主模型是否存在不可修改的 `torch.cuda.synchronize()`、NCCL 多卡通信或 CUDA Graph**？
4. **可接受的 SM 资源损耗与响应延迟预算**？
