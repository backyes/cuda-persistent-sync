# cuda-persistent-sync

探索在普通 AI 框架（以 PyTorch 为代表）计算过程中，如何以**低侵入、无 MPS 依赖、不阻塞主模型**的方式，在单张 GPU 上构建**极简副流（最低 1 thread、μs 级 GPU 侧调度、禁止高频 Host 下发）**与主计算流的零死锁 HBM 协同并发框架，并通过对齐前沿学术界与工业界实践的 **v2 双后端 RSI 框架** 自动分析和演化出帕累托最优方案。

## v2 四层无环架构（融合 2025–2026 前沿 RSI 工程范式）

```text
L1  rsi/interface/       零内部依赖契约、不可变迭代模型（Budget/SearchStrategy/Scratchpad/SuiteFreeze/CAS）与 ComponentRegistry
                         ▲
L2  rsi/evolution/       无环演进控制内核 EvolutionKernel（仅通过 ComponentRegistry 消费契约，零具体领域依赖）
    rsi/components/      域无关通用组件：
                         • dedup.py         — 规范化 PTX / CUDA IR 指纹零成本前置去重（KernelAgent + ShinkaEvolve）
                         • islands.py       — 多岛屿 MAP-Elites + AdaEvolve 三层 G(t) 自适应 + 步石采样
                         • lineage_store.py — SQLite 关系谱系库、递归 CTE 兄弟失败查询、跨会话热启动与 RLVR 轨迹导出（KernelEvolve）
                         • refinery.py      — 双见证独立复验 & 反证优先知识精炼厂（CANNBot-RSI refinery.md 四公理）
                         • cas_store.py     — Blind OOD 守门的内容寻址原子晋升库（CAS）
                         ▲
L3  rsi/core/, codegen/, backends/, eval/, engine/
                         • SimBackend (CPU 并发语义仿真 + Wait-For Graph) & CudaBackend (S0-S3 含 compute-sanitizer 漏斗)
                         • RQGM 参数化红蓝对抗生成 + 永不入环的 Blind OOD 留出回归套件
                         • KernelEvolve 统一上下文算子 Proposer + EvoX 难度加权策略 Meta-Evolver + 三层 Meta-Scratchpad
                         ▲
L4  rsi/run_rsi.py       纯装配入口（Composition Root）
```

- [docs/rsi_single_gpu_design.md](docs/rsi_single_gpu_design.md)：单卡 D1–D6 死锁分析、P1–P5 设计空间与 v2 综述对齐架构说明。
- [docs/architecture.md](docs/architecture.md)：前期多方案权衡与放弃 CUDA MPS 的侵入性分析。
- [examples/baseline_hbm_sync.py](examples/baseline_hbm_sync.py)：单文件可运行的 PyTorch + CUDA C++ 基线原型。

## 快速运行（纯 CPU 即可跑通完整 v2 双环 RSI）

运行全部单元与集成测试（含四层无环依赖校验、PTX 去重、双见证与反证吊销、SQLite CTE、EvoX 策略演化与端到端闭环）：

```bash
python3 -m unittest discover -s tests -v
```

在无 GPU 机器上运行完整 v2 双环 RSI 演化实验（支持 `ampere_a100` / `hopper_h100` / `hopper_h20` / `ada_4090` / `stress_8sm`）：

```bash
python3 -m rsi.run_rsi --backend sim --gpu ampere_a100 --generations 40 --batch-size 5 --islands 4 --meta-interval 8 --output-dir outputs/a100_v2
```

运行完成后将在输出目录自动生成：
- `rsi_report.md`：帕累托前沿、Blind OOD 通关率、去重省算力统计、EvoX 策略演进、RQGM 红蓝对抗日志、双见证知识卡与三层 Meta-Scratchpad；
- `lineage.sqlite` & `trajectories_rlvr.jsonl`：可断点续跑、支持跨会话热启动（`--shared-lineage-db`）的关系谱系库与 L3 RLVR 轨迹数据集；
- `refinery/`：带 SHA-256 不可变观测文件（`obs/`）与追加事件账本（`ledger.jsonl`）的知识精炼厂；
- `cas/`：经 Blind OOD 守门通过后原子晋升的真实 CUDA C++ 与 `LD_PRELOAD` Hook Shim 源码包。

## 真机 NVIDIA GPU 运行与硅片校准

仓库已内置完整的真机执行栈（[rsi/cuda_runtime/](rsi/cuda_runtime/)）与 3 套可直接编译的冠军并发框架源码包（[candidates/](candidates/)）：

- `candidates/a100_p2_green_ctx_1t/`：A100 1-thread 零死锁冠军（2-SM Green Context + `sync_yield` + `sm_count` Hook）
- `candidates/h100_p2_green_ctx_1t/`：H100/H20 1-thread 零死锁冠军（8-SM Green Context + `sync_yield` + `sm_count` Hook）
- `candidates/h100_p1_zero_sm_tax_1t/`：H100/H20 零 SM 切分税变体（无 Green Context，适用于无手写全 SM 软屏障的框架）

在安装有 NVIDIA GPU + `nvcc` + `gcc` 的机器上直接执行（以 Hopper H20 `sm_90` 为例，A100 请将 `--gpu` 换为 `ampere_a100`）：

```bash
# 1. 编译单套冠军 .so 与 LD_PRELOAD Hook Shim
CUDA_ARCH=sm_90 bash candidates/h100_p2_green_ctx_1t/build_*.sh

# 2. 运行 Sim-to-Real 硅片校准（实测 2-SM 协同 RTT、有界跨流并发探针、Stream MemOps、CDP2 与 Green Context 同步行为）
python3 -m rsi.run_rsi --backend cuda --gpu hopper_h20 --calibrate

# 3. 直接在真机 GPU 上运行 v2 双环 RSI（自动开启 S0-S3 漏斗与进程组 SIGKILL 防死锁看门狗）
python3 -m rsi.run_rsi --backend cuda --gpu hopper_h20 --generations 20 --meta-interval 5 --output-dir outputs/silicon_run
```

