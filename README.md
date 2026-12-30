# cuda-persistent-sync

探索在普通 AI 框架（以 PyTorch 为代表）计算过程中，如何以**低侵入、无 MPS 依赖、不阻塞主模型**的方式，在单张 GPU 上构建**极简副流（最低 1 thread、μs 级 GPU 侧调度、禁止高频 Host 下发）**与主计算流的零死锁 HBM 协同并发框架，并通过**双后端 RSI（Recursive Self-Improvement）框架**自动分析和演化出帕累托最优方案。

## 核心架构与双后端设计

```text
rsi/
├── core/        # ConcurrencyGenome 并发框架基因模型（覆盖 P1..P5 范式与正交协议基因）
├── codegen/     # 从任意 Genome 自动生成可编译的真实 CUDA C++ + LD_PRELOAD 源码
├── backends/
│   ├── base.py          # 统一 ExecutionBackend 契约 + [CUDA_SPEC]/[NEEDS_SILICON] 硬件画像
│   ├── sim_backend.py   # 轻量单卡并发语义仿真 + Wait-For Graph 死锁环分析（无 GPU 即可高速跑）
│   └── cuda_backend.py  # 真实 PyTorch + CUDA C++ / Driver API 执行与真机校准后端（有卡一键切换）
├── eval/        # 不可变评估核（Tier 0 静态审计 + Tier 1 D1-D6/对抗死锁刑讯 + Tier 2 微秒压测）
├── engine/      # 双环 RSI 引擎（MAP-Elites + 精确三维超体积 + 因果诊断 Proposer + Meta-Evolver）
└── run_rsi.py   # 命令行入口
```

- [docs/rsi_single_gpu_design.md](docs/rsi_single_gpu_design.md)：单卡 D1–D6 死锁机理分析、P1–P5 设计空间与双后端 RSI 详细设计。
- [docs/architecture.md](docs/architecture.md)：前期架构权衡与放弃 CUDA MPS 的原因分析。
- [examples/baseline_hbm_sync.py](examples/baseline_hbm_sync.py)：单文件可运行的 PyTorch + CUDA C++ 基线原型。

## 快速运行（纯 CPU 即可跑通完整双环 RSI）

运行单元与集成测试：

```bash
python3 -m unittest discover -s tests -v
```

在无 GPU 机器上运行完整单卡双环 RSI 演化实验（支持 `ampere_a100` / `hopper_h100` / `ada_4090` / `stress_8sm`）：

```bash
python3 -m rsi.run_rsi --backend sim --gpu ampere_a100 --generations 36 --meta-interval 8 --output-dir outputs/a100_run
```

运行完成后将在 `outputs/a100_run/` 生成：
- `rsi_report.md`：包含种子死锁体检表、帕累托前沿架构对比、外环 Meta-RSI 对抗演化日志与蒸馏出的单卡硬件铁律；
- `single_gpu_deadlock_laws.json`：结构化单卡死锁规律库；
- `pareto_cuda/`：每个帕累托优胜架构对应的**真实 CUDA C++ 源码与薄层 Hook Shim**，接入 GPU 后可直接切换 `--backend cuda` 进行真机校准与复核。
