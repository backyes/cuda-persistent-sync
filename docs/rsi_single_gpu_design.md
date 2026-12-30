# 单卡多 Kernel 并发死锁分析与双后端 RSI 框架设计

## 1. 聚焦后的核心问题定义

暂时剥离多卡/跨机通信迭代，将问题收束为**单张 GPU 上的主/副流并发协同框架探索**：

- **主计算流（Main Stream）**：运行普通 PyTorch AI 模型计算（GEMM、Attention、Elementwise 等），**黑盒不可大幅改造**，可能触发 Legacy Default Stream 0、随机 `torch.cuda.synchronize()`、`cudaFree()` 显存回收、100% 满 SM 算子、`cudaLaunchCooperativeKernel`、手写全卡软屏障以及 CUDA Graph 捕获重放。
- **副调度流（Side Stream）**：
  - **资源底线**：最低 **1 个 thread**（1 个 CTA / 1 个 Warp 槽位，`<<<1, 1>>>`，极低寄存器、0 Shared Memory）；
  - **时延目标**：与主计算流直接通过 **HBM 同步协同**，达到 **μs 级响应与往返调度延迟**；
  - **Host 约束**：**禁止 μs 级高频 Host Kernel Launch**（稳态运行期间 Host 侧发射率逼近 0）；
  - **系统约束**：**无 CUDA MPS**（避免容器 Sidecar、Daemon 与故障连坐）。

**RSI 框架的目标**：自动化分析单卡死锁行为，持续演化并发现满足「零死锁 + μs 级响应 + 极低 Host 发射率 + 主模型极低拖慢 + 极小 SM 足迹」帕累托最优的主/副流并发框架，并直接产出可编译的真实 CUDA C++ 实现。

---

## 2. 单卡多 Kernel 死锁全景（D1–D6 刑讯基准）

| 编号 | 死锁类型 | 底层硬件/驱动触发机理 |
| :--- | :--- | :--- |
| **D1** | **Stream 0 隐式全局屏障** | 主模型使用 Legacy Default Stream (`0`)，与非 `cudaStreamNonBlocking` 副流形成双向隐式等待。 |
| **D2** | **Hyper-Q 硬件队列队头阻塞** | `CUDA_DEVICE_MAX_CONNECTIONS=1` 或流哈希碰撞导致主/副流共用同一硬件工作队列，在 HBM 跨流同步时形成队列级死锁环。 |
| **D3** | **同 Context 全设备同步死锁** | `cudaDeviceSynchronize()` 或同步 `cudaFree()` 等待当前设备 Context 下全部流排空，若副流永不退出即卡死。 |
| **D4** | **满 SM 算子双向依赖饿死死锁** | 主流满 SM 算子占满所有 SM 槽位后在 HBM 上等副流回应，而副流尚未上卡（或中途退出后无法重新抢占 SM）。 |
| **D5** | **全卡协同与软屏障资源死锁** | 主流发射 `cudaLaunchCooperativeKernel` 或手写全卡 SM 数量软屏障 Kernel；副流占住 1 个 SM 的一角导致凑不齐全部 SM（或 Green Context 未 Hook SM 数量导致 `cudaErrorCooperativeLaunchTooLarge` / 软屏障死锁）。 |
| **D6** | **CUDA Graph 捕获与重放死锁** | 主流 + HBM 握手被捕获进 CUDA Graph 反复 replay，若门铃序号为 Host 捕获期常量，第二次 replay 即陷入序列号停滞死锁或校验和错误。 |

---

## 3. 候选并发框架设计空间（P1–P5 范式 × 正交协议基因）

每个候选并发框架由 `ConcurrencyGenome` 完整刻画，并可通过 `rsi/codegen/cuda_emitter.py` 直接生成对应的真实 CUDA C++ / PyTorch 扩展源码：

1. **`P1_persistent_hook`**：高优先级 Non-blocking 常驻 `<<<1, 1>>>` + 薄层拦截（Stream-0 重定向、`cudaDeviceSynchronize`/`cudaFree`/`cudaLaunchCooperativeKernel` 毫秒级退让与重拉）。
2. **`P2_green_ctx`**：CUDA 12.4+ Green Contexts 同进程 SM 硬切分（`green_ctx_complementary` + `cuDeviceGetAttribute`/`cudaGetDeviceProperties` SM 数量虚拟化 Hook，配合退让策略）。
3. **`P3_cdp2_tail`**：CUDA Dynamic Parallelism v2（`cudaStreamTailLaunch`）GPU 端微周期自续发，实现 0 Host Launch 并在周期边界释放 SM。
4. **`P4_cond_graph`**：CUDA 12.4+ Device-Side Conditional Graph（`CU_GRAPH_COND_TYPE_WHILE`），由 GPU 前端命令处理器自治循环驱动 1-thread 调度微核。
5. **`P5_hybrid_dormant`**：混合「硬件休眠门控 + 突发常驻」——空闲时退出 SM 或阻塞在 `cuStreamWaitValue64`（0 SM 占用），主计算敲响 HBM 门铃后进入亚微秒紧循环连续处理整波调度，空闲超时 $T_{\text{idle}}$ 自动退场。

**正交控制基因**：`side_threads`（1–256）、`stream0_policy`、`hw_queue_isolation`、`sync_yield_hook`、`coop_yield_hook`、`sm_partition_mode`、`sm_count_hook`、`hbm_signal_mode`（含 GPU 侧 `atomicAdd` 动态序号兼容 CUDA Graph）、`hbm_wait_mode`（`1t_spin` vs `cuStreamWaitValue64`）、`poll_backoff_ns`（`__nanosleep` 退避）、`idle_exit_us`、`ready_handshake`、`rearm_mode`。

---

## 4. 双后端架构：无 GPU 高速演化 → 有 GPU 一键接管

```text
rsi/
├── core/         # ConcurrencyGenome 数据结构与验证
├── codegen/      # 从 Genome 自动生成真实 CUDA C++ / PyTorch 扩展源码
├── backends/
│   ├── base.py          # 统一 ExecutionBackend 抽象契约
│   ├── sim_backend.py   # 轻量单卡并发语义仿真 + Wait-For Graph 死锁环分析（纯 CPU 可跑）
│   └── cuda_backend.py  # 真实 PyTorch + CUDA C++ / Driver API 执行后端（有卡切换）
├── eval/         # 不可变评估核（Tier 0 静态审计 + Tier 1 D1~D6 刑讯 + Tier 2 微秒性能评估）
├── engine/       # 双环 RSI 引擎（MAP-Elites + 3D Hypervolume + 因果诊断 Proposer + Meta-Evolver）
└── run_rsi.py    # 主入口 CLI
```

### Sim-to-Real 诚实边界与标签机制
`SimBackend` 中每条硬件规则与时延参数均显式标记来源：
- **`[CUDA_SPEC]`**：CUDA 官方编程规范保证的语义（Stream 0 隐式全局同步、Cooperative Launch 驻留校验、Graph 静态参数捕获、非抢占式 CTA 槽位分配等）；
- **`[NEEDS_SILICON]`**：依赖具体驱动与显卡架构的待实测边界（如 CUDA 12.4+ 中 `cudaDeviceSynchronize()` 跨 Green Context 的精确阻塞行为、Hyper-Q 内部真实队列映射、各硬件微架构下 `cuStreamWaitValue64` / `cudaStreamTailLaunch` 的真实微秒开销）。

后续部署到真实 GPU 机器后，执行 `--backend cuda --calibrate` 即可先运行真机微基准校准 `[NEEDS_SILICON]` 参数，再直接在真机跑完帕累托精英复核与继续进化。

---

## 5. 性能目标评估与双环 RSI 进化

### 5.1 三级评估漏斗
- **Tier 0（静态规则审计）**：校验副流资源（线程数、寄存器、Shared Memory）、禁止 MPS 侵入、评估软件栈侵入度得分。
- **Tier 1（D1–D6 + 对抗刑讯套件，独立子进程 + 硬超时）**：输出精确 `DEADLOCK` 依赖环与根因标签（`root_cause_tag`），并校验端到端 HBM 数据指纹防偷懒。
- **Tier 2（多工况 A/B/A/B 交错微秒压测）**：
  - 覆盖 **Decode 短窗（120 μs）**、**Prefill 满 SM 长窗（2500 μs）** 与 **混合抖动 + 周期同步** 三大工况；
  - 输出四大核心性能维度：
    1. **μs 级响应与往返延迟**：$\tau_{\text{react}}$ (P50 / P99, μs) 与 $\tau_{\text{rtt}}$ (P50 / P99, μs)；
    2. **Host 算子下发抑制率**：$\text{Host\_Launch\_Ratio} = \text{Host\_Side\_Launches} / N_{\text{sched\_ticks}}$（目标 $\to 0$）；
    3. **主模型保护度**：$\Delta T_{\text{main,P50}}$ 与 $\Delta T_{\text{main,P99}}$（主模型拖慢率）；
    4. **极简资源足迹**：副流 SM 占比（含 Green Context 切分或单 SM 槽位占用）与 L2/发射槽位干扰率。

### 5.2 三维帕累托前沿与超体积（Hypervolume）
对通关全部硬门槛（D1–D6 + 对抗用例 + 数值指纹 + Host 发射率红线）的候选框架，构造三维最大化目标向量 $(f_{\text{lat}}, f_{\text{main}}, f_{\text{res}})$：
- $f_{\text{lat}} = \frac{1}{1 + \tau_{\text{react,P99}} / 10\text{ }\mu\text{s}}$（微秒级响应能力，含满 SM 尾延迟惩罚）
- $f_{\text{main}} = \max(0, 1 - \Delta T_{\text{main,P99}} / 0.15)$（主模型零干扰保护度）
- $f_{\text{res}} = \max(0, 1 - \text{SM\_Ratio} / 0.15 - 0.5 \cdot \text{Intrusiveness\_Norm})$（极简资源与低侵入度）

### 5.3 双环闭环机制
- **内环（Object-Level）**：MAP-Elites 分桶维持 `[范式 P1~P5]` × `[抗全 SM 隔离等级]` 多样性，基于死锁依赖环与微秒瓶颈分布进行**因果假设驱动变异 / 跨范式杂交**（支持内置零依赖因果演化器与可插拔 LLM API 适配器）。
- **外环（Meta-RSI）**：
  1. **硬件死锁铁律蒸馏**：从全部失败/死锁样本中提炼经验定律写入 `rsi/knowledge/single_gpu_deadlock_laws.json`；
  2. **对抗刑讯用例共进化**：审计当前帕累托冠军的隐含假设（如手写全 SM 软屏障、连续双 `empty_cache`、8 SM 极限压力卡争抢），经纯主模型基线校验合法后动态注入评估器并重评档案库；
  3. **算子策略自适应与回滚**：根据各变异算子带来的真实 $\Delta \text{HV}$（帕累托超体积增量）更新算子配额，若策略退化自动回滚。

---

## 6. v2 架构跃迁：对齐《RSI 学术综述（2026）》的六大系统级升级

对照团队编制的《14_递归自我改进（RSI）学术综述》对 **Meta KernelEvolve（ISCA'26）**、**Sakana AI ShinkaEvolve（ICLR'26）**、**UC Berkeley AdaEvolve / EvoX**、**华为昇腾 CANNBot-RSI**、**Meta PyTorch KernelAgent** 与 **Red Queen Gödel Machine（RQGM）** 的一线实证解剖，我们将本仓库从 v1 升级至 **v2 工程级架构**：

| 升级维度 | 综述来源 | v1 短板 | v2 架构落地实现 |
| :--- | :--- | :--- | :--- |
| **1. 四层严格无环依赖契约 + `ComponentRegistry` + Suite Freeze + CAS** | Ch. 8 华为 `CANNBot-RSI` | 控制循环直接硬耦合具体后端与归档类 | 新增零内部依赖 L1 [`rsi/interface/`](../rsi/interface/__init__.py) 与仅消费注册表的 L2 [`EvolutionKernel`](../rsi/evolution/kernel.py)；每个周期执行 `SuiteFreezeSnapshot` 冻结评测集，并由 [`ContentAddressedPromotionStore`](../rsi/components/cas_store.py) 实施哈希原子晋升 |
| **2. 多岛屿 `AdaEvolve` 三层自适应 $G_t^{(k)}$ + `EvoX` 难度加权策略演化** | Ch. 6 `ShinkaEvolve` / `AdaEvolve` / `EvoX` / `OpenEvolve` | 单池固定探索率 + 外环仅微调 6 个标量权重 | [`MultiIslandAdaEvolveArchive`](../rsi/components/islands.py) 落地 L1 探索强度 $I_t^{(k)}$、L2 全局归一化跨岛 UCB 与动态创岛、L3 全局停滞 System-2 Meta-Guidance 及步石采样；[`MetaEvolver`](../rsi/engine/meta_evolver.py) 以 EvoX 难度加权 $J(S_t \mid D_t)$ 演化并热替换整套 `SearchStrategySpec`（带回滚） |
| **3. 规范化 PTX / CUDA 指纹零成本前置去重** | Ch. 9 `KernelAgent ptx_fingerprint.py` + Ch. 6.1 消融 | 仅改无关基因产生大量伪多样性候选，浪费评估预算 | [`CanonicalFingerprintDeduplicator`](../rsi/components/dedup.py) 剥离注释与调试指令并稠密重编号 PTX 寄存器/标签（CPU 侧同步规范化 CUDA C++ 与有效语义），评估前零成本拦截等价候选（遵循 ShinkaEvolve 消融结论，省去昂贵 LLM 裁判） |
| **4. SQLite 关系谱系库 + 三层 `Meta-Scratchpad` + 统一上下文算子** | Ch. 0 `KernelEvolve` + Ch. 4.11 `CommEvolve` + Ch. 6.1 | 单次内存 JSON，无法查兄弟失败、无法跨会话复用，且算子模板割裂 | [`SqliteLineageStore`](../rsi/components/lineage_store.py) 落地关系表 + 递归 CTE 谱系查询 + 兄弟失败避坑 + 跨会话热启动 + `trajectories_rlvr.jsonl`（预留 L3 双速蒸馏接口）；[`CausalEvolutionProposer`](../rsi/engine/proposer.py) 引入 KernelEvolve 风格上下文感知统一算子与两阶段条件检索 |
| **5. 双见证独立复验 & 反证优先知识精炼厂** | Ch. 8.3 `refinery.md` + Ch. 12.2 演化安全 | 观察一次失败即写入定律，存在自证幻觉与静默腐化 | [`DualWitnessKnowledgeRefinery`](../rsi/components/refinery.py) 强制执行四公理：SHA-256 不可变 `.obs` 出处链、追加账本实时现算状态、`≥2` 独立见证晋升 `established`、以及**反例 `REFUTE` 最高优先级立即吊销** |
| **6. `RQGM` 参数化红蓝共进化 + 盲测 OOD 回归守门 + `S0–S3` 并发漏斗** | Ch. 11 `RQGM` + Sec. 4.9 + Ch. 0.3 教训 2/4 + Ch. 12.1 | 仅 4 条静态对抗用例；缺少防 78.26% 非单调过峰退化的盲测集 | [`RedTeamAdversarialGenerator`](../rsi/eval/torture_suite.py) 动态演化复合对抗压力用例；新增永不入搜索环的 **Blind OOD 留出套件**守门 CAS 晋升；[`CudaBackend`](../rsi/backends/cuda_backend.py) 明确拆清 S0 零锁卡 PTX 静态筛 → S1 独立 `compute-sanitizer` 零竞态门禁 → S2 低扰动 `%globaltimer` → S3 OOD 回归 |

> **务实裁剪说明（遵循综述 Sec. 4.10）**：本阶段聚焦单卡并发框架发现，刻意**不引入**重型在线权重 RLVR 训练引擎（veRL/AReaL）与高 Token 成本的 LLM-as-a-Novelty-Judge，仅通过 `trajectories_rlvr.jsonl` 预留双速混合 RSI 的慢环接口。

