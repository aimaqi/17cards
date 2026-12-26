# 17cards (`ddz`)

基于 **C++17 + PyTorch** 构建的单机高吞吐三人斗地主 AI 系统（`classic_rob_v1` 经典抢地主 + 加倍规则），在本地 **Ryzen 9 9950X3D + RTX 5080 (16 GB) + WSL2** 环境下完成训练、评测与实战部署。

> 注：本仓库仅托管核心代码、C++17 引擎、配置、测试与阶段实验报告。模型权重（`*.pt`）、训练目录（`runs/`）与第三方基线（`third_party/`）均已通过 `.gitignore` 排除。

---

## 核心特性

- **强外部实战基准**：在 **851,968 桌**（16,384 副全新隔离保留牌）纯策略盲测中，现役模型 **P5-3** 在不开启 3 秒搜索的情况下，于统一叫抢与自由叫抢两种协议下均显著击败 **DouZero-ADP**、**DouZero-WP** 与 **PerfectDou-public**（Holm 校正单侧 $p = 0.0003$）。
- **单机高吞吐自博弈训练**：C++17 多线程环境池 + 零同步 GPU 常驻自博弈管道 + 32 对齐分桶 GRU（`H-bucketed cuDNN GRU`）+ Fused AdamW，在 RTX 5080 上训练吞吐约 **35.7k valid rows/s**。
- **实时对局军师**：提供 Windows 一键启动脚本 `advisor.bat` 与 WSL 启动脚本 `tools/best.sh`；纯策略单步仅需数毫秒 CPU 推理，开启 3 秒自适应搜索（`adaptive3`）时在 RTX 5080 上实测 P50 **0.92 s**、P95 **1.44 s**、最慢 **1.72 s**、零超时。
- **完备工程保障**：确定性断点续训、预步长 KL 守卫、C++ 残局连出/Alpha-Beta 求解器，以及 40+ 个单元测试套件覆盖规则、拍卖、搜索、合作与 CLI 交互。

---

## 外部盲测成绩（P5-3 纯策略）

测试条件：版本 `main@18def9e`，规则 `classic_rob_v1`，FP32 纯策略推理（**未开启 3 秒搜索**），16,384 副全新隔离种子，每组 6 桌全角色轮换复式记分，结果全部经逐手重放校验。数值为平均结算原分差及 95% 种子簇 Bootstrap 置信区间（正数代表我方领先）：

| 对手 | 统一叫抢（纯出牌） | 自由叫抢（含原生叫抢/加倍） | Holm 单侧 $p$ |
| :--- | ---: | ---: | ---: |
| **三家等权均值** | **+0.1901** `[+0.1741, +0.2061]` | **+0.6358** `[+0.5981, +0.6747]` | — |
| **vs DouZero-ADP** | **+0.1854** `[+0.1626, +0.2079]` | **+0.6577** `[+0.6056, +0.7113]` | `0.0003` |
| **vs DouZero-WP** | **+0.3119** `[+0.2886, +0.3354]` | **+0.7742** `[+0.7296, +0.8194]` | `0.0003` |
| **vs PerfectDou-public** | **+0.0729** `[+0.0494, +0.0977]` | **+0.4754** `[+0.4255, +0.5258]` | `0.0003` |

### 相对 PerfectDou-public 的分项诊断（统一叫抢）

- **优势区间**：地主位净分 **`+0.1783`** `[+0.0901, +0.2673]`；按三家总余牌拆分，**中盘（19–36 张）贡献 `+0.0502`**（约占全部纯出牌优势的 69%），残局（1–18 张）贡献 `+0.0116`。
- **已知短板（P6 重点攻关）**：双农同时替换时，农民一方胜率偏低 **`-1.42%`**（靠负局少丢分使双农每人净分为 `+0.0395`）；开局阶段（37–54 张）整体基本打平（`+0.0111`）。

---

## 系统架构

1. **规则引擎与 C++17 核心（`cpp/`）**
   - `_ddz_cpp`：牌型生成、叫/抢地主与加倍状态机、倍率结算、多线程环境池（`env_pool.cc`）。
   - `_ddz_search_cpp`：信念动态规划（`belief_dp.cc`）、批量模拟续打（`batched_rollout.cc`）、手牌规划与连出检测（`hand_plan.cc`, `closing.cc`）、Alpha-Beta 残局求解（`alphabeta.cc`）。
2. **神经网络（`ddz/nn/`，`large_v1`）**
   - 训练参数量约 **3.01M**（部署约 **2.68M**）。
   - 结构包含手牌与公共信息编码器、增量式公共历史 GRU 编码器、变长合法动作 CSR 评分头，以及价值与对手手牌信念辅助头。
3. **训练框架（`ddz/train/`）**
   - Monte-Carlo PPO + 历史快照/锚点联赛池 + 均分 Minibatch + 预步长 KL 早停 + Cosine LR 衰减。
   - 详见架构书 [SPEC.md](SPEC.md) 与阶段实验记录 `P0-RESULTS.md` ~ `P5-SELFPLAY.md`。

---

## 目录结构

```text
17cards/
├── cpp/                # C++17 核心规则引擎、多线程环境池与残局/搜索扩展
├── ddz/
│   ├── cli/            # 训练入口 (train.py)、实时军师 (advisor.py)、评测与分析工具
│   ├── env/            # 规则封装、C++ 桥接与动作编解码
│   ├── eval/           # 复式竞技场、DouZero / PerfectDou 对战接口
│   ├── nn/             # large_v1 网络、历史 GRU 与推理加速
│   ├── obs/            # 状态观测与历史特征构造
│   ├── search/         # 自适应搜索、批量模拟续打与残局求解
│   └── train/          # GPU 常驻采样器、MC-PPO 学习器与联赛池
├── configs/            # 本地训练超参配置 (local_5080.yaml)
├── tools/              # 现役军师启动脚本 (best.sh) 与阶段训练脚本
├── tests/              # 规则、训练、搜索、残局与 CLI 单元测试
├── advisor.bat         # Windows 一键启动实时对局军师
├── train.bat           # Windows 一键启动 / 断点续训
├── CMakeLists.txt      # C++17 / pybind11 构建配置
├── pyproject.toml      # Python 包与依赖定义
└── SPEC.md             # 系统架构设计书
```

---

## 快速开始

### 1. 环境准备（WSL2 Ubuntu + CUDA）

建议 Python 3.11+、PyTorch 2.7+（CUDA）、CMake 与 C++17 编译器：

```bash
python3 -m venv /root/.venvs/ddz
source /root/.venvs/ddz/bin/activate
pip install -e ".[dev]"
```

构建 C++17 扩展（`_ddz_cpp` 与 `_ddz_search_cpp`）：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### 2. 运行测试

```bash
pytest tests/test_rules.py tests/test_training.py
```

### 3. 启动实时对局军师

在持有已验收模型权重的前提下：

- **Windows**：双击或运行 `advisor.bat`
- **WSL / Linux**：
  ```bash
  bash tools/best.sh
  # 检查默认模型状态
  bash tools/best.sh --check-model
  # 启用 GPU + 3 秒自适应搜索（需 CUDA）
  bash tools/best.sh --device cuda --search-profile adaptive3
  ```

快捷牌面与控制指令：
- `0` / `T` / `10` 表示 `10`，`X` 表示小王，`D` 表示大王；
- `undo` 撤回上一步，`r` 重新加载，`exit` 退出（单敲 `q` / `Q` 会正常出单张 Q，不会误退出）。

### 4. 启动自博弈训练

- **Windows**：运行 `train.bat`（自动检测 `runs/classic_large_v1/ckpt_latest.pt` 进行断点续训）
- **WSL / Linux**：
  ```bash
  python -m ddz.cli.train \
    --config configs/local_5080.yaml \
    --rule classic_rob_v1 \
    --arch large_v1 \
    --run-dir runs/classic_large_v1
  ```

---

## 阶段里程碑与后续规划

- **P0 – P2.6**：修复断点续训、PPO Minibatch 均衡与 KL 守卫；落地增量 GRU 与零同步 GPU 常驻训练管道；建立 DouZero / PerfectDou 外部评测体系。
- **P3 – P5-3**：完成长程自博弈、Cosine 衰减与多角色/中盘专项优化，确立 **P5-3** 为当前默认现役版本。
- **下一阶段（P6 规划）**：
  1. 完成 3 秒搜索（4 桌 FP32 续打原型）对 PerfectDou 的小规模净分标定与真人实战采集；
  2. 面向“双农胜率提升 + 开局决策强化”设计更大容量的端到端主干架构，充分释放 16 GB 显存算力。

---

## License

本项目采用 [MIT License](LICENSE) 开源。
