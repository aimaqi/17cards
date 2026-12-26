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

#### 从游戏画面自动读牌

在 Windows 上双击 **`advisor_cv.bat`**。等终端显示「画面识别已开启」再开始发牌。保持录屏同款的 16:9 欢乐斗地主 PC 窗口完整可见，将终端放在牌桌旁。程序通过 Windows 截取可见窗口，在 WSL 内识别，不保存截图，也不代点按钮。它按画面中的**实际操作**更新局面，轮到你时在终端显示建议。原先的 `advisor.bat` 仍可手动录牌。

项目当前的 WSL 环境已安装 OpenCV。新环境请额外安装 `pip install -e ".[vision]"`。从项目根目录也可以直接运行以下命令。

```bash
# Windows 实时取图，默认每秒采样 10 帧，连续两帧确认
bash tools/best.sh --screen
# 如果无法自动定位，可指定含标题栏的完整窗口，单位为屏幕物理像素
# 下面是录屏中的左上角 X、Y 和宽、高，实际位置可能不同
bash tools/best.sh --screen --region 84,148,1440,810
# 本地回放按视频时间打印动作与建议，支持 Windows 绝对路径
bash tools/best.sh --video "cv/12月26日 (1).mp4"
```

右边是下家（1），左边是上家（2），你在下方（0）。实时模式遇到缺失操作时，可直接按终端提示补录。若识别错了，输入 `undo` 撤回并暂停，补录后用 `go` 恢复。每条命令输入后按回车。

| 情况 | 命令 |
| --- | --- |
| 暂停、恢复、清空本局、退出 | `pause`、`go`、`reset`、`exit` |
| 补录开局 | `start 1 22AKQQ99776663333` 表示下家首叫 |
| 等待叫或抢 | `1` 表示是，`0` 表示否 |
| 等待底牌或加倍 | 例如底牌 `744`，加倍 `100` 表示只有你加倍 |
| 等待某家出牌 | 输入 `QQ`、`TTT77` 等牌面，`p` 表示不出，牌型有歧义时按提示选择编号 |

识别范围以这段录屏的普通叫抢模式、字体和布局为准。识别不了时请保持窗口无遮挡，优先使用与录屏相同的 1440×810 窗口。建议从发牌前开始，缺少的历史无法仅靠中途截图还原。规则引擎只支持普通加倍，未覆盖超级加倍、明牌等变体。录屏没有展示抢地主成功或有人加倍的实际画面，这些文字组合仅做过合成测试。

识别模板随代码提供，无需原视频。若要从同一份原始录屏重新提取字形，可运行 `python tools/build_vision_templates.py "cv/12月26日 (1).mp4"`。运行 `pytest tests/test_vision.py` 时，如果本地有该视频，还会核对流局、重发、叫抢、底牌、加倍以及第二局 25 个出牌或过牌动作。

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
