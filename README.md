# 17cards (`ddz`)

斗地主是流行于中国的一种扑克游戏。在与朋友打斗地主时，我们经常想知道怎么出牌更优。本项目利用AI系统提供了出牌的参考建议，用于交流和学习。请勿用于其他用途。

---

本项目是基于 **C++17 + PyTorch** 构建的单机三人斗地主 AI 系统（`classic_rob_v1` 经典叫/抢地主与加倍规则），包含完整的规则与搜索引擎、统一深度神经网络训练框架，以及支持手动录牌与画面识别的实时出牌建议工具。

> 注：本仓库仅托管源码、C++17 引擎、配置、测试与实验报告；模型权重（`*.pt`）、训练产物（`runs/`）与外部基线（`third_party/`）均已通过 `.gitignore` 排除。预训练权重请前往 [GitHub Releases](https://github.com/aimaqi/17cards/releases) 下载。

---

## 核心特性

- **统一大模型架构（`unified_v1` / P6-5 8h）**：11.4M 部署参数的单一共享主干（768 维 8 层残差块 + 256 维增量公共历史 GRU + 角色条件化调制 + 逐张牌数一元编码），无需堆叠外挂专家模型；训练期配备隐牌分布与队友意图辅助头（导出部署时自动剥离，零推理开销）。
- **零手工阈值确定性收尾（`forced_v1`）**：推理期叠加纯数学公开信息充分必胜证明（C++17 `closing.cc`），CPU 附加耗时约 0.2 ms，无任何人为启发式出牌阈值。
- **高水平外部盲测表现**：在 **1,622,016 桌（16,384 副全新隔离盲牌）** 纯策略盲测中，**不开启 3 秒搜索**即在统一叫抢与自由叫抢两种协议下全面显著击败 **DouZero-ADP**、**DouZero-WP** 与 **PerfectDou-public**（Holm 单侧 $p = 0.0003$）。
- **低延迟实时辅助**：CPU 纯策略单步推理仅约 **2.5 ms**；配合 CUDA 开启 `--gpu-search`（3 秒预算自适应蒙特卡洛搜索 `adaptive3` + 独立守护进程）时，典型响应约 **0.3 s**，零超时并支持自动降级回退。
- **多形态交互**：支持 Windows / Linux 原生终端快捷录牌，以及 Windows 下的游戏画面自动读牌（`advisor_cv.bat`，同时兼容 WSL2）。

---

## 外部盲测成绩（P6-5 8h，纯策略）

测试条件：规则 `classic_rob_v1`，FP32 纯策略推理（**未开启 3 秒搜索**），16,384 副全新隔离盲牌（共 1,622,016 桌），每副 3 个焦点席正反 6 桌轮换复式记分，全部对局均经逐手重放验证。数值为平均结算原分差及 95% 种子簇 Bootstrap 置信区间（正值表示我方领先），完整报告见 [P6-5-PROMOTION.md](P6-5-PROMOTION.md)：

| 对手 | 统一叫抢（`8h + forced_v1`） | 统一叫抢（`8h` 裸网络） | 自由叫抢（`8h` 含原生叫抢/加倍） | 绝对领先 Holm $p$ |
| :--- | ---: | ---: | ---: | ---: |
| **三家等权均值** | **+0.2143** `[+0.1972, +0.2319]` | **+0.2107** `[+0.1938, +0.2283]` | **+0.7124** `[+0.6779, +0.7485]` | — |
| **vs PerfectDou-public** | **+0.0890** `[+0.0646, +0.1141]` | **+0.0842** `[+0.0600, +0.1092]` | **+0.5502** `[+0.5052, +0.5971]` | `0.0003` |
| **vs DouZero-ADP** | **+0.2028** `[+0.1784, +0.2273]` | **+0.2006** `[+0.1761, +0.2251]` | **+0.7289** `[+0.6883, +0.7712]` | `0.0003` |
| **vs DouZero-WP** | **+0.3511** `[+0.3219, +0.3803]` | **+0.3474** `[+0.3183, +0.3766]` | **+0.8582** `[+0.8119, +0.9067]` | `0.0003` |

---

## 环境要求与支持平台

| 平台 | 支持情况 | 说明 |
| :--- | :--- | :--- |
| **Windows 10 / 11**（原生） | 原生完整支持 | 原生编译（MSVC）、CPU 纯策略 / CUDA `--gpu-search`、手动录牌（`advisor.bat`）、实时画面读牌（`advisor_cv.bat`）与自博弈训练；亦兼容 **WSL2 Ubuntu** |
| **Linux**（推荐 Ubuntu 22.04 / 24.04+） | 原生完整支持 | 支持编译、纯策略/GPU 搜索军师、视频回放、评测与自博弈训练 |

- **软件依赖**：Python 3.11+、CMake ≥ 3.18、C++17 编译器（Windows 使用 MSVC / Visual Studio Build Tools，Linux 使用 GCC / Clang）、PyTorch 2.7+。
- **硬件要求**：
  - **纯策略出牌建议**：仅需普通 x86_64 CPU 即可毫秒级运行，无需独立显卡；
  - **启用 `--gpu-search`（3 秒自适应搜索）或自博弈训练**：需要支持 CUDA 的 NVIDIA 显卡及对应驱动。

---

## 部署指南

### 1. 准备运行环境

#### Windows 10 / 11（原生部署，推荐）

1. 安装 **Python 3.11+**（推荐 Python 3.12）与 **Visual Studio Build Tools**（安装时勾选「使用 C++ 的桌面开发」，内置 MSVC 编译器与 CMake）。
2. 打开 **x64 Native Tools Command Prompt for VS**（或已配置好 MSVC / CMake 的终端），克隆仓库并创建虚拟环境：
   ```bat
   git clone https://github.com/aimaqi/17cards.git
   cd 17cards
   python -m venv .venv
   .venv\Scripts\activate

   :: 安装 PyTorch（纯 CPU 推理可直接安装 CPU 版；需要 --gpu-search 或训练请按 PyTorch 官网安装 CUDA 版）
   pip install --upgrade pip
   pip install torch

   :: 安装本项目依赖（含视觉读牌与测试工具）
   pip install -e ".[dev,vision]"
   ```
3. 编译 C++17 核心与搜索扩展：
   ```bat
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build --config Release -j
   ```
   编译完成后，会在 `ddz\` 目录下生成 `_ddz_cpp*.pyd` 与 `_ddz_search_cpp*.pyd`。
4. 后续直接运行 `advisor.bat` / `advisor_cv.bat` / `train.bat` 时，脚本会自动检测项目根目录的 `.venv\Scripts\python.exe` 并原生运行，**无需安装或启动 WSL2**。如虚拟环境在其他位置，可设置 `set DDZ_PYTHON=C:\path\to\python.exe`。

#### Linux（Ubuntu / Debian）

```bash
# 1. 安装基础编译与 Python 工具
sudo apt update
sudo apt install -y git build-essential cmake python3-venv python3-dev

# 2. 克隆仓库并创建虚拟环境
git clone https://github.com/aimaqi/17cards.git
cd 17cards
python3 -m venv .venv
source .venv/bin/activate

# 3. 安装 PyTorch（纯 CPU 推理可安装 CPU 版；需要 --gpu-search 或训练请按 PyTorch 官网安装 CUDA 版）
pip install --upgrade pip
pip install torch

# 4. 安装本项目依赖（如需视频回放可加 vision，需跑测试可加 dev）
pip install -e ".[dev]"

# 5. 编译 C++17 核心与搜索扩展（在 ddz/ 生成 _ddz_cpp*.so 与 _ddz_search_cpp*.so）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

#### Windows 10 / 11（WSL2 Ubuntu，可选兼容模式）

若你更习惯 Linux 编译链或已在 WSL2 中配置了训练环境：
1. 在 PowerShell（管理员）中执行 `wsl --install -d Ubuntu`，在 Ubuntu 内按上方 **Linux** 步骤部署并编译（CUDA 只需在 Windows 宿主机安装新版 NVIDIA 驱动即可透传至 WSL2）。
2. 当项目根目录**不存在**原生 Windows `.venv\Scripts\python.exe` 时，`advisor.bat` / `advisor_cv.bat` 会自动回落到 WSL2 运行，依次查找项目 `.venv/bin/python` 和 `/root/.venvs/ddz/bin/python`；也可在命令行中设置 Linux 路径的 `set DDZ_PYTHON=/home/<user>/venvs/ddz/bin/python` 指定 WSL 内的解释器。

### 2. 运行单元测试验证安装

在项目根目录激活虚拟环境（Windows 或 Linux 相同）后执行：

```bash
pytest tests/test_rules.py tests/test_unified.py tests/test_unified_closing.py
```

### 3. 下载预训练模型权重

前往 [GitHub Releases](https://github.com/aimaqi/17cards/releases) 下载最新版本的权重文件（推荐 **`v0.6.0`** 中的 `ddz-p6-5-8h-policy.pt`，可对照同页 `SHA256SUMS.txt` 校验完整性）：

- **方式 A（最简启动，直接指定权重路径）**：
  ```bash
  # CPU 纯策略自检
  python -m ddz.cli.advisor --checkpoint /path/to/ddz-p6-5-8h-policy.pt --check-model
  # 启动 CPU 纯策略实时建议
  python -m ddz.cli.advisor --checkpoint /path/to/ddz-p6-5-8h-policy.pt
  # 启动 CUDA 3 秒自适应搜索
  python -m ddz.cli.advisor --checkpoint /path/to/ddz-p6-5-8h-policy.pt --gpu-search
  ```

- **方式 B（配置为默认推荐版并开启 `forced_v1` 确定性收尾，支持直接双击 `advisor.bat` / `advisor_cv.bat`）**：
  1. 将下载的 `ddz-p6-5-8h-policy.pt` 放入 `runs/advisor/` 并以其完整 SHA-256 命名：
     ```bash
     # Linux / WSL
     mkdir -p runs/advisor
     cp /path/to/ddz-p6-5-8h-policy.pt \
       runs/advisor/5e482dc6c5d3651cd63e7d4993c0836e9cb3b837c0aa0c12bae4954bc14380be.pt
     ```
     ```bat
     :: Windows
     mkdir runs\advisor
     copy C:\path\to\ddz-p6-5-8h-policy.pt runs\advisor\5e482dc6c5d3651cd63e7d4993c0836e9cb3b837c0aa0c12bae4954bc14380be.pt
     ```
  2. 新建 `runs/advisor/active.json`：
     ```json
     {
       "schema": "ddz_advisor_v2",
       "stage": "P6-5 8h",
       "policy_sha256": "5e482dc6c5d3651cd63e7d4993c0836e9cb3b837c0aa0c12bae4954bc14380be",
       "closing_mode": "forced_v1",
       "fallback": "runs/p5-2/release/e2d14a336250e8c64fde35579b6eb21d54f1b31e0c0ab0a23587c9c778d2ced4.pt"
     }
     ```
  3. 核对加载状态：
     ```bash
     # Windows（原生或 WSL2 均可）
     advisor.bat --check-model
     advisor.bat --gpu-search --check-model

     # Linux / WSL
     bash tools/best.sh --check-model
     bash tools/best.sh --gpu-search --check-model
     ```

---

## 使用说明

### 启动方式一览

| 使用方式 | Windows 命令行 / 批处理 | Linux / WSL 项目根目录 |
| :--- | :--- | :--- |
| 手动录牌（CPU 纯策略） | `advisor.bat` | `bash tools/best.sh` |
| 手动录牌（CUDA 3 秒搜索） | `advisor.bat --gpu-search` | `bash tools/best.sh --gpu-search` |
| 画面自动读牌（CPU 纯策略） | `advisor_cv.bat` | `bash tools/best.sh --screen` |
| 画面自动读牌（CUDA 3 秒搜索） | `advisor_cv_gpu.bat`（或 `advisor_cv.bat --gpu-search`） | `bash tools/best.sh --screen --gpu-search` |

*(任意命令追加 `--check-model` 可仅检查模型与设备状态后退出；若未配置 `runs/advisor/active.json`，可通过 `DDZ_CHECKPOINT=/path/to/model.pt` 指定权重。)*

### 手动录牌快捷输入

- 牌面简写：`0` / `T` / `10` 表示 `10`，`X` 表示小王，`D` 表示大王；
- 常用控制：`undo` 撤回上一步，`r` 热重载模型，`exit` 退出（单敲 `q` / `Q` 会正常出单张 Q，不会误退出）。

### Windows 游戏画面自动读牌（`advisor_cv.bat`）

在 Windows 上运行 **`advisor_cv.bat`**（CPU 纯策略）或 **`advisor_cv_gpu.bat`**（CUDA 3 秒搜索，等价于 `advisor_cv.bat --gpu-search`），等待终端提示「画面识别已开启」后再开始发牌。保持 16:9 游戏窗口完整无遮挡可见，并将终端放在一旁即可。程序仅截取可见窗口做本地识别，不保存截图，也不代点游戏按钮，仅在轮到你操作时于终端输出参考建议。

```bash
# Windows 原生或 WSL2 实时取图（默认每秒采样 10 帧，连续两帧确认）
advisor_cv.bat
# 若无法自动定位窗口，可手动指定含标题栏的屏幕物理像素区域 (X,Y,W,H)
advisor_cv.bat --region 84,148,1440,810
# 离线视频回放验证（Windows / Linux / WSL 均可用）
python -m ddz.cli.advisor --video "/path/to/replay.mp4"
```

座位约定：你在下方（0），右侧为下家（1），左侧为上家（2）。实时模式下若识别漏帧或有误，可直接在终端输入指令纠偏：

| 情况 | 命令 |
| :--- | :--- |
| 暂停、恢复、清空本局、退出 | `pause`、`go`、`reset`、`exit` |
| 补录开局（如 `1` 表示下家首叫） | `start 1 22AKQQ99776663333` |
| 补录叫/抢地主 | `1` 表示是，`0` 表示否 |
| 补录底牌或三家加倍（你/下家/上家） | 例如底牌 `744`，加倍 `100` 表示仅你加倍 |
| 补录某家出牌 | 输入 `QQ`、`TTT77` 等牌面，`p` 表示不出 |

程序不识别倒计时皮肤，也不读取记牌器。叫抢阶段从自己的操作按钮和前面连续的叫抢标签确定首叫座位。出牌时按规则轮转，用自己的手牌、两家头像旁的余牌数字、出牌区的新牌或「不出」标签以及操作按钮交叉核对。换闹钟皮肤无需重建字模。

只有跟牌时连续两帧确认余牌未变，且自己的按钮或后续玩家经过核对的新动作证明轮次已前进，程序才会自动补记漏掉的「不出」。可以连续补两家，日志会标注「自动补录」。旧牌消失、按钮消失或单纯等待都不能证明有人过牌。对手牌面只清晰出现一帧时，还要有两帧确认的等量余牌减少及唯一合法牌型。

余牌数字可能比出牌动画先更新，默认采样率下会留约半秒等牌面。核对期间暂停建议。若仍缺牌或同一座位余牌再次变化，程序会显示「已停录」和缺牌座位。按提示从缺口开始逐手补录，输入 `go` 恢复。也可等下一局的发牌和叫抢按钮，程序会自动重新开始。主动输入 `pause` 后则需手动恢复。

在本地放置原视频 `cv/12月26日 (1).mp4` 后，运行 `python tools/build_vision_templates.py "cv/12月26日 (1).mp4"` 可重建字模。运行 `python -m pytest tests/test_vision.py -v` 可验证回放时序及防错逻辑。没有视频时只跳过依赖录屏的用例。

> 说明：当前视觉识别模板面向普通叫/抢与普通加倍模式（未覆盖超级加倍、明牌等变体）；建议从发牌前开启以完整跟踪出牌历史。

---

## 自博弈训练（进阶）

如需从零训练或微调模型，请根据本机 CPU 线程数与显卡显存修改 `configs/train_default.yaml`（或复制一份）后运行。`--arch` 支持 `large_v1` 和 `small_v1`：

```bash
# 经典底座自博弈训练（支持 --resume 断点续训）
python -m ddz.cli.train \
  --config configs/train_default.yaml \
  --rule classic_rob_v1 \
  --arch large_v1 \
  --run-dir runs/my_run
```

P6 统一网络（`unified_v1`）不走上面的入口，它的蒸馏冷启动与参考 KL 锚点强化学习流程见 [ddz/cli/distill_unified.py](ddz/cli/distill_unified.py) 与 [ddz/cli/train_unified.py](ddz/cli/train_unified.py)。

---

## 系统架构与目录结构

### 系统总体架构

```mermaid
flowchart TB
    subgraph UI["1. 交互与接入层 (CLI / Vision)"]
        direction LR
        MANUAL["手动录牌终端 (advisor.bat / best.sh)"]
        VISION["Windows 画面读牌 (advisor_cv.bat / ddz.vision)"]
        REPLAY["离线视频回放 (--video)"]
    end

    subgraph ADVISOR["2. 实时决策与调度层 (ddz/cli/advisor.py)"]
        direction TB
        TRACKER["公共牌桌状态机 (Table / Rule classic_rob_v1)"]
        ACTIVE["模型版本与回退管理 (runs/advisor/active.json)"]
        FAST["CPU 纯策略推理 (PolicyOnly FP32, ~2.5 ms)"]
        CLOSING["确定性收尾过滤 (certified.py / forced_v1, ~0.2 ms)"]
        WATCHDOG["CUDA 3秒搜索守护进程 (TimedSearch / watchdog.py)"]
    end

    subgraph SEARCH["3. 自适应搜索管线 (ddz/search/)"]
        direction LR
        BELIEF["隐牌世界采样 (sampler.py -> belief_dp.cc)"]
        CAND["候选动作筛选 (candidates.py)"]
        ROLLOUT["批量策略续打 (rollout.py -> batched_rollout.cc)"]
        ENDGAME["残局精确求解 (endgame.py -> alphabeta.cc)"]
    end

    subgraph CPP["4. C++17 核心与搜索引擎扩展 (cpp/)"]
        direction LR
        CORE["_ddz_cpp (牌型 moves.cc / 叫抢 auction.cc / 计分 score.cc / 线程池 env_pool.cc)"]
        SCORE["_ddz_search_cpp (closing.cc / belief_dp.cc / hand_plan.cc / batched_rollout.cc / alphabeta.cc)"]
    end

    subgraph TRAIN["5. 离线训练、评测与晋级闭环 (ddz/train/ & ddz/eval/)"]
        direction LR
        SAMPLER["GPU 常驻零同步采样器 (collector.py / env_pool)"]
        LEARNER["蒸馏冷启动 + MC-PPO + 参考KL锚点 (distill_unified / train_unified)"]
        ARENA["复式盲测竞技场 (vs PerfectDou / DouZero-ADP / DouZero-WP)"]
    end

    MANUAL --> TRACKER
    VISION --> TRACKER
    REPLAY --> TRACKER

    TRACKER --> FAST
    TRACKER --> WATCHDOG
    ACTIVE -.->|"加载现役权重 / 故障回退"| FAST
    ACTIVE -.->|"加载现役权重"| WATCHDOG

    FAST --> CLOSING
    WATCHDOG --> BELIEF
    BELIEF --> CAND
    CAND --> ROLLOUT
    CAND --> ENDGAME
    ROLLOUT --> CLOSING
    ENDGAME --> CLOSING

    TRACKER --> CORE
    CLOSING --> SCORE
    BELIEF --> SCORE
    ROLLOUT --> SCORE
    ENDGAME --> SCORE

    CORE --> SAMPLER
    SAMPLER --> LEARNER
    LEARNER --> ARENA
    ARENA -.->|"盲测验收通过后发布"| ACTIVE
```

### P6-5 8h 统一网络（`unified_v1`）与单步决策数据流

```mermaid
flowchart LR
    subgraph OBS["输入观测 (ActorBatch + CSR Legal)"]
        CARDS["7x15 牌张平面 + 逐张一元计数编码"]
        PUB["109维公共状态 + 剩余张数位编码"]
        HIST["完整公共出牌历史序列"]
        LEGAL["变长合法动作 CSR + 动作后残手 rem_feat"]
    end

    subgraph NET["P6-5 8h 统一网络 (11.4M 部署参数)"]
        GRU["增量历史编码器 (GruFullHistory 256)"]
        TRUNK["共享残差主干 (RoleTrunk: 768维 x 8 Pre-LN ResBlock)"]
        FILM["角色条件化调制 (Landlord/Farmer FiLM Affine)"]
        PLAY["统一出牌头 (UnifiedPlayHead: hand_after_unified_counts)"]
        BID["叫抢/加倍头 (BidHead: CALL/ROB/DOUBLE)"]
    end

    subgraph AUX["仅训练期外挂头 (导出 PolicyOnly 自动剥离)"]
        CRITIC["中心化评论家 (CentralizedCritic, 85-bin 分布价值)"]
        BHEAD["隐牌信念头 (BeliefHead)"]
        PHEAD["农民队友意图头 (PartnerHead: 持牌/控张/下步牌型)"]
    end

    subgraph OUT["推理输出"]
        LOGITS["统一 FP32 Logits (出牌与叫抢无分支合并)"]
        CERT["forced_v1 公开信息必胜证明 (closing_moves)"]
        ACT["最终推荐动作"]
    end

    HIST --> GRU
    CARDS --> TRUNK
    PUB --> TRUNK
    GRU --> TRUNK
    TRUNK --> FILM

    FILM --> PLAY
    LEGAL --> PLAY
    FILM --> BID

    FILM -.->|"训练期反向传播"| CRITIC
    FILM -.->|"训练期反向传播"| BHEAD
    FILM -.->|"训练期反向传播"| PHEAD

    PLAY --> LOGITS
    BID --> LOGITS
    LOGITS --> CERT
    CERT --> ACT
```

### 核心模块与目录结构

1. **C++17 规则与搜索引擎（`cpp/`）**
   - `_ddz_cpp`：牌型生成、叫/抢地主与加倍状态机、倍率结算、多线程环境池（`env_pool.cc`）。
   - `_ddz_search_cpp`：隐牌信念 DP（`belief_dp.cc`）、批量模拟续打（`batched_rollout.cc`）、手牌规划与公开信息确定性收尾证明（`hand_plan.cc`, `closing.cc`）、Alpha-Beta 残局求解（`alphabeta.cc`）。
2. **神经网络（`ddz/nn/`）**
   - 现役主架构 `unified_v1`（[unified.py](ddz/nn/unified.py)、[partner.py](ddz/nn/partner.py)）：共享残差主干 + 角色 FiLM 调制 + 增量 GRU 历史编码 + 逐张牌数一元编码 + 变长合法动作 CSR 评分头，导出参数约 **11.4M**。
   - 推理期可选纯数学收尾封装 [certified.py](ddz/nn/certified.py)（`forced_v1`）。
3. **训练与评测体系（`ddz/train/`、`ddz/eval/`）**
   - 零同步 GPU 常驻采样器、MC-PPO、Critic 预热、参考策略 KL 锚点正则、确定性断点续训，以及复式竞技场与 DouZero / PerfectDou 评测适配器。

```text
17cards/
├── cpp/                # C++17 核心规则引擎、多线程环境池与残局/搜索扩展
├── ddz/
│   ├── cli/            # 实时军师 (advisor.py)、推荐管理 (recommended.py)、训练与评测入口
│   ├── env/            # 规则封装、C++ 桥接、公开牌桌跟踪与动作编解码
│   ├── eval/           # 复式竞技场与外部基线评测接口
│   ├── nn/             # unified_v1 统一网络、确定性收尾封装、历史 GRU 与推理导出
│   ├── obs/            # 状态观测与 CSR 特征构造
│   ├── search/         # 自适应搜索 (adaptive3)、批量续打与超时守护进程
│   ├── train/          # GPU 采样器、MC-PPO、蒸馏与参考 KL 锚点学习器
│   └── vision/         # Windows 屏幕取图与牌面字形识别模块
├── configs/            # 架构、搜索与训练超参配置
├── tools/              # 军师启动脚本 (best.sh)、字形模板构建工具等
├── tests/              # 420+ 项规则、训练、搜索、收尾与视觉单元测试
├── advisor.bat         # Windows 手动录牌启动脚本
├── advisor_cv.bat      # Windows 画面识别自动读牌启动脚本
├── CMakeLists.txt      # C++17 / pybind11 构建配置
├── pyproject.toml      # Python 包与依赖定义
└── SPEC.md             # 系统架构设计书
```

---

## 演进里程碑

- **P0 – P5-3**：完成 C++17 核心与搜索扩展、高吞吐 GPU 常驻训练管线与长程自博弈，建立 DouZero / PerfectDou 外部复式评测体系。
- **P6-0 – P6-5**：升级至 11.4M 统一架构 `unified_v1`（消除外挂专家头），引入逐张计数一元编码、队友意图辅助监督、三轨均衡对手池与参考策略 KL 锚点，配合纯数学 `forced_v1` 收尾在 162 万桌盲测中全面超越 P5-3 及三大外部基线，并正式切换为默认现役版本（详见 [P6-5-PROMOTION.md](P6-5-PROMOTION.md)）。

---

## License

本项目采用 [MIT License](LICENSE) 开源。
