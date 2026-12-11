# SPEC.md · 单机三人斗地主 AI

版本 1.2 ｜ Python / PyTorch，热路径 C++17 / pybind11 ｜ Ryzen 9 9950X3D、32 GB 主存、RTX 5080 16 GB（WSL2 Ubuntu / Linux 原生）。默认玩法为三人无癞子的叫地主／抢地主，单桌出牌截止 3.00 秒。7–14 天是首轮训练与开发实验的预算，正式盲测按实测桌数/小时另排。交付冻结权重、规则与推理配置、可重放牌谱及分角色配对评估报告。

第一项棋力验收是纯策略在固定地主规则下对 DouZero-ADP 取得正的配对净分，且 95% 置信区间下界大于零。完整叫抢、三秒搜索和人类对局分别验收。本文的速度、棋力和训练日程均为设计目标。

## 1. 核心算法选型与数学建模

### 1.1 比赛规则与客户端核验

| 配置 | 开局与用途 | 结算 |
|---|---|---|
| `dz_fixed_v1` | Phase 1，给定地主及原始底牌，20/17/17；合法牌及歧义判定以冻结提交的 `kwai/DouZero` 环境为准 | 官方评估程序计分，地主 ±2、每个农民 ∓1，再乘实际炸弹和火箭倍率；关闭春天、叫抢、个人加倍 |
| `classic_rob_v1` | 默认叫抢模式，研究房规。三人 54 张，无癞子、无明牌、无底牌花色奖励，底分 1 | 叫抢、三席封闭加倍、炸弹、火箭、春天，无封顶，计个人净分 |

`classic_rob_v1` 可直接用于自博弈与同房规比赛。目标客户端为腾讯《欢乐斗地主》经典洗牌场。公开产品介绍区分经典、不洗牌与癞子等玩法，尚缺能逐项核对目标房间的实机规则页或牌谱。规则清单保存 `client_build`、房间名、日期、证据标识、输入局面及预期结果。当前各项客户端匹配状态均为 `unverified`。 [腾讯《欢乐斗地主》产品介绍](https://www.taptap.cn/app/6517) · [DouZero 固定地主计分实现](https://github.com/kwai/DouZero/blob/main/douzero/env/game.py)

| 核对项 | 用于重放或核分的边界局面 |
|---|---|
| 首叫、回抢与重发 | A 不叫、B 叫、C 抢后的合法行动者，A 叫后两人连续抢，三家全拒后的发牌与倍率 |
| 加倍与可见性 | 地主与两个农民分别加倍，确认资格、提交顺序、公开时点和两条结算边 |
| 结算 | 打出炸弹／火箭、最后一手炸弹、春天／反春天、连续翻倍触达封顶附近的结算单，以及底牌奖励或明牌选项 |
| 组合牌型 | 飞机带同点单翅或双王、四带二单同点、可作两种声明的牌，核对客户端能出的牌及能压的牌 |

规则配置、动作顺序、计分程序、证据清单与权重一起写入 manifest。逐项核对通过后，才能在报告中声明匹配该版本该房间。发现差异则保留此研究房规，给客户端规则分配新 `rule_id`，更新对应的动作编码、观察可见性及终分支持集，回放通过后再安排该版本的长训。固定地主训练可先行。以下五条定义 `classic_rob_v1`。

1. **发牌与叫地主。** 三家各 17 张，余 3 张暗底。座号 0、1、2 按实际行牌方向递增并模 3。均匀抽首叫座；从该座依次 `NO_CALL/CALL`。三人全拒则重洗 54 张、重抽首叫座、清除本副牌公开历史，原三席策略继续同一场直至结算。**评估与审计**保留场 ID 并按整场最终个人净分计分；**自博弈训练**默认启用 `redeal_target=zero_bootstrap`，即全拒流局时将作废牌局的训练轨迹以终分 `0` 截断收尾（对称自博弈下重发期望严格为 0，避免下一副完全无关新牌的高倍波动污染上副牌的叫牌梯度），新牌局独立开启训练轨迹，同时仍保留场 ID 与重发序号以便审计；异构对手训练时可按配置切换 `match_return` 做消融对照。连续 64 次流局触发活性故障，暂停该批并保留牌谱；禁止把故障场删去或记作零分。确定性基准如触发该故障，报告该策略未完成比赛。重发种子由场种子与重发序号独立派生。
2. **抢地主。** 首叫者成为临时地主。依次询问其后尚未表态的座位 `NO_ROB/ROB`，此前 `NO_CALL` 的座位跳过；每次 `ROB` 转移临时地主并使倍率 ×2。只要发生过他人抢，首叫者最后可回抢一次，回抢也 ×2。无人抢则直接定首叫者。从未重复询问其他座位。例：A 叫、B 抢、C 抢、A 不抢 → C 为地主，叫抢倍率 4；A 回抢则 A 为地主，倍率 8。
3. **发底与加倍。** 定地主后向三方同时公开原始底牌点数，加入地主手牌；三席从同一份公开快照同时独立选 `NO_DOUBLE/DOUBLE`，全员提交后一次公布。选加倍令该席系数为 2，否则为 1。地主的系数作用于两条结算边，农民只影响自己的一条。三次提交次序不得进入策略观测，地主先出。
4. **出牌。** 点数 `3,4,5,6,7,8,9,T,J,Q,K,A,2,SJ,BJ` 升序；同点不分花色。领出必须出牌，跟牌可过，包括能压时。连续两过则清桌，最后非过者领出。任一席出空立即结算，最后一手所触发的倍率也计入。
5. **牌型。** 单、对、三、三带单、三带对；顺子至少 5 个点数、连对至少 3 对、连三至少 2 组三；连续主干限 3 至 A。飞机以长度 $k\ge2$ 的连三为主干，带 $k$ 张不同点数单牌或 $k$ 个不同点数对子。四带二单允许两单同点，四带两对要求不同点。附件不能取自主干点数；单翅可以用王，本房规允许大小王同为两张单附件。裸四同点为炸弹；两王单独出为火箭。四带二不触发炸弹倍率。普通跟牌须同型、同主干长度、主干最高点更大；炸弹压普通牌、同型比点，火箭压其余所有牌。所有歧义用显式 `(kind,main,run,counts)` 声明，比较桌上声明；只有完全相同的声明才去重。

### 1.2 个人收益与尺度

令 $r,b,j$ 为已抢次数、实际打出的裸炸数、火箭数。令 $s=1$ 当且仅当地主赢且两农民均未成功出过牌，或农民赢且地主恰好成功出过一手；过牌不计手数。$w=+1$ 表示地主胜，$w=-1$ 表示农民胜。$d_i\in\{1,2\}$ 为各座加倍系数。对地主 $L$ 与两个农民 $f,g$：

$$
M=2^{r+b+j+s},\qquad
G_L=wM d_L(d_f+d_g),\qquad G_f=-wM d_Ld_f,\qquad G_g=-wM d_Ld_g .
$$

三座收益之和逐局为零。例：两次抢、一个炸弹、一次反春天，地主与农民 $f$ 加倍，$g$ 不加倍，按 $(L,f,g)$ 结算 $(-96,+64,+32)$。环境全程 `int64`；终局前奖励 0，$\gamma=1$。训练按规则使用固定常数 $c_{\text{rule}}$ 将个人原分换算为训练单位：`dz_fixed_v1` 取 $c=2$，`classic_rob_v1` 取 $c=16$。禁止按角色、已发生倍率或单局最大分归一化，禁止给炸弹、叫地主或过牌额外奖励。评估与搜索始终用原始分。

### 1.3 集中训练、分散执行的整局 MC-PPO

一个局部策略共享历史与状态主干，有独立的出牌头和叫／抢／加倍头。每个决策以**当时行动的物理座位**为标签，从首叫追踪到终局；换地主、农民队友先出完、同一座跨重发都不改变标签。策略采样只见局部观测 $o_i$；完美信息 Critic 学习 $V(x_i)$，$x_i$ 是该座视角的当前全手牌状态。采用整局 Monte Carlo 优势（相当于完整同座轨迹上的 $\lambda=1$），无需跨座 TD 符号转换。各座做自己的策略改进，共享参数再累积梯度；将零和三席终分先相加会使策略信号消失。本方案借用 PerfectDou 的训练／执行信息分工，新增分布价值损失和同步代际协议。[PerfectDou](https://proceedings.neurips.cc/paper_files/paper/2022/hash/e26f31de8b13ec569bf507e6ae2cd952-Abstract.html) · [PPO](https://arxiv.org/abs/1707.06347) · [端到端叫牌参照 AlphaDou](https://arxiv.org/abs/2407.10279)

**分布价值头。** 采用原始分整数构造固定支持集，按整数升序编号。$r\le3,b\le13,j\le1,s\le1$，个人绝对系数属于 $\{1,2,3,4,6,8\}$；同时纳入 `0` 以原生表示流局截断轨迹的零回报。下列 **85** 个互异标签覆盖两套规则所有终局个人分及流局零值：

$$
\mathcal Z=\{0\}\ \cup\ \{\pm2^k:0\le k\le21\}\ \cup\ \{\pm3\cdot2^k:0\le k\le19\}.
$$

$\ell_z$ 为价值头 logits，$p_z(x)=\operatorname{softmax}_z(\ell_z-2\log\max(1,|z|))$，$V(x)=\sum_z p_z(x)z/c_{\text{rule}}$。固定的对称初始偏置抑制随机初始化对罕见高分的过度估值，且因 $b_{-z}=b_z$ 保持关于 0 严格对称；训练 CE 的目标仍是原始分落点（完局断言 $G_i\in\mathcal Z\setminus\{0\}$，流局截断行 $G_i=0$，越界即房规或代码不一致）。头部最后一层初始化为零，初始 $V=0$。完美信息分支接收 `stopgrad(h)`，价值梯度只更新 Critic。MC 减去只依赖行动前状态的基线，即使估值有偏也不会把真实终分改成另一种效用。

**训练公式与高倍重尾防护。** 每代固定行为模型 $\theta_0,\phi_0$。$D$ 收集使用本代策略的所有有效座位决策，$G_i$ 为该行座位终分（流局截断行按配置取 0）。仅在合法集合上归一化；全代行为温度为 1。定义原始优势及用于 Actor 更新的鲁棒缩放优势：

$$
A_t=\operatorname{sg}\!\left[G_i/c_{\text{rule}}-V_{\phi_0}(x_t)\right],\qquad
\tilde A_t=\operatorname{clip}\!\left(\frac{A_t}{\max(1.0,\ \sigma_A)},\ -a_{\max},\ +a_{\max}\right),
$$

其中 $\sigma_A$ 为跨代 EMA 追踪的优势均方根（初值 1.0，平滑系数 0.99），$a_{\max}$ 默认 `6.0`（可配置，`inf` 表示关闭截断用于消融）。该防护仅限制 Actor 在罕见连炸极端局（如单局 ±256 以上）中的单步梯度脉冲，避免少数离群局垄断更新或破坏 Adam 二阶矩；Critic 的 85 格交叉熵损失、搜索与所有评估指标仍严格使用未截尾的原始整数分，绝不改变对炸弹与加倍的真实价值估计。令

$$
u_t=\exp\{\log\pi_\theta(a_t|o_t)-\log\pi_{\theta_0}(a_t|o_t)\},
$$
$$
L_\pi=-\mathbb E_D\min\!\left(u_t \tilde A_t,\operatorname{clip}(u_t,0.85,1.15)\tilde A_t\right),\qquad
L_V=-\mathbb E_D\log p_{\phi,G_i}(x_t).
$$

设 $K_t$ 为合法动作数，$E_t= -\sum_{a}\pi_a\log\pi_a / \log(\max(2,K_t))$。令 $x^*_{rh}$ 为去掉第 5 节硬下界后未知牌的真值张数，$h$ 为两个他座或暗底；$\mathcal H$ 只含有剩余容量的容器。Belief logits 为 $\beta_{rh}$。令 $N=\sum_{r,h}x^*_{rh}$：

$$
L_B=\mathbb E_D\left[-\frac{\sum_{r,h\in\mathcal H}x^*_{rh}\log\operatorname{softmax}_{h\in\mathcal H}(\beta_{rh})}{\max(1,N)}\right],
\quad
L=L_\pi+0.5 L_V+0.10 L_B-\alpha_E\,\mathbb E_D E_t .
$$

$N=0$ 时该行 $L_B=0$，跳过 softmax。$\alpha_E$ 按规则可配置（两套规则默认 `0.01`，按熵衰减曲线微调）。`sg` 表示停止梯度。冻结对手行只用于恢复牌谱；所有损失均按 $D$ 的实际行数等权平均，强制唯一动作的策略梯度自然为零。AdamW，学习率 $2\times10^{-4}$，betas $(0.9,0.999)$，eps $10^{-8}$，仅矩阵权重衰减 $10^{-4}$。所有头共享一次全局梯度范数裁剪 1.0；记录裁剪前范数、触发率、$\tilde A_t$ 截断率、$\sigma_A$、各倍率桶的梯度占比与真实分贡献。分布 CE 把 Critic 的单样本 logit 梯度限制在常数量级，策略使用温和护尾优势及梯度裁剪。PPO 比率裁剪只限制代理目标；不对评估报表、Critic 分布真值或搜索收益做截尾。

**训练方差诊断。** 默认采用上述 MC-PPO，按阶段和倍率记录优势的方差、最大 1% 场对净分的贡献、裁剪触发率，以及相对固定对手的配对净分学习曲线。若连续三个等墙钟开发评测点的提升区间都包含零，且高倍样本主导更新，另开集中式动作价值 `Q(x,a)` 降方差实验。沿用冻结行为策略与信息边界，用合法动作上的策略期望构造 Expected SARSA 迹，以同一物理席的相邻决策为转移（中间他席按冻结策略行动），在该席终局时使用其收益。先在可穷举的小局面核对终局回报、跨座期望和策略梯度方向，再与 MC-PPO 比较同墙钟净分、优势方差及吞吐。该分支单独编号，初版训练与发布不依赖它。 [VRPO 的估计方法与斗地主实验](https://arxiv.org/abs/2605.19235)

## 2. 特征工程与 Tensor 规格

维度 $B$ 为状态行数，$A=\sum_i K_i$ 为该批候选总数。`large_v1` 默认采用本副完整历史前缀（$H$ 为本批有效前缀最大长度，至少为 1）；`conv16` 窗口模式固定取最近 $H=16$ 条公开事件。以观察者为 0、其下家为 1、上家为 2；所有字段在编码时一同旋转。$R=15$ 按第 1 节点序；点数向量元素为 0–4，两王各最多 1。零填充只代表无牌；“底牌未知”“桌面清空”另有显式状态。浮点模型输入默认 BF16，CPU 参考前向用 FP32；索引、掩码和原始存储见下表。

| 字段 | 传输／逻辑 shape 与 dtype | 展开及语义 |
|---|---|---|
| `cards` | `uint8[B,7,15]` | 依次为自己现手、座 0/1/2 各自累计已出、曾公开的原始底牌、桌上待压的主动作全部牌、未定位到自己现手或已出的全体牌。暗底和空桌平面为零。最后一面 = 初始牌组 − 自己现手 − 三席累计已出，含公开底牌中尚在他席的牌。逐元素 /4 |
| `public` | 原始 `uint8[B,109]`，展开 `BF16[B,109]` | 位段、one-hot、数值缩放见下表。缺失值严格使用规定的 NONE 或全零 |
| `hist_event, hist_mask` | `uint8[B,H,20]`，`bool[B,H]` | 每条为 19 字节动作记录及 1 字节相对座号，按时间顺序右填零。展开为 `BF16[B,H,57]`。当前决策只读已公开事件，保留实际过牌。封闭加倍全揭晓后按相对地主固定座序写入三条，重发重置。`gru*_full` 取本副完整前缀，`conv16*` 取最近 16 条 |
| `private` | `uint8[B,3,15]` → `BF16[B,45]` | 训练专用，顺序为相对座 1、2 的真现手及未揭晓的真底牌。亮底后第三行全零。逐元素 /4；训练真值与观测牌谱分通道 |
| `legal, offsets` | `uint8[A,19]`，`int32[B+1]` | 每行至少一个合法候选；`offsets[0]=0`，`offsets[-1]=A`。候选逐个展开 `BF16[A,54]`；可选 `owner:int64[A]` 由段长生成 |
| `pick, old_logp, old_v, target` | `int32[B]` 段内下标；两项 `float32[B]`；`int64[B]` 个人原分 | 监督目标类别由整数表查取，送入 CE 时用 `int64[B]`；`old_v` 已除以 $c_{\text{rule}}$。采样记录不把预测值放进观测 |
| `train_seat, version, episode_id` | `uint8[B], int64[B], int64[B]` | 回报归属、代际和配对追踪元数据，只供训练及审计。对手版本、牌堆种子、其他座策略选择均不入 Actor |

`public` 的列区间使用 Python 左闭右开记法；座 3 类字段取相对座 0/1/2，座 4 类字段最后一列为 NONE。 `uint8` 保存未缩放的计数，除以 20、13、12、4 或 3 均在展开成浮点时执行。

| 列 | 宽度 | 编码 |
|---|---:|---|
| `0:4, 4:7` | 4+3 | 阶段 CALL/ROB/DOUBLE/PLAY；本副首叫座，固定地主基准填零 |
| `7:11, 11:15, 15:19, 19:23` | 4×4 | 首叫成功者、临时地主、最终地主、桌面待压动作所有者；未定或无桌面用 NONE；临时地主只在 ROB 有值 |
| `23:26, 26:29, 29:32` | 3+3+3 | 各席现有张数 /20、已出非过手数 /20、桌上连续过数 one-hot 0/1/2；第二过立即清桌，下一可决策状态为 0 |
| `32:35, 35, 36, 37, 38` | 3+1+1+1+1 | 本轮后续仍有抢权的席位掩码（含有条件回抢的首叫者，仅 ROB 阶段置位）、累计已抢 /3、裸炸数 /13、火箭数 0/1、底牌是否公开 |
| `39:48` | 9 | 各席加倍状态 one-hot，每席 UNKNOWN/NO/YES；封闭提交阶段全部 UNKNOWN，固定地主模式全部 NO |
| `48:76` | 28 | 本副完整叫抢记录 4 槽 ×（相对座 3 + 动作 4，依次为 NO_CALL/CALL/NO_ROB/ROB，均 one-hot）。按时序右补零；进入 PLAY 后仍保留 |
| `76:107` | 31 | 当前待压牌型 one-hot 15、主干最高点 one-hot 15、连续主干长度 /12；空桌全零。配合 `cards[:,5]` 区分歧义声明 |
| `107:109` | 2 | 规则配置 one-hot，顺序与 1.1 表一致 |

**动作 ABI。** `ActionRec = counts[15], kind, main, run, n`，按此顺序 19 个 `uint8`。`kind=0..20` 依次为 PASS、单、对、三、三带单、三带对、顺、连对、连三、飞机单、飞机对、四带二单、四带二对、炸弹、火箭、NO_CALL、CALL、NO_ROB、ROB、NO_DOUBLE、DOUBLE。`main` 为主干最高点 0..14，无主干用 15；火箭约定用 BJ。`run` 只对连续牌填主干长度，其余填 0。`n=sum(counts)`。PASS 和所有非出牌阶段动作的 `counts,run,n` 为零。模型输入为 `counts/4 | onehot(kind,21) | onehot(main,16) | run/12 | n/20`，共 54 维。字节编码与 FP 展开禁止复用同一 schema 版本号来表达不同含义。

**生成与归一化。** 先枚举主干，再从余牌枚举合法附件，跟牌时按桌上声明提前剪枝；完整键 `(kind,main,run,counts)` 字典序排序去重。每行的分母覆盖本行全部候选；用 FP32 segment-max、segment-sum 得到 log-softmax，同段 multinomial。可用稠密实现对拍：`mask:bool[B,Kmax]`，padding logits 置 `-inf`，先检查每行至少一真；熵仅在真项求和。单行过长按块重算，合并最大值和指数和后再取概率，禁止各块独立 softmax 或静默截断。训练、BC、评估的动作索引都从同一编码器生成，自测候选顺序重排只导致 logits 同样重排。

**信息边界。** Actor 的数值输入为 `[B,214]`（105+109）、`[B,H,57]` 及 mask、候选；Critic 的可用原始静态维度为 `[B,259]`（214+45），共用公开历史，实际接口 `[B,D]+[B,45]`（`large_v1` 为 `D=512`，`small_v1` 为 `D=256`）。演员逻辑中 `PolicyView` 与训练标签分开构建；产品权重导出不含 Critic。固定公开轨迹、己手、公共底牌和合法集合，重分配未知牌：三阶段二元 logits、出牌 logits 和 belief logits 必须逐元素不变（同设备同精度）。加倍阶段再单测任一席的未公开选择不能改变另一席的输入及分布。

## 3. 神经网络架构

所有 Linear 和 Conv1d 含 bias；隐藏层激活 SiLU。每个状态只编码一次。无 dropout、BatchNorm 或跨样本归一化，便于小批推理、复现行为概率和缓存候选嵌入。

本架构采用**“大脑放大、手脚做轻”**的非对称设计原则：RTX 5080（64 MiB L2 缓存、~225 TFLOPS BF16）上，状态主干每步仅执行 $B$ 次，放宽至 512 维 + 完整历史几乎不增加推理壁钟时间，但能显著提升记牌、多角色分化、叫抢评估与拆牌直觉；而候选动作打分头需对全部 $A$ 个合法候选执行，因此继续保持轻量 64 维结构以保高吞吐。提供两档配置化规格：`large_v1` 为默认主模型，`small_v1` 作为快速连通验证、基线对照及可选的蒸馏快速 Rollout 备选。

### 3.1 默认主模型 `large_v1`（~3.01M 训练 / ~2.68M 部署）

| 模块 | 层结构与输出 | 可训练参数 |
|---|---|---:|
| 历史编码 `gru128_full`（默认） | 每事件 `Linear(57,128)` → SiLU，经一层 `GRU(128,128)` 处理本副完整前缀；拼最后有效隐状态与有效隐状态均值 → `[B,256]`，空历史全零（可选 `conv16_128` 消融：105,984 参数） | 106,496 |
| 共享状态主干 | 拼 `[214,256]` 得 470 维，`Linear(470,512)` → SiLU → 四个残差块。每块 `h + W2(SiLU(W1(LayerNorm(h))))`，两层均为 512→512，LayerNorm 有 affine；输出 `h[B,512]` | 2,346,496 |
| 轻量出牌基线 `dot64` | 查询 `q=Linear(512,64)(h)`；每个候选 `e=Linear(64,64)(SiLU(Linear(54,64)(a)))`。分数为 `dot(q[owner],e)/8`，输出 `[A_play]` | 40,512 |
| 余牌修正 `hand_after64`（默认） | 在 `dot64` 原分上增加 `Linear(64,1)(SiLU(Linear(143,64)([q,e,rem])))`。`rem` 为出完候选后各点数的己牌张数除以 4，形状 `[A_play,15]`。最后一层权重和偏置初始为零 | 增加 9,281 |
| 叫抢与加倍 | `Linear(512,128)` → SiLU → `Linear(128,6)` → `[B,3,2]`；按 CALL、ROB、DOUBLE 选择一对 logits，列顺序均为 NO、YES。按 `kind` 映射回同一 CSR 协议 | 66,438 |
| Belief | `Linear(512,192)` → SiLU → `Linear(192,45)`，reshape `[B,15,3]`；最后一维为相对座 1、2、未揭暗底 | 107,181 |
| 集中 Critic（训练专用） | `concat(detach(h),private_flat)` 得 `[B,557]` → `Linear(557,384)` → SiLU → `Linear(384,256)` → SiLU → `Linear(256,85)`。加固定对称偏置后输出 85 格分布和 `float32[B]` 期望 | 334,677 |

`large_v1`（`gru128_full + hand_after64`）完整训练参数 **3,011,081**（FP32 主权重 + 梯度 + Adam 两矩仅约 **45.95 MiB**），含 belief 的部署策略参数 **2,676,404**（BF16 权重仅 **5.10 MiB**，整网可常驻 RTX 5080 的 64 MiB L2 缓存）。去掉 `hand_after64` 的 `dot64` 对照为 **3,001,800 / 2,667,123**。

### 3.2 轻量基线与快跑备选 `small_v1`（~529k 训练 / ~455k 部署）

保留 v1.1 的紧凑拓扑作为 `arch_profile=small_v1`：历史 `conv16`（28,416 参数，或 `gru64_full` 28,672 参数）→ `[B,128]`；主干 `Linear(342,256)` + 2 个 256 维残差块（352,000）；`dot64`（24,128）+ `hand_after`（143→32→1，+4,641）；叫抢 `256→64→6`（16,838）；Belief `256→96→45`（29,037）；Critic `301→192→85`（74,389）。`conv16 + hand_after` 共 **529,449 / 455,060** 参数（`dot64` 为 **524,808 / 450,419**）。用于 D1 管线快速验证、与 `large_v1` 做 5080 实测吞吐对照，以及在搜索吞吐受限时作为蒸馏快跑模型（见第 5.3 节）。

### 3.3 增量历史、余牌语义与精度配置

两档模型共用完全一致的原始动作 ABI 与 `PolicyView` 接口。余牌由带符号整型的 `cards[owner,0,:] − legal_counts` 计算，逐元素断言非负再转浮点。PASS 保留全部己牌，叫／抢／加倍走二元头。只有独立于当前手牌的候选向量 `e` 可按动作与权重版本缓存。

**GRU 完整历史与在线缓存。** `gru128_full`（及 `gru64_full`）在线推理按观察席逐事件增量更新并缓存 `(hidden, hidden_sum, valid_len)`，座位标识始终相对该观察席；每新观察到一个公开事件仅执行一步 GRU 单元，避免重复扫历史。换模型或新副牌（含重发）时重建或清空缓存，搜索分支各自浅拷贝状态。训练按本副起点重放当前权重下的完整前缀，padding 不参与更新。单测必须严格对齐增量前向与完整重放，覆盖过牌、重发、加倍一次揭晓以及多桌交错。

**先做 5080 吞吐实测，再做结构消融。** D1–2 在真实 5080 闭环上直接对拍 `small_v1` 与 `large_v1` 的有效决策/s 和 3 秒搜索世界数；若 `large_v1` 吞吐达标则直接作为主线模型，并在同教师牌谱、发牌种子、训练墙钟下检验 `hand_after64` 相对 `dot64`、`gru128_full` 相对 `conv16_128` 的净分增益。回归样例 `33345678K` 中，`333K` 的余牌应编码为 `45678`，`3334` 的余牌应编码为 `5678K`。测试检查编码和初始两头分数一致性，实战出法由局面决定。实测后锁定 `arch_profile + head_id + history_id + encoder_hash`。

主精度 BF16 autocast；权重主副本、Adam 一阶与二阶矩、分段 softmax、重要性比、收益期望与损失累加均为 FP32。FP16 后备启用 GradScaler，先 unscale 再裁剪。先跑 eager 对照，再按几个固定状态批／候选桶启用 `torch.compile`；小批或超长例走 eager。启动自检实际执行采样、私有标签隔离、增量 GRU 对齐、一次前反向和 optimizer step。采用支持 Blackwell 的 Linux/WSL2 CUDA 构建（PyTorch 2.7+ / cu128），锁定通过自检的驱动、wheel 与扩展编译参数。[PyTorch Blackwell 支持说明](https://pytorch.org/blog/pytorch-2-7/)

## 4. 9950X3D + 5080 单机高吞吐训练框架

### 4.1 单进程 + C++ 线程池数据流

为大幅降低开发与排错成本并适配本机 32 GB 主存（WSL2 环境尤为敏感），放弃“12 Python 进程 + 手写跨进程无锁共享内存 slab 环”的重型 IPC 方案，改为**单 Python 进程 + C++17 原生线程池（释放 GIL）+ 双缓冲 pinned memory 零拷贝直写**。算法语义、确定性与数据隔离与原方案 100% 等价。

| 组件 | 启动配置 | 职责与背压 |
|---|---|---|
| C++ 原生环境线程池 (`EnvPool`) | 单进程内默认 **12 个 C++ 工作线程 × 32 个并行环境（384 并发）**；实测 8/12/14 线程 × 16/32/64 环境，`OMP_NUM_THREADS=1`，PyTorch CPU 线程设 1~2 | 在 `py::gil_scoped_release` 下全速执行发牌、合法动作枚举、step、特征编码与 CSR 打包，完全绕过 Python GIL 且零多进程内存副本。每个环境同时最多一个待响应快照；封闭加倍展开为三行 |
| GPU 推理与 Learner 主线程 | **唯一 CUDA 拥有者进程**，由主线程统一调度采样推理与 PPO 更新。采样期按策略版本／阶段聚合就绪状态，目标 **128** 状态、最大 **256** 或最老请求 **1 ms** 即发 | C++ 工作线程将 `Obs+CSR` 直接写入预分配的双缓冲 `pin_memory` PyTorch 张量，通过条件变量／原子就绪队列唤醒主线程；GPU 异步 H2D + `inference_mode` 前向，仅回传段内下标与 `logp` 给 C++ 推进下一步。同版本收齐整代完局后分批计算 `old_v`，再执行更新 |
| 9950X3D 拓扑绑核 | 预留约 4 个物理核供 GPU 调度、Learner 与 OS；先用物理核，测量后再试 SMT | 通过 `pthread_setaffinity_np` 按物理拓扑与共享 L3 分组绑核，优先将最吃缓存的 C++ 动作枚举／残局搜索线程绑在带 96 MiB 3D V-Cache 的 CCD0，记录跨 CCD 迁移与吞吐差异。每线程独占常用模板缓存 |
| 双缓冲 Pinned Staging | 两组可复用 `pin_memory` 主机缓冲区（容量按最大单批 256 状态与动态可扩容候选上限配置），配合 CUDA event 同步 | 写缓冲与 GPU 拷贝／前向流水重叠；只有对应 CUDA event 完成才将缓冲归还给 C++ 线程池。单行极端候选超限时按需扩容缓冲，绝不静默截断 |
| 进程内轨迹池 | 独立主机内存轨迹池起始 **65,536 行等价容量 / 256 MiB**，可配置；保存整场起始发牌、重发、动作记录、行为 `logp`、版本、座位和终分，用确定性重放重建真值与合法集 | 完成一场后原子提交；超长异常场溢写保序临时 mmap，读完释放，绝不删尾或截断为假终局。模仿学习数据与冻结快照存储与本代轨迹独立 |

优先在 **WSL2 Ubuntu**（Windows 侧 `.wslconfig` 建议分配 `memory=24GB` 及以上）或原生 Linux 运行首轮性能定标与 PerfectDou `.so` 对拍。单进程下无须导入多份 PyTorch 运行时，可比 12 进程方案节省约 8–12 GB 物理内存。性能瓶颈以每秒完成场数、有效决策数以及线程池等待 GPU 占比判断。若代尾等待超过采样墙钟的 10%，先增加预分派场数并由空闲环境动态领场，保留同一代所有场。[CPU 规格](https://www.amd.com/en/products/processors/desktops/ryzen/9000-series/amd-ryzen-9-9950x3d.html) · [GPU 规格](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5080/)

### 4.2 同步、批量与预算

- **一代一个行为版本。** 预分派一个固定大小的完整场集合，初值 384 场，以当地实测平均决策数调节**下一代**的场数，使每代约 8,192–16,384 个当前策略行。按完成场收齐全批；不得以“最快完成的前 N 场”取样。最后少数长局继续自由成批，无需等同一线程所有环境同时行动。CPU 可在采样时流水重放已完结轨迹。当前策略、对手控制的座位和 RNG 均逐场固定，流局沿用。
- **更新。** 全代固定 old_logp 与 old_v，随机打乱行，2 个 PPO epoch、逻辑 minibatch **512 状态**；换代时发布一次 Actor+belief 快照，约每 **32–64 个 optimizer step**。训练端卸旧代仅在该代所有轨迹进入本地数据集之后；权重发布和请求版本均有断言。超出版本的迟到响应按场重放恢复。监测非负估计 `mean(exp(logratio)-1-logratio)`，超过 0.02 时结束本代剩余 PPO 更新，记实际更新步数。每代只消费一次采样数据集，不设跨代 PPO replay。
- **微批。** 每个 GPU 微批上限 512 状态及 **32,768 个真实候选**，按状态边界拆；累加按实际决策行数加权，末批同理。超长单行采用流式 logsumexp，两遍计算，第二遍重算 logits 并按全段概率进行向量–雅可比积，同时包含熵项；用稠密 FP64 小例对拍策略与熵梯度。采样可用分块 Gumbel-max，old_logp 仍以完整分母重算。冻结对手也使用其真实策略，不将搜索或贪心行为误标为训练策略样本。
- **对手池。** Phase 1 起始全席当前策略。形成两个可用历史快照后，每场 70% 全席当前、20% 随机一席冻结、10% 随机两席冻结，座位在身份确定前抽取；冻结席等概率取最近 8 个历史锚点。每 50 代保存候选锚点，保留初始锚点和不同强度版本。对战日志分角色及队友版本。若分数上升只发生在固定搭档组合，优先增加交叉配对评估。
- **显存与主存。** `large_v1`（`gru128_full + hand_after64`）FP32 主权重、梯度与 Adam 两矩约 `3,011,081×16 B ≈ 45.95 MiB`，含 belief 的 BF16 推理快照仅约 **5.10 MiB**；`small_v1` 对应约 8.08 MiB / 0.87 MiB。单个 `32768×64` 的 BF16 候选中间张量是 4 MiB，`512×128×64` 完整历史张量约 8 MiB。实际峰值包含多个激活、索引、梯度、运行时、workspace 和分配器缓存。规划 eager 进程占用 **2–6 GiB**，编译／额外权重按 **4–10 GiB** 预留，单卡总预算上限 **13 GiB**。用 `max_memory_allocated/reserved` 与系统显存同时记录；超预算先缩候选微批和图缓存，保持完整动作集合与逻辑 batch。本机主存 32 GB（WSL2 分配 ≥24 GB）。记录进程 RSS、峰值提交、可用物理内存与换页，若发生持续换页且场/s 下降，先减单线程环境数与驻留缓存，再调线程数，保留完整轨迹。
- **吞吐标定。** 预热 5 分钟，候选配置各测 10 分钟、胜出配置持续测 30 分钟。分别量空环境、真实枚举、Actor-only、含两轮 PPO 的完整闭环。记录所有席决策/s、有效训练行/s、完整场/s、每场平均行数、候选数 p50/p95/max、CPU 阻塞、H2D、GPU kernel 活跃率和采样／更新墙钟占比。初始预算门槛为 **2,000 个有效训练决策/s（整周期墙钟）**；这是试产目标。按有效运行率 80%，7/14 天在该速度分别为 **9.68 亿 / 19.35 亿行**；公式 $N=q\times86400\times d\times u$。评估／停机算入 $u$，不得重复扣除已计入 $q$ 的更新时间。D1 用自己的实测值重算。短时 GPU 空闲先看队列：队列空且枚举耗时高，优化 C++ 枚举或增环境；队列长则增加推理批或控制候选微批。GPU 利用率只作辅证。

- **评测机时单列。** 在开发种子上分别实测纯策略、`fast2`、`standard3` 的完整桌数/小时，记录每桌搜索步数、完整世界数、并发度及回退率。完整叫抢每个种子六桌，某个对手所需小时为 `6 × 独立种子数 / 实测桌数每小时`。例如一万种子、每桌十次搜索且每次耗时一秒，单桌串行仅搜索就约 166.7 小时（6.94 天）。这是估算示例。按模式、对手和消融项分别预留机时。离线并桌需要复核搜索完成量和决策与单桌的一致性，正式成绩记录实际负载和时限。单桌时延另测。
- **可恢复性。** 每 30 分钟及跨阶段原子保存模型、优化器、FP16 scaler、各独立随机数生成器状态、训练代号、对手池、规则／编码哈希及已提交场 ID。崩溃时恢复到完整代边界；未提交代用相同种子和行为快照重跑，按场 ID 去重。每个工作线程有独立随机流；发牌、策略采样、机械并行调度、盲测种子分离。Colab L4/A100 只承接离线模仿预训练或冻结评估，主自博弈在本机运行。

## 5. 推理期增强（搜索与残局）

### 5.1 从边际分数构造合法联合手牌

根节点只接收 `PolicyView`、完整公开牌谱和本地随机源。其余两座容量来自公开剩余张数；叫抢阶段第三容器为 3 张暗底，亮底后其容量为零。令 $u_r$ 为 `cards[6,r]`。每个未知容器 $h$ 的硬下界 $l_{rh}$ 默认为 0；若地主是他座且底已揭，置 $l_{rL}=\max(0,\mathrm{bottom}_r-\mathrm{played}_{Lr})$。这只固定仍有公开证据的张数。令 $m_r=u_r-\sum_h l_{rh}$，$C_h=n_h-\sum_r l_{rh}$，追加分配 $x_{rh}\ge0$，各行和为 $m_r$，各列和为 $C_h$。按下式定义搜索提议分布：

$$
q(x|o)\ \propto\
\prod_r \frac{m_r!}{\prod_h x_{rh}!}
\exp\!\left(\sum_{r,h} x_{rh}\beta_{rh}/\tau_B\right).
$$

默认 $\tau_B=1$，离线以独立验证牌的条件负对数似然定标，再锁定。对点数从 3 到 BJ 做带容量的 log-space 后缀 DP：`F(r,C)=logsumexp_x(logw(r,x)+F(r+1,C-x))`，只枚举和为 $m_r$ 的非负三元组；终点仅余容量全零返回 0，其余为负无穷。至多记录两个容量，第三个由剩余牌总数推出。用同一 DP 逐点反采样，可复用已算的 $F$ 产生多个世界。返回两席现手与暗底 $x+l$。训练的张数交叉熵是边际代理损失；联合 NLL 可由 `logZ−logw(true)` 另行计算。报告对比 `β=0` 的合法均匀发牌先验、各点数 Brier／校准误差及下界／容量违反率（须为零）。校准比较针对“该容器至少有一张此点数”的二元事件，边际从联合分布采样或 DP 求得。对支撑内样本用等权估分。若模型产生非有限数，退到 `β=0` 的同约束采样；若连容量约束也无解，记录编码错误并使用根策略。

### 5.2 统一根动作、按阶段限时

| 局面 | 候选与预算 | 模拟与计分 |
|---|---|---|
| 叫、抢、加倍 | 一次策略前向 | 各阶段在合法二元分支取最大。三个加倍调用收到相同公开时点；农民互不可见手牌 |
| 普通出牌 | `fast2` 起始宽度 6，`standard3` 起始宽度 12。每批 8 个共同世界，初始上限分别为 32、64，实际以截止时间和完整批为准 | 先固定根动作，再由 **C++ 批量并行 Rollout 引擎**同步推进 `宽度 × 批世界数` 条轨迹（每步打包为单个大 Batch 送 5080 推理，杜绝 Python 逐局串行循环），按各模拟座位实际可见的信息走到终局。每组世界、策略搭配和随机流对所有候选配对复用，记录根席原始净分。按第 5.3 节规则改招 |
| 残局精确求解（默认三家**总余 ≤14 张**，或任一席 ≤4 张且总余 ≤18 张；阈值可配置，开发集消融 10/14/16/18） | 首选全部根合法动作；8 个世界起，逐批增加。分配数少时枚举全部并按 $q$ 归一化加权 | 对每个确定世界从每个根动作走到终局，C++ Alpha-Beta（优先绑在 9950X3D 的 CCD0 3D V-Cache 核执行）计算地主原始个人分：地主节点 max，任一农民节点 min；终局换回根席个人分再对相同世界取期望。若加倍不等，农民净分与地主分仍为固定负比例，因此出牌期两农民的极值方向一致 |

置换表键含三手计数、当前座、地主、桌面完整声明与领出者、连续过数、已抢／已炸／火箭数、各席加倍及春天相关非过手数；缓存条目标明 EXACT/LOWER/UPPER 与适用深度，禁止把截断结果当精确值。即将出空、根策略高分、可直接压住的牌优先排序。全知 Minimax 的“精确”只对**单个已确定的发牌世界**成立；它允许后续决策按真实世界区分，可能高估隐信息实战收益。根动作必须先统一再跨世界比较，不能对各世界最佳动作投票。用只见各自手牌的 rollout 作配对消融，若完美信息后续的偏差使实战退步，发行配置改用胜出的局面范围。小残局枚举模式须完成所有具有正权重的世界才能称为全枚举；预计会超时则一开始即采用按后验采样的完整批，不按枚举顺序挑先算完的世界。[确定化与策略融合问题](https://eprints.whiterose.ac.uk/id/eprint/75048/)

### 5.3 候选召回、配对改招与单桌截止

**根候选。** 从完整合法集中先收入纯策略首选、所有本手可出空的合法声明、合法 PASS 和最高先验的合法裸炸／火箭，再按策略排序补足宽度，按完整动作键去重。若必收项超出宽度，扩容至必收项数。候选数小于宽度时全取。可出空的牌进入收益比较，保留以更高倍率结束本局的机会。训练 softmax 仍覆盖所有合法动作。

**搜索是否改招。** 设纯策略首选为 $a_0$。对同一批独立抽取的世界及续弈随机流，记 $d_w(a)=G_w(a)-G_w(a_0)$，单位为根席原始分。每个完整批后计算 $J(a)=\bar d(a)-\kappa\,s_d(a)/\sqrt n$，其中 $s_d$ 是配对差的样本标准差，$J(a_0)=0$。从正值候选取最高者，平分按根先验及动作键裁决。无正值、无完整批或数值异常时用 $a_0$。$\kappa$ 在开发集从 0、0.5、1 中选定后冻结，首次标定用 0。该项只用于排序，搜索增益的统计检验使用独立整局盲测。小残局完整枚举按真实提议权重求期望，直接比较加权净分。采样残局沿用配对差规则。

**谁来模拟后续出牌。** 默认由冻结主策略（`large_v1`，温度 1）同时承担根节点先验／算牌与批量续弈模拟；若 5080 实测搜索吞吐受限，允许采用**非对称大小模型协同**——根部与 Belief 固定使用 `large_v1`，`continuation` 挂接由主模型策略蒸馏得到的轻量 `small_v1` 快跑模型，以换取更多共同世界批数。另试按对局抽取的历史快照或异风格策略组合。根席后续也测试按部署时的纯策略首选行动，每个被模拟的座位只接收自己的 `PolicyView`。整批候选共用同一世界下三席策略的分配及按座位、决策序号派生的随机流。只用开发对局选择混合权重。正式报告区分地主、双农、单农配固定陌生搭档三种表现，记录搭档策略及分配方式。

**开发集诊断。** 按高分支领出、对手报单、农民给同伴让出牌权和能一手出空等条件分层抽样。用全部合法动作或一组明确公布的更宽候选，以及独立的更多共同世界，生成离线参考动作。另抽新世界复核排名，公布参考候选覆盖、复核一致率与平局处理。统计纯策略前 4／6／12 命中率、补入必收项后的命中率、实际搜索改招率。独立续弈样本复核改招后的配对原分差，整局同牌换方检验最终收益。公开这两种漏错的数量与占比：参考好招未入围、已入围但搜索改成较差动作。参考动作只是高预算估计。

| 单桌配置 | 软预算 | 停发新批 | 停止等待 | 从收到请求至返回合法动作 |
|---|---:|---:|---:|---:|
| `fast2` 快速档 | 1.00 s | 1.70 s | 1.85 s | 2.00 s |
| `standard3` 默认档 | 2.00 s | 2.65 s | 2.85 s | 3.00 s |

到软预算时，若已取得完整批且本批与上批的首选一致，则允许提前返回。其余情况在尚有时间时追加整批。简单局面可提早返回，唯一合法动作立即返回。收到请求时独立 CPU 看门进程即持有环境验证过的合法备选，根策略就绪后更新可返回动作。搜索每 128 个节点及每个微批检查单调时钟，只合并所有候选都完成的批次。超时顺序为最近完整批选出的动作、纯策略首选、环境备选。全枚举中途超时视为未完成枚举，使用已就绪的纯策略首选或环境备选。迟到应答按请求 ID 弃置。分开统计纯策略回退、环境回退、完整批数和弃批率。

## 6. 代码目录结构与核心接口定义

```text
ddz/
  pyproject.toml
  configs/{dz_fixed_v1,classic_rob_v1,local_5080,arch_small_v1,arch_large_v1,fast2,standard3}.yaml
  cpp/{cards,moves,auction,score,table,env_pool,batched_rollout,belief_dp,alphabeta,bindings}.cc
  ddz/
    env/{types,rules,env,replay}.py
    obs/{schema,encoder,csr}.py
    nn/{model,policy,history,critic,belief,export}.py
    train/{collector,learner,league,checkpoint,bc}.py
    search/{sampler,candidates,rollout,endgame,deadline}.py
    eval/{adapter_douzero,adapter_perfectdou,arena,paired_stats,search_audit,llm_protocol}.py
    cli/{train,benchmark,evaluate,serve}.py
  tests/{test_rules,test_privacy,test_csr,test_returns,test_search,test_arena}.py
  tests/{test_hand_after,test_history_replay,test_deadline}.py
```

以下为 Python 类型契约；`Tensor` 指 `torch.Tensor`。`Action` 是 `ActionRec` 的不可变值类型，外部用户选候选 ID；审计日志同时记动作值。`FullState` 只存在于受控环境／训练器。`PolicyView` 只含原始己手、公开状态与公开行动历史；不提供 seed、真手牌对象引用或环境指针。`PolicyOnly` 的导出签名只接受 `ActorBatch,CSR`。

```python
Seat = int  # absolute 0..2
PolicyID = str

@dataclass(frozen=True)
class CSR:
    rec: Tensor       # uint8 [A,19]
    offsets: Tensor   # int32 [B+1]

@dataclass(frozen=True)
class ActorBatch:
    cards: Tensor     # uint8 [B,7,15]
    public: Tensor    # uint8 [B,109]
    hist: Tensor      # uint8 [B,H,20], H=16 or padded full deal prefix
    mask: Tensor      # bool [B,H]

@dataclass(frozen=True)
class StepResult:
    done: bool
    reward: Tensor    # int64 [3], absolute seat order; zero on intermediate steps
    redealt: bool     # true when the third NO_CALL starts a new deal

class Env:
    def reset(self, seed: int, rule_id: str,
              deal: Deal | None = None) -> tuple[Seat, ...]: ...
    def pending(self) -> tuple[Seat, ...]: ...  # 3 for DOUBLE, 1 otherwise, 0 after done
    def observe(self, seat: Seat) -> PolicyView: ...
    def legal(self, seat: Seat) -> tuple[Action, ...]: ...
    def step(self, choices: Mapping[Seat, Action]) -> StepResult: ...
    def training_state(self, seat: Seat) -> PrivateLabel: ...  # restricted to trainer

class Encoder:
    def actor(self, views: Sequence[PolicyView]) -> ActorBatch: ...
    def critic(self, labels: Sequence[PrivateLabel]) -> Tensor: ...  # uint8 [B,3,15]
    def actions(self, rows: Sequence[Sequence[Action]]) -> CSR: ...
    def belief_targets(self, obs: ActorBatch, private: Tensor) -> Tensor: ...
    # returns uint8 [B,15,3] of counts after hard lower bounds

class Model(torch.nn.Module):
    def encode(self, obs: ActorBatch) -> Tensor: ...                # [B,D], D=512(large_v1) or 256(small_v1)
    def logits(self, h: Tensor, obs: ActorBatch, legal: CSR) -> Tensor: ...  # fp32 [A]
    def bid(self, h: Tensor) -> Tensor: ...                         # [B,3,2]
    def belief(self, h: Tensor) -> Tensor: ...                      # [B,15,3]
    def value(self, h: Tensor, private: Tensor) -> tuple[Tensor, Tensor]: ...
    # log-probabilities [B,85] and scaled expectation [B], both fp32
    def export_policy(self) -> PolicyOnly: ...

class EnvPool:
    def __init__(self, num_threads: int, envs_per_thread: int,
                 pin_ccd0: bool = True): ...
    def reset_generation(self, plan: Sequence[EpisodeSpec], version: int) -> None: ...
    def poll_batch(self, max_states: int, timeout_us: int) -> ReadyBatch | None: ...
    def commit_picks(self, batch_id: int, local_picks: Tensor,
                     logp: Tensor) -> None: ...
    def drain_episodes(self) -> list[EpisodeLog]: ...

class Collector:
    def __init__(self, pool: EnvPool, device: torch.device): ...
    def collect(self, plan: Sequence[EpisodeSpec],
                policies: Mapping[PolicyID, PolicyOnly],
                version: int) -> list[EpisodeLog]: ...
    # runs C++ EnvPool threads (GIL released) overlapped with single-process GPU forward

class Learner:
    def build_batch(self, episodes: Sequence[EpisodeLog],
                    behavior: FrozenModel) -> TrainBatch: ...
    def update(self, batch: TrainBatch, version: int) -> TrainStats: ...
    def publish(self, new_version: int) -> FrozenModel: ...

class SearchPolicy:
    def __init__(self, policy: PolicyOnly, profile: SearchProfile,
                 continuation: PolicyPool) -> None: ...
    def act(self, view: PolicyView, legal: Sequence[Action],
            fallback: Action, deadline_ns: int, rng: RNG) -> Action: ...

class Evaluator:
    def fixed_roles(self, a: PolicyID, b: PolicyID,
                    boards: Sequence[Deal]) -> PairedReport: ...
    def full_match(self, a: PolicyID, b: PolicyID,
                   seeds: Sequence[int], rule_id: str) -> PairedReport: ...
    def search_audit(self, policy: PolicyID, cases: Sequence[PolicyView],
                     profile: SearchProfile) -> SearchAudit: ...
    def latency(self, policy: PolicyID, cases: Sequence[PolicyView],
                profile: SearchProfile) -> LatencyReport: ...
```

`step` 先原子验证键集等于 `pending()` 且选择全部合法，再更新状态；输入错误抛异常，状态与随机流保持原样。`TrainBatch` 包含第 2 节各字段、行为版本、`episode/seat` 行、`is_current:bool[B]` 和动作集摘要。重放遇到非法动作、候选摘要／段内索引不一致、全拒断链或键错配，整代停止更新并输出最小复现牌谱。`SearchProfile` 固化时限、根宽、批大小、世界数上限、改招系数、残局阈值及续弈策略池哈希。`PolicyID` 解析为不可变模型与推理配置的联合哈希。以下是独立命令示例，正式牌库仅在候选及对手清单冻结后启用。

```bash
python -m ddz.cli.benchmark --config configs/local_5080.yaml --arch small_v1 --minutes 15
python -m ddz.cli.benchmark --config configs/local_5080.yaml --arch large_v1 --minutes 30
python -m ddz.cli.benchmark --config configs/local_5080.yaml --suite arena-throughput --arch large_v1 --search-profile standard3 --minutes 30
python -m ddz.cli.train --config configs/local_5080.yaml --rule dz_fixed_v1 --arch small_v1 --play-head hand_after --history conv16
python -m ddz.cli.train --config configs/local_5080.yaml --rule dz_fixed_v1 --arch large_v1 --play-head hand_after64 --history gru128_full
python -m ddz.cli.train --config configs/local_5080.yaml --rule classic_rob_v1 --arch large_v1 --init runs/mvp/champion.pt
python -m ddz.cli.evaluate --rule dz_fixed_v1 --suite fixed-holdout --a candidate --b douzero_adp --search-profile none
python -m ddz.cli.evaluate --rule dz_fixed_v1 --suite fixed-holdout --a candidate --b perfectdou --search-profile none
python -m ddz.cli.evaluate --rule classic_rob_v1 --suite search-dev --a candidate --search-profile standard3 --endgame-cards 14
python -m ddz.cli.evaluate --rule classic_rob_v1 --suite full-holdout --a candidate_search --b candidate_plain --profile-a standard3 --profile-b none
python -m ddz.cli.evaluate --rule classic_rob_v1 --suite latency --a candidate --search-profile standard3
```

## 7. 分阶段落地路线（MVP → 进阶）

| 阶段与墙钟预算 | 实施 | 工程验收 |
|---|---|---|
| **阶段 1 · D1–2，正确性与定标** | 以固定地主官方环境为 oracle，接入并冻结 DouZero-ADP、WP 及 PerfectDou 评估适配器。开始第 1.1 节目标房规核验。将核心规则、枚举与多线程 `EnvPool` 实现于 C++17 | 用独立 10 万个随机决策逐步核对合法集、三座原分、炸弹和可见信息。用已知牌局核对各适配器的地主上下家、动作映射和可见字段。在 WSL2/Linux 下实测半小时闭环吞吐，同机对拍 `small_v1` 与 `large_v1` 的决策/s 及 3 秒模拟世界数 |
| **阶段 1 · D2–5，纯策略出牌** | 固定地主。用同一批 100–300 万个 DouZero-ADP 教师状态做至多两轮行为克隆，再切换 MC-PPO。先快速跑通管线验证，再以 `large_v1`（`gru128_full + hand_after64`）为主线长训并与 `dot64`/`small_v1` 做同墙钟对照。教师不可用时单列从零训练结果 | 开发集锁定策略，分别报告 BC-only、BC+RL、地主和两农。第一项盲测门槛为无搜索对 DouZero-ADP 的配对净分 95% CI 下界 >0。公布对 DouZero-WP、PerfectDou 的独立结果 |
| **阶段 2 · D5–10，叫抢全局** | 迁入已冻结的叫抢 `rule_id`。新阶段头零尾层初始化，前 10 代冻结出牌头与共享主干，随后联合训练；启用流局零回报截断与高倍优势护尾。目标房间尚待核验时可用 `classic_rob_v1` 开发，结果标注研究房规 | 穷举叫抢 FSM 分支，核对封闭提交、最后一手炸弹和春天等结算，10 万次随机终局逐座核分。报告全局净分、各身份、倍率尾部、优势截断率与重发率，完成叫抢器与出牌器的交叉替换 |
| **阶段 2 · D10–14，搜索与冻结** | 先校准 belief，再在同一冻结权重比较纯策略、均匀分牌、学习分牌、加 C++ 批量 Rollout 与残局求解（消融残局阈值 10/14/16/18）。测试同模型与非对称快跑模型（`large_v1 + small_v1`）两种续弈配置及两档时限。开发集锁定候选宽度、改招系数和预算 | 输出漏招与误改统计、单桌时延和桌数/小时。正式机时按第 4.2 节单列，交付已通过验收的配置。正式强基线、人类盲测及未完成的消融分别标记进度 |

**评估协议与门槛。**

1. **盲测隔离。** 训练、超参／选模开发、最终盲测用三套互斥 seed 空间。独立评估者生成并保管最终牌库，先发布种子集哈希，收权重哈希后才开放评测。禁止在最终集反复淘汰候选；新一轮正式声明换新盲集。指定官方提交、权重哈希、环境、规则和机器配置。固定地主基准使用官方三文件（`landlord,landlord_up,landlord_down`），按出牌方向核对上下家和底牌。适配器封装官方单席输入变换，限制策略只能读该席可见字段。[DouZero 官方基准与权重说明](https://github.com/kwai/DouZero) · [DouZero 原论文与训练配置](https://proceedings.mlr.press/v139/zha21a.html)
2. **固定地主主指标。** 每个独立底牌组 $d$ 含初始三手、底牌和地主位置，分别跑 A 地主对 B 双农、B 地主对 A 双农。$L_d(X;Y,Y)$ 为前者记法下地主个人原分，定义 $D_d=[L_d(A;B,B)-L_d(B;A,A)]/2$；两桌的 A 阵营净分平均，越大越好。再跑全 B 对照，用 $L_d(A;B,B)-L_d(B;B,B)$ 与 $[L_d(B;B,B)-L_d(B;A,A)]/2$ 区分地主提升和每农提升。公布地主／双农胜率、上下家单席替换结果，防止只学会同版本农民配合。A 与 B 同强的零差参考用相同发牌双跑核验。

   固定地主正式对手含 DouZero-ADP、DouZero-WP 及公开权重 PerfectDou。三者使用同一官方规则和同一候选版本，记录各自权重、特征工程组件及适配器哈希。PerfectDou 官方发布了评估代码、预训练模型与以 `.so` 提供的特征组件，首选在兼容 Linux 环境运行。每个适配器先在固定牌例上与官方原生前向对拍。若组件暂不可运行，列为未评并注明原因，继续已可执行的基线，结论仅覆盖通过盲测的对手。 [PerfectDou 官方实现与发布范围](https://github.com/Netease-Games-AI-Lab-Guangzhou/PerfectDou)
3. **完整叫抢主指标。** 每个场种子包含初次发牌、首叫与后续重发随机流；任何分支重发使用同一索引的预定牌，不强制完成局最终地主相同。将焦点席 $j=0,1,2$ 各轮一次；第一桌焦点 A、其余 B；第二桌焦点 B、其余 A，均独立叫抢。以 $S_{dj}^{(1)},S_{dj}^{(2)}$ 表示两桌**焦点物理座位**终分，$D_d=\sum_j(S_{dj}^{(1)}-S_{dj}^{(2)})/6$。整场净分是主项；另报每次原始发牌净分（将所有重发计入分母）、弃叫率、地主获得率、各身份条件收益和各倍数桶贡献。条件收益作诊断，身份选择由策略决定。用相同搭档的单席替换补测陌生搭档表现。
4. **拆分叫牌贡献。** 纯出牌基线在完整规则下命名为“DouZero-ADP + 固定叫抢加倍器”。可复现默认器：令 $H=n_2+2n_{\rm SJ}+3n_{\rm BJ}+2n_{\rm quads}$，用当前自己的手牌，四张同点的点数每个算一个 quad。叫、抢、加倍阈值分别为 $H\ge4,6,7$。完整房规的候选与官方不同时，直接用原模型输入特征为本房规每个合法牌多重集打分，歧义声明同分取排序在前者。分别做固定相同叫抢器仅换出牌、固定相同出牌仅换叫抢、全链路自由对战。在完整规则下至少比较冻结冠军和 DouZero-ADP 配上述阶段器。若能为第二套强出牌权重提供经过对拍的同房规适配器，也与其共享同一阶段器，具名报告。AlphaDou 原生使用 1–3 分叫分制，作为研究参考或单独的跨规则适配实验，记录翻译表。 [AlphaDou 叫分规则](https://arxiv.org/html/2407.10279v1)
5. **统计与延时。** 每个预注册的主基准至少 10,000 个独立牌组／场种子；对 $D_d$ 按整个种子簇配对 bootstrap 10,000 次，使用 2.5%–97.5% 分位区间，绝不拆六桌或逐手抽样。以原分不截尾均值为主，另列尾部最大绝对值、最高 1% 贡献与按种子分半的敏感性。先用独立 pilot 估计 $\sigma_D$，目标差 $\delta$ 的 80% 功效样本数约为 $(2.80\sigma_D/\delta)^2$，重尾时再以 pilot 整簇仿真校核，正式测试前锁定样本量与主对手。发布“搜索增益”要求同规则搜索对纯策略的完整赛净分 CI 下界 >0。超过某个基线的声明绑定该规则、角色协议、搜索预算及对手哈希。对多个基线作同时优胜声明时预注册对手集合，使用 Holm 校正相应单侧检验。

   对每个发布档分别测至少 10,000 个预热后单桌请求，覆盖高分支领出、仅能过牌、总余 12／14／16 张，以及 GPU 超时回退。报告 p50、p95、p99、最大值、合法响应率、两类回退率与完整世界数。`fast2` 目标为 p95 ≤1.5 s、p99 ≤1.9 s、全体压测请求 ≤2.0 s。`standard3` 目标为 p95 ≤2.5 s、p99 ≤2.9 s、全体压测请求 ≤3.0 s。两档均要求样本内合法响应率 100%。列出空闲及规定负载下的结果，另记冷启动耗时。批量竞技场给出并发度、完整桌数/小时和样本总数。
6. **顶尖业余／职业棋力。** 分开招募有可核验赛事名次的顶尖业余组和职业组，记录赛事、年份、人数及规则熟悉程度。使用完整房规、冻结搜索预算、等同公开信息、同方禁止场外交流。预注册“AI 单席 vs 人类两席”及对称换方的复制牌比赛；不同桌的人类不重复见同一副牌，以相同种子跨独立桌镜像，平衡首叫、座位、队友和先后场次。按上项焦点物理席原分计算组内优势，并列单席 AI 配人类队友的结果。按牌组和选手／固定搭档双重聚类估计区间，按 pilot 功效确定比赛量及人数；数个高手反复打牌不能外推整个职业群体。分别声明哪一组通过，若要同时对两组声明，用 Holm 校正两项显著性检验并报告校正后的下界。只有相应组校正后净分下界 >0 才发布“超越该受测组”。未组织人类实测时发布“人类棋力待验证”；1–2 周是单机训练窗口，人类评测另行排期。
7. **用于评估大模型。** 冻结 `rule_id + encoder_hash + policy_hash + search_budget + arena_version` 作为裁判版本。给模型同一份己手、完整公开历史和带稳定 ID 的完整合法清单；只接收一个 ID。记录模型版本、解码温度、提示、首答准确率与耗时。固定一次合法格式重试；仍非法／超时则按事先公布的合法备选执行，单列干预率，同时给出无干预局统计。对照策略用相同牌库、匹配席位、相同对手与时限协议，报告配对净分、区间与各座成绩。裁判保密种子、隐藏手牌及 Critic 输出均不得进入模型上下文。

### 7.1 实验记录与版本选择

| 要回答的问题 | 固定条件与比较项 | 留存的结果 |
|---|---|---|
| 放大主干、余牌、长历史各贡献多少？ | 同教师集与评测牌、同训练墙钟，依次对比 `small_v1`/`large_v1`、`dot64`/`hand_after64`、`conv16`/`gru128_full`。使用配对发牌种子，并记录各自训练步数 | 分角色净分及区间、候选召回、有效行/s、内存峰值 |
| 三秒花在哪里有收益？ | 同权重、同规则，纯策略对快速档和默认档，消融残局阈值（10/14/16/18）及同模型/非对称快跑续弈。在最终牌库仅检验预注册的版本 | 整局配对净分、漏招率、改招后净分差、每步耗时、回退及完整世界数 |
| 棋力能否迁移到不同搭档？ | 双农同模型、单农配陌生冻结模型、人机混合分别评价。固定地主及完整叫抢分表 | 上／下家、单席替换、对手与搭档版本，盲测种子簇数 |

复现实验至少记录 `rule_id`、规则证据状态、`arch_profile`、`head_id`、`history_id`、策略和对手哈希、搜索配置哈希、牌库哈希、环境版本及机器负载。阶段预算不足时优先完成固定地主纯策略里程碑和默认叫抢模式的可重放闭环。棋力、吞吐或时延尚未实测的字段统一填写“待测”。
