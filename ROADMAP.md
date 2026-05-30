# 从零复刻 GTO 求解：学习路线图

> 目标：理解并亲手实现"训练出 GTO 策略"的主流技术。这是一个**学习 / 研究**项目，
> 全程在玩具博弈（Kuhn / Leduc）和标准 benchmark 上做——这也正是学术界教这块的方式。
> 真正的壁垒不在"知不知道算法"（全部公开），而在抽象设计、调参和工程。

---

## 0. 先厘清三个被混用的概念

| 说法 | 实际是什么 |
|---|---|
| "GTO" | 一个**解概念**：按纳什均衡来打。不是软件，无所谓开闭源。 |
| 算法（CFR / MCCFR / Deep CFR / ReBeL） | **全部公开**，论文齐全，DeepMind OpenSpiel 有开源实现。 |
| 训练好的成品（如 Pluribus 的 blueprint） | 这个**没公开**（防滥用）。原理公开 ≠ 成品公开。 |

**两个最关键的底层区分，贯穿整条路线：**

1. **均衡 vs 最优响应**
   - RL（Q-learning / policy gradient）→ 收敛到对当前对手的 **best response**（会剥削，但可能被反剥削）。
   - CFR → 收敛到 **Nash 均衡** = 不可被剥削 = GTO。朴素自我对弈 RL 在博弈里可能循环、不收敛到均衡，这正是扑克 AI 用 CFR 的根本原因。

2. **不完美信息不可做子博弈分解**
   - 完美信息（棋）：局面价值只取决于局面本身，可孤立评估。
   - 不完美信息（扑克）：某节点价值取决于双方"带着什么 range 走到这里"，而 range 又是整棵树策略的函数。→ 不能单独"解河牌"。这是实时求解的根本难点，也是 safe subgame solving / 深度受限搜索要解决的问题。

---

## 1. 评估指标：你怎么知道自己"解对了"？

求解器的目标不是"赢"，而是**降低可被剥削度（exploitability）**。

- **Exploitability**：对手用 best response 来打你的策略，每手能多赚多少（单位 mbb/手 或 % 底池）。
  完美均衡 = 0。这是检验任何实现是否正确的唯一硬指标。
- 在两人零和里，best response 可精确计算 → exploitability 可精确算。**先把 best-response 计算器写出来**，否则你无从判断收敛。
- 收敛速度：vanilla CFR 的 exploitability 大约 O(1/√T) 下降；CFR+ / Linear CFR / DCFR 显著更快。

---

## 2. 技术阶梯（每一级都是在上一级骨架上"换掉一个零件"）

### 阶梯 0 ── vanilla CFR + 表格表示 ✅ 已给你 `kuhn_cfr.py`
- 核心三件套：information set、counterfactual regret、regret matching。
- 收敛到纳什的是**平均策略**（strategy_sum），不是最后一轮的策略——最常见的实现 bug 就在这。
- **动手**：跑通 Kuhn（已验证博弈价值 = −1/18）。

### 阶梯 1 ── CFR+ / Linear CFR / Discounted CFR（同样表格，换更新规则）
- **CFR+**：遗憾值在累加后做 `max(·, 0)`（regret matching+），且对迭代做线性加权。收敛快一个数量级，工程上几乎总是用它而非 vanilla。
- **DCFR（Discounted CFR, Brown & Sandholm 2019）**：对正/负遗憾和策略和分别用不同的折扣权重，目前小博弈最快的表格方法之一。
- **动手**：在 Kuhn 上把 vanilla 换成 CFR+，画 exploitability vs 迭代曲线，直观看到加速。

### 阶梯 2 ── 上更大的博弈：Leduc Hold'em
- Leduc：6 张牌、两轮下注、有公共牌——比 Kuhn 大得多，但仍可表格穷举，是验证实现正确性的标准 benchmark。
- **动手**：把博弈逻辑抽象成一个通用接口（`legal_actions / next_state / is_terminal / returns / information_state`），让你的 CFR 与具体博弈解耦。OpenSpiel 的 game 接口可作参照。

### 阶梯 3 ── MCCFR（蒙特卡洛采样，应对树爆炸）
- 不再每轮遍历整棵树，而是**采样**（外部采样 outcome/external sampling 最常用）。
- 这是 Libratus / Pluribus 计算 blueprint 用的方法——树太大无法全遍历时的标准做法。
- **动手**：在 Leduc 上实现 external-sampling MCCFR，对比它与 full-traversal CFR 的收敛曲线（采样有方差但单次迭代便宜得多）。

### 阶梯 4 ── 抽象（Abstraction）：把无限注德州压成可解的规模
- **动作抽象**：把"任意下注尺度"离散成有限几个（如 33% / 75% / 150% 底池 / all-in）。
- **牌面抽象**：把策略上相近的手牌/牌面聚成桶（bucketing）。
- 这是从"玩具博弈"迈向"真实扑克"的关键一步，也是工程含量最高、最影响最终强度的一步。
- **动手**：先做简单的动作抽象，观察"抽象粒度 ↔ 解的质量 ↔ 求解时间"的权衡。

### 阶梯 5 ── 函数逼近：Deep CFR（神经网络登场）
- **Deep CFR（Brown et al. 2019）**：用神经网络逼近遗憾值，免去显式存储每个信息集的表 → 能泛化到没见过的状态，规模可上一个台阶。
- 相关：**NFSP（Heinrich & Silver 2016）** 缝合 RL（DQN 求 best response）+ 监督学习（拟合平均策略）。
- 这里"CFR vs RL"的边界开始模糊：机器学习的机器（NN、采样、回放）套在 CFR 的目标函数上。
- **动手**：在 Leduc 上复刻 Deep CFR，和表格 CFR 的 exploitability 对比。**与你做的扩散模型 / 迭代求解有强可类比性**——都是"用神经网络逼近一个迭代过程里的目标量"。

### 阶梯 6 ── 实时搜索：blueprint + depth-limited subgame solving
- 离线算粗粒度 blueprint，实战时只对**实际到达**的局面做更细的实时求解。
- 关键技巧：**depth-limited search + 多个"延续策略"**——搜到有限深度后，叶节点假设各方按若干预算策略之一继续，从而绕开"不能孤立解子博弈"的难题。
- Pluribus 实战只跑在 2 颗 CPU、<128GB 内存、无 GPU；blueprint 训练 8 天 / 64 核 / 约 $144。硬件门槛极低，难在算法设计。
- **动手**：在 Leduc 上实现 safe subgame solving，验证它在实战节点上降低 exploitability。

### 阶梯 7 ── 统一框架：ReBeL → Student of Games
- **ReBeL（Brown et al. 2020）**：RL + 搜索的统一框架，把"belief state"当作输入，在两人零和里仍有均衡保证。
- **Student of Games（DeepMind 2023）**：统一完美 / 不完美信息搜索。
- 这是当前"主流前沿"的代表。读懂前面 0–6 级后，这两篇才读得动。

---

## 3. 重要边界条件（别在错误前提上浪费时间）

- **多人桌（3+）**：Nash 均衡既不唯一、也不再是"正确"的解概念，无强理论保证。Pluribus 在六人桌靠的是**经验上能赢**，不是求出了均衡。先在两人零和把一切跑通，再碰多人。
- **抽水（rake）**：真实平台的均衡和零抽水的均衡不同；低级别抽水高到即使完美策略也难盈利。如果你想建模真实盈利，rake 必须进博弈定义。
- **GTO ≠ 利润最大化**：均衡只保证不被剥削；利润来自对手的偏差。一桌全 GTO 玩家彼此收支平衡，再扣抽水一起亏。

---

## 4. 推荐参考

- Neller & Lanctot, *An Introduction to Counterfactual Regret Minimization* (2013) ── 入门必读，`kuhn_cfr.py` 即基于此。
- Brown & Sandholm, *Superhuman AI for heads-up no-limit poker: Libratus* (Science 2018)。
- Brown et al., *Superhuman AI for multiplayer poker: Pluribus* (Science 2019)。
- Brown et al., *Deep Counterfactual Regret Minimization* (ICML 2019)。
- Brown et al., *Combining Deep RL and Search for Imperfect-Information Games: ReBeL* (NeurIPS 2020)。
- **DeepMind OpenSpiel**：CFR / MCCFR / Deep CFR / NFSP 全有开源实现 + 标准博弈环境。
  自己写一遍后，拿它做"标准答案"对照，是最高效的学习闭环。

---

## 5. 你的下一步（具体）

1. 跑 `kuhn_cfr.py`，确认博弈价值 ≈ −0.0556。✅
2. 在它基础上加一个 **best-response / exploitability 计算器**——这是后续一切的"标尺"。
3. 把 vanilla 换成 **CFR+**，画 exploitability 曲线看加速。
4. 抽象出**通用博弈接口**，接入 **Leduc**。
5. 在 Leduc 上做 **external-sampling MCCFR**。
6. 之后再上 Deep CFR / 实时搜索。

> 注：本路线聚焦算法与原理的学习实现，全程基于玩具博弈和公开 benchmark。
> 关于"在真实在线平台自动对局"——几乎所有平台都禁止机器人与实时辅助(RTA)，
> 会封号没收资金，这部分前面已聊过，不在本学习项目范围内。
