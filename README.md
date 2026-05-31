# 从零复刻 GTO 求解：实现笔记

> 配套 `ROADMAP.md` 的执行记录。ROADMAP 是 8 阶梯的【计划】, 本文是【实测发现】——
> 哪些阶梯按预期工作, 哪些暴露了 ROADMAP 没说清楚的坑.

## 项目是什么

学习/研究项目, 从零复刻 GTO (game-theoretic optimal) 求解器主流技术,
全程在玩具博弈 (Kuhn / Leduc / 变体) 上做. 走的是与学术圈教这块同样的路径.
**不**做实战机器人, 不做在线对局.

环境: Python 3.11, numpy 1.26, torch 2.4 (CUDA 11.8). 单机.

## 文件清单 (按阶梯组织)

| 阶梯 | 文件 | 内容 |
|------|------|------|
| 0 | `kuhn_cfr.py` | vanilla CFR on Kuhn (教学版) |
| 1 | `kuhn_cfr_plus.py` | CFR+ + best-response / exploitability (教学版) |
| 2 | `games.py` (KuhnState, LeducState) + `solver.py` (cfr, train, BR) | 通用 State 接口 + Leduc |
| 3 | `solver.py` (es_mccfr, train algo='mccfr') | external-sampling MCCFR |
| 4 | `games.py` (WideLeduc + 抽象子类) + `abstraction.py` | 动作抽象 + lift_strategy |
| 5 | `deep_cfr.py` | Deep CFR: 用 NN 拟合 regret |
| 6 | `subgame.py` | Phase A unsafe + Phase B max-margin gadget safe subgame solving |
| 7 | `rebel.py` | ReBeL Phase A: PBS 价值网络监督训练 |

## 8 阶梯逐站

每一站给三件事: **做了什么**, **实测数字**, **非平凡的发现**.

---

### 阶梯 0: vanilla CFR on Kuhn

**做了**: 表格 CFR + regret matching, 在 Kuhn (3 张牌单轮下注) 上跑.

**实测**: 200k 迭代 → P0 博弈价值 -0.0554 (精确解 -1/18 ≈ -0.0556). ✓

**非平凡的发现**:
- **平均策略 (`strategy_sum`) 才收敛到 Nash, 不是 last iterate**. 最常见的 CFR 实现 bug.
- **两种 reach probability 做两件事**: 平均策略加权用 acting player 自己的 reach,
  反事实遗憾加权用对手的 reach. 互换会静默破坏收敛.
- **infoset key = 玩家手牌 + 行动历史**, 不含对手手牌——这是 imperfect-information 的核心.

---

### 阶梯 1: CFR+ + best-response / exploitability

**做了**: 在 vanilla CFR 上换两个零件做 CFR+ (RM+ flooring + 线性加权平均);
写精确 BR 计算器作为后续所有阶梯的【标尺】.

**实测**: Kuhn 上 CFR+ 比 vanilla 快约 30-40%; Leduc 上快 ~2x. 与文献一致.

**非平凡的发现**:
- **CFR+ 在小博弈上的经验 slope 远超理论下界**. Kuhn 上 ≈ 0.68, BigLeduc(MAX_RAISES=10) 上
  实测 slope **1.34**, 而理论下界只是 0.5. 这个超出在阶梯 3 决定了 MCCFR 输 wall-clock.
- **BR/exploitability 是【唯一】可信的正确性硬指标**. 后续每一阶梯的新方法都拿这个对照.

---

### 阶梯 2: 通用接口 + Leduc

**做了**: 抽 OpenSpiel 风格的 State 接口 (duck-typed, `is_terminal/is_chance/current_player/
legal_actions/chance_outcomes/information_state/returns/child/depth`), 让 CFR 与具体博弈解耦.
接入 Leduc Hold'em.

**实测**: 同一份 `solver.cfr` 跑 Kuhn 与 Leduc 都通过验证. Leduc 288 信息集 + CFR+ 800 轮 → expl 0.031,
P0 价值 -0.085 (吻合文献参考).

**非平凡的发现**:
- **Leduc 的 round-2 玩家不能用 round1 长度算**. 标准 Leduc 规则: P0 在【每一轮】都先手, 所以
  `current_player = len(round2) % 2` (when public is not None), 不能回退用 round1.
  否则 round1='crc' 这种奇数长度的局面会让 P1 错误先手. **同一个 bug 在阶梯 6 又咬了我一次**
  (`leduc_round2_player` 的边界 case), 详见 §6.

---

### 阶梯 3: External-sampling MCCFR

**做了**: external sampling 把 chance / 对手节点改成"采样一个", 自己节点全枚举. 加 MCCFR+
(RM+ + 线性加权). 在 Leduc 和【放大的 Leduc】上对照 CFR / CFR+.

**实测 (Leduc, 1000 iter blueprint = expl 0.039 baseline)**:

| 博弈 | per-iter 比 MCCFR/CFR | CFR+ 14s 时 expl | MCCFR+ 同 wall expl |
|------|-----------------------|------------------|---------------------|
| Leduc 标准 (288 信息集) | 53x | 0.030 | 0.067 (输 2.2x) |
| BigLeduc(MAX_RAISES=4) | 85x | 0.078 | 0.18 (输 2.3x) |
| BigLeduc(MAX_RAISES=10, 4224 信息集) | **612x** | 0.185 | 0.186 (并列, 但 2.7x 时间) |

**非平凡的发现**:
- **per-iter 加速不抵 slope 劣势**. 即使 BigLeduc(10) 把 per-iter 拉到 612x, MCCFR 的实测
  slope 仅 0.45-0.65 vs CFR+ 1.34, 在低 expl 区间差距越拉越大.
- **MCCFR 的真正主场不在 Leduc 家族**. 概念上"采样换枚举"换出的优势, 在 N < 10^4 的博弈
  几乎不会体现. NLHE 等 N > 10^7 的博弈才是 MCCFR 唯一可行的地方.
- **MCCFR+ 的 RM+ flooring 在小博弈意义有限**, 因为 slope 天花板早就到了. CFR+ 的"魔法"
  是博弈结构相关的, 不是算法本身.

---

### 阶梯 4: 动作抽象

**做了**: 加 `WideLeducState`——和 Leduc 同形但每轮 2 种 raise size (小 's' / 大 'b').
两个抽象子类 `SmallRaiseLeduc` (只小注) / `BigRaiseLeduc` (只大注). `lift_strategy()`
把受限游戏的 σ 提升到全游戏 action space (禁用 action 概率设 0).

**实测 (CFR+ 500 iters)**:

| 方案 | 信息集 | wall | 抽象内 expl | 全游戏 lifted expl |
|------|--------|------|-------------|---------------------|
| WideLeduc 基线 | 1680 | 41.3s | — | **0.067** |
| SmallRaise (只小注) | 288 | 6.5s | 0.034 | **1.97** (+1.90) |
| BigRaise (只大注) | 288 | 6.5s | 0.039 | **2.59** (+2.52) |

**非平凡的发现**:
- **压缩 5.8x → 加速 6.3x 几乎线性**, 但**抽象代价 ~30x 暴涨**. "扔掉一个 raise size"
  这种朴素抽象代价完全不可接受.
- **抽象内 expl ≈ 0 是误导指标**. 抽象游戏自以为自己解开了, 但放回全游戏被 BR 系统性
  剥削——BR 知道对手永远不用某种 size, 可精准预测.
- **大注抽象比小注抽象更糟 (2.59 > 1.97)**: 承诺总是高额加注暴露更多 EV. 这个不对称
  解释了真实 NLHE GTO 求解器为什么必须保留多个代表性 size (33% / 100% / 200% 底池 +
  all-in) **加 raise-size translation**.

---

### 阶梯 5: Deep CFR

**做了**: 用 NN V_p(infoset_feat) 拟合每个玩家的累计遗憾, 替代显式 regret_sum 表.
external-sampling 遍历把 (feat, regret, weight=t) 攒进 reservoir buffer, 每外环 V 重新
初始化 from scratch 训练. 平均策略简化为表格 (Π net 在 Leduc 太小没必要).

**实测 (Leduc, 300 outer iter / 1246s)**:

| 阶段 | outer | expl | P0 价值 | 备注 |
|------|-------|------|---------|------|
| cold reinit (Brown 2019 默认) | 50 | 0.45 | -0.18 | plateau 严重 |
| warm-start V net | 100 | 0.24 | -0.113 | log-log slope 0.79 (vs cold 0.32) |
| warm 长跑 | 300 | 0.28 | **-0.0926** | expl 在 0.24-0.29 震荡, 价值收敛 |

**非平凡的发现**:
- **expl floor 现象**: expl 在 0.24-0.29 之间震荡, 无论再跑多少 outer 都不进一步下降.
  **但 P0 博弈价值连续改善**, 最终到 -0.0926 (vs 文献 -0.085, 误差 0.008).
  → **expl (最坏情况) 与博弈价值 (平均) 对 NN 近似误差敏感度不同**. NN 容量 + 训练噪声 +
  reservoir 替换共同给出 expl floor; 常走路径的策略精度足够 → 博弈价值仍准.
  这是 Deep CFR 的真实代价: 用精度上限换取规模扩展性. 小博弈上 floor 显眼, 大博弈上是
  唯一可行 (tabular 装不下).
- **warm-start NN 比 Brown 论文默认的 cold reinit 更稳——在 Leduc 这种数据稀的小博弈上**.
  cold reinit 的设计本意是大博弈数据充沛 + 避免早期错误持续偏置. 小博弈条件不同 →
  默认设置反而拖后腿. **典型的"论文默认值是为它特定 scale 调优的"教训**.
- **批量 NN 前向缓存 σ 几乎必须**: 一次性枚举所有 infoset 批量 NN forward, traversal
  里不碰 NN, 否则 demo 慢 10x+.

---

### 阶梯 6: 实时搜索 (subgame solving)

**做了**:
- **Phase A** (unsafe re-solving): 在每个 round-2 入口用 σ_bp 算 belief, 重解子博弈,
  σ_re 拼回 σ_bp, 在全 Leduc 上算 expl.
- **Phase B** (safe re-solving with max-margin gadget, Burch & Bowling 2014): opp 玩家
  在子博弈起点加 enter/leave 选项, leave terminal payoff = `v_bp_cf / pi_{-opp}`.
  每个子博弈跑两遍 gadget (opp=P0 / opp=P1), 分别 splice 对应一侧的 round-2 infoset.

**实测 (Leduc CFR+ 500 iters blueprint = expl 0.039)**:

| 方案 | expl | Δ vs blueprint |
|------|------|----------------|
| blueprint σ_bp | 0.0392 | (基线) |
| Phase A unsafe (1000 iter/subgame) | 0.0667 | **+0.028 回升** |
| Phase B safe gadget (200 iter) | 0.0608 | +0.022 |
| Phase B safe gadget (1000 iter) | 0.0431 | +0.004 |
| Phase B safe gadget (3000 iter) | 0.0402 | +0.001 |
| Phase B safe gadget (8000 iter) | 0.0373 | **-0.002** |

**非平凡的发现**:
- **Unsafe 的失败是 ROADMAP §0 "不完美信息不可做子博弈分解"的硬实证**:
  σ_re 是基于 σ_bp 投影到子博弈的对手 range 算的最优响应, 拼回去 round 1 还是 σ_bp,
  但 σ_bp 的 round 1 当年是对应 "round 2 也是 σ_bp" 的自洽响应——现在不自洽了,
  BR 调整 round-1 路由到 σ_re 表现最差的子博弈, 把不一致剥削掉.
- **Gadget Nash 收敛比纯子博弈慢**, leave terminal 是跳变收益. iter 不够时 Δ 是小幅正值,
  iter 足够后趋向 ≤ 0 的理论保证 (8000 iter 实测 Δ = -0.002).
- **调试出的两个 ReBeL 之前没暴露的 bug**:
  - (a) `leduc_round2_player` 在 r2="" 时错用 `len(r1) % 2`. Round 2 永远从 P0 开始,
       与 r1 长度无关——但 r2 为空时这个事实必须显式编码, 别用 r1 兜底.
       这是阶梯 2 的"P0 每轮先手"性质再次咬人.
  - (b) `u_leave` 归一化分母用错: 用了 normalized marginal belief (含 σ_bp_opp 因子),
       应该用 `pi_{-opp}` (不含 opp 自己的 σ). 两者差一个 σ_bp_opp_reach(c_opp) 比例,
       使不同 c_opp 的 gadget threshold 被相对错误放缩, opp 在某些 c_opp 上过度自由,
       破坏整个安全保证.

  两个 bug 都不显然——光看代码很难看出, 必须靠 expl 数字反推: "为什么 safe gadget 更糟?"

---

### 阶梯 7: ReBeL Phase A (价值网络) + Phase B 失败的诚实记录

**做了**:
- **Phase A** ✓: PBS (Public Belief State) = (round1 history, public card, joint belief
  over private hands). 17 维 PBS 特征 + 3 维 hand + 1 维 player = 21 维 NN 输入.
  用阶梯 6 的子博弈 solver 当 oracle, 算 (player, hand) → equilibrium expected utility.
  4-layer MLP hidden=128. 315 个 PBS (15 blueprint posterior + 300 Dirichlet α=0.5) × 6
  个 (player, hand) = 1890 个训练例.
- **Phase B** ✗: 试图把 NN/oracle 装到 depth-limited CFR 里——round-2 入口用 NN 给 value,
  round-1 跑 CFR. 失败了, 但失败的方式有价值.

**实测**:
- NN 训练: train MSE 0.015, val MSE 2.00 (baseline predict-zero MSE = 16.09).
  **解释方差 87.5%**, 大多数 hand 误差 < 0.5 chip.
- Phase B with NN: spliced expl **2.19** (vs blueprint 0.04). 比 unsafe re-solving 还糟.
- Phase B with **ORACLE 真值** (NN 视为完美): spliced expl **1.72**. **仍然失败**.

**非平凡的发现** (这是阶梯 7 唯一的硬收获):
- **Phase B 失败不是 NN 精度问题**. 用 oracle 真值代替仍失败, 排除了"NN 不够准"这个解释.
- **真正问题: 固定 belief 的 dl-CFR 架构不成立**. CFR 跑出来 σ_dl 偏离 σ_bp 后, 叶节点
  的真实 belief 也跟着偏, 但 NN/oracle 仍按 σ_bp belief 给值——形成"值错→策略错→belief
  更错"的发散循环. 实测 σ_dl 在很多 round-1 infoset 上和 σ_bp 差出 0.5 以上.
- **ReBeL 论文 (Brown 2020) 真正的核心技术 = 动态 belief 重算**: 每次 CFR 迭代用当前 σ
  重新算叶节点的 joint belief, 让 NN 拿到的 belief 始终自洽. 这需要 PBS-level CFR + 公开
  game tree formulation, 工程量大. 本 demo 没实现.
- **Phase A 单独是个有意义的结果**: 证明 V_θ 可学到 PBS → value 的映射. 这是必要前提.
  但不是充分的——把 V_θ 真的用起来还需要 Phase B/C 的工程.

---

## 整条路线最值得带走的三个发现

跑完 0-7, 如果只能记住三件事, 是这三件:

### 1. **小博弈上 CFR+ 几乎不可战胜**
CFR+ 的经验 slope 在 Leduc 家族上达到 1.0-1.3 (理论下界只有 0.5). 这个"博弈结构相关"
的额外加速吃掉了 MCCFR 的 per-iter 优势——即使把 per-iter 比拉到 612x, 同 wall-clock
下 MCCFR/MCCFR+/Deep CFR 都输 CFR+. 所有"用 NN 替代 tabular"的方法只在 tabular 跑不动
的规模 (N > 10^7) 才显出价值. **不要在 Leduc 上 benchmark Deep CFR 的"速度"——它就是
注定输的**.

### 2. **离散抽象代价 30x 起跳**
朴素 "扔掉一个 raise size" 这种动作抽象, 在抽象内自我感觉良好 (expl 0.03), 拼回全游戏
被 BR 系统性剥削到 expl 2.0+. 真实 NLHE 求解器必须**保留多个有代表性的 bet size +
raise-size translation**——不是工程偷懒, 是被这 30x 代价逼的.

### 3. **不完美信息分解的两个独立陷阱**

不完美信息求解里"分块解决再拼回"这件事, 有两个独立的失效模式, 各自需要不同的修法:

- **拼接策略层** (阶梯 6): 子博弈再解出 σ_re 拼回 σ_bp, 不加 gadget 会被 BR 用 round-1/
  round-2 不一致剥削. 修法: **max-margin gadget** 给对手"离开拿 blueprint 保底"的选项,
  约束 σ_re 不能把对手 BR 推到比 blueprint 更高.

- **belief 演化层** (阶梯 7): 把 NN 装到 dl-CFR 叶节点也不能用固定 belief, 因为 CFR 跑
  起来 σ 在变, 真实 belief 跟着变. 修法: **每次 CFR 迭代动态重算 belief**, 让 NN/oracle
  拿到的 belief 始终是当前 σ 下的, 自洽.

阶梯 6 的 gadget 解决了"策略不一致", 阶梯 7 的动态 belief 解决了"信念不一致".
两个都是不完美信息求解的本质难点, 各自需要专门的机制. ReBeL 的真正贡献是把这两层
+ NN 函数逼近 + self-play 同时搞定.

---

## 这条路线没做完的部分

按 ROADMAP 阶梯划分, 本项目的实现深度:

| 阶梯 | 完成度 |
|------|--------|
| 0-1 | ✓ 完整 |
| 2 | ✓ 完整 |
| 3 | ✓ 完整 (MCCFR + MCCFR+) |
| 4 | ✓ 动作抽象完整; 牌面抽象跳过 (Leduc 3 ranks 没什么可 bucketing 的) |
| 5 | ✓ Deep CFR (regret net) + tabular Π; 完整 Π net 跳过 (Leduc 太小没必要) |
| 6 | ✓ Phase A unsafe + Phase B max-margin gadget; Phase C (depth-limited + multiple continuation strategies) 跳过 |
| 7 | Phase A ✓ (PBS value net), Phase B ✗ (失败的诚实记录), Phase C 跳过 (self-play 训练循环) |

阶梯 7 的 Phase B/C 是这条路线唯一**完整 ReBeL 论文该有但本 demo 没有**的部分.
拿掉那个工程就读不动 Schmid 2023 (Student of Games).

## 下一步可能方向

按"想理解什么"分:

- **理解 ReBeL 真正的工程**: 实现 PBS-level CFR + 动态 belief 重算, 把阶梯 7 Phase B 补上.
- **理解抽象 + Deep CFR 的实战配合**: 阶梯 4 + 5 配合做 NLHE 子集 (5-50bb push/fold),
  看 NN 在抽象游戏上的表现.
- **理解多人 (3+) 博弈**: ROADMAP §3 说多人没有强理论保证. Pluribus 在 6 人桌靠的是
  经验上能赢. 跑 3 人 Kuhn 看 CFR 自我对弈会不会循环, 是个有趣的小实验.

按"想做什么"分:

- 本项目止步于此, 它已经是 ROADMAP 0-7 的完整覆盖 (除 7 Phase B/C).
- 想往实战方向走: 这条路线明确不包含, 见 ROADMAP §0 / §3.
