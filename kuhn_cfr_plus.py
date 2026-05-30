"""
kuhn_cfr_plus.py
================
ROADMAP 阶梯 1：在 Kuhn poker 上做两件事——
  (1) 把 vanilla CFR 升级为 CFR+；
  (2) 写出 best-response / exploitability 计算器，作为后续所有阶梯的"标尺"。

本文件相对 kuhn_cfr.py（阶梯 0）多了三件东西：

  A. best-response / exploitability 计算器（精确，不采样）
     —— 两人零和里 best response 可【精确】计算，因此 exploitability 可精确算。
        完美均衡 = 0。这是检验后续每一级实现是否正确的唯一硬指标（ROADMAP §1）。

  B. CFR+（Tammelin 2014）：相对 vanilla 只换两个零件
       (1) regret-matching+：遗憾累加后立刻 floor 到 0（负遗憾不积累），
       (2) 线性加权平均：第 t 轮的策略贡献按权重 t 计入 strategy_sum
                       （晚期策略更接近均衡，给更高权重）。
     更新结构保持【同时更新】（与 vanilla kuhn_cfr.py 一致），最小改动、对照最清晰。

  C. 精确遍历替代采样：每轮枚举全部 6 种发牌（不再 rng.shuffle 采样），
     曲线无采样噪声，vanilla 与 CFR+ 的差距是【纯算法差】而非噪声差。

复用 kuhn_cfr.py 的博弈定义（ACTIONS / is_terminal_payoff），避免重复实现规则。

跑法：
    python kuhn_cfr_plus.py

【一个反直觉但真实的实验结论】
    在 Kuhn 这种极小博弈上，CFR+ 的渐近收敛斜率与 vanilla 都是 ~1/sqrt(T)
    （两者的 regret bound 同阶），CFR+ 只赢在常数上（约 30–40%）。
    ROADMAP 所谓"快一个数量级"是在【大博弈】(Leduc 起步)的现象——
    CFR+ 的戏剧性加速来自常数和实战 wall-clock，在小博弈不显著。
    本文件最后会原样打印两者的 exploitability 曲线，自己看。
"""

import sys
import numpy as np

from kuhn_cfr import ACTIONS, N_ACTIONS, is_terminal_payoff

# Windows 控制台默认 GBK，会把中文打成乱码；强制 UTF-8 输出
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

# 全部 6 种发牌：(P0 手牌, P1 手牌)，各 1/6 概率（第三张牌不用）
DEALS = [(a, b) for a in (1, 2, 3) for b in (1, 2, 3) if a != b]
CHANCE = 1.0 / len(DEALS)
NASH_VALUE_P0 = -1.0 / 18.0  # Kuhn 的精确博弈价值（P0 视角）


class Node:
    """一个信息集的统计量。key = str(玩家手牌) + 行动历史，例如 '1pb'。"""

    def __init__(self):
        self.regret_sum = np.zeros(N_ACTIONS)     # 累计反事实遗憾
        self.strategy_sum = np.zeros(N_ACTIONS)   # 累计（按权重 t 与到达概率加权的）策略，用于求平均

    def regret_matching(self):
        """当前策略 ∝ max(累计遗憾, 0)；全非正则均匀分布。"""
        s = np.maximum(self.regret_sum, 0.0)
        total = s.sum()
        return s / total if total > 0 else np.full(N_ACTIONS, 1.0 / N_ACTIONS)

    def average_strategy(self):
        total = self.strategy_sum.sum()
        if total > 0:
            return self.strategy_sum / total
        return np.full(N_ACTIONS, 1.0 / N_ACTIONS)


# ---------------------------------------------------------------------------
# CFR / CFR+ 核心（区别仅由 plus 开关控制；同时更新，结构与 kuhn_cfr.py 对齐）
# ---------------------------------------------------------------------------
def cfr(cards, history, reach, node_map, t, plus):
    """
    全树遍历（chance 已在外层按发牌枚举）。
        reach = [P0 自身到达概率, P1 自身到达概率, chance 到达概率]
        t    = 当前迭代序号（CFR+ 用它做线性加权平均）
        plus = True 启用 CFR+（RM+ flooring + 线性加权平均）
    返回：当前行动玩家视角的反事实期望收益。
    """
    plays = len(history)
    player = plays % 2
    opponent = 1 - player

    payoff = is_terminal_payoff(history, cards, player, opponent)
    if payoff is not None:
        return payoff

    infoset = str(cards[player]) + history
    node = node_map.setdefault(infoset, Node())
    strategy = node.regret_matching()

    # 平均策略权重：vanilla=1；CFR+=t（晚期权重大，因为晚期策略更接近均衡）
    weight = float(t) if plus else 1.0
    node.strategy_sum += weight * reach[player] * strategy

    action_util = np.zeros(N_ACTIONS)
    node_util = 0.0
    for a in range(N_ACTIONS):
        next_reach = reach.copy()
        next_reach[player] *= strategy[a]
        action_util[a] = -cfr(cards, history + ACTIONS[a], next_reach, node_map, t, plus)
        node_util += strategy[a] * action_util[a]

    # 反事实遗憾：用【对手 × chance】到达概率加权（= 除我以外所有人的到达概率）
    cf_weight = reach[opponent] * reach[2]
    for a in range(N_ACTIONS):
        regret = cf_weight * (action_util[a] - node_util)
        if plus:
            # regret-matching+：累加后立刻 floor 到 0，负遗憾不积累
            node.regret_sum[a] = max(node.regret_sum[a] + regret, 0.0)
        else:
            node.regret_sum[a] += regret

    return node_util


# ---------------------------------------------------------------------------
# 精确博弈价值（按 average strategy 评估整个 profile，P0 视角）
# ---------------------------------------------------------------------------
def profile_value(sigma):
    """两名玩家都按 sigma 打时，P0 的期望收益（精确，枚举全部发牌）。"""

    def get(infoset):
        return sigma.get(infoset, np.full(N_ACTIONS, 1.0 / N_ACTIONS))

    def ev(cards, history):
        plays = len(history)
        term_player = plays % 2
        p = is_terminal_payoff(history, cards, term_player, 1 - term_player)
        if p is not None:
            return p if term_player == 0 else -p  # 统一换算成 P0 视角
        strat = get(str(cards[term_player]) + history)
        return sum(strat[a] * ev(cards, history + ACTIONS[a]) for a in range(N_ACTIONS))

    return sum(CHANCE * ev(cards, "") for cards in DEALS)


# ---------------------------------------------------------------------------
# Best response / exploitability（精确）
# ---------------------------------------------------------------------------
def best_response_value(br, sigma):
    """
    玩家 br 对固定对手策略 sigma 做 best response 时，br 能拿到的期望收益。

    关键点（不完美信息）：br 在一个信息集里必须对【所有与之一致的对手手牌分布】
    （按 chance × 对手到达概率加权）求期望，再选使期望最大的【单一】动作——
    不能对不同对手手牌选不同动作（那是偷看底牌）。
    """

    def sig(infoset):
        return sigma.get(infoset, np.full(N_ACTIONS, 1.0 / N_ACTIONS))

    def term_val_to_br(history, cards):
        plays = len(history)
        tp = plays % 2
        p = is_terminal_payoff(history, cards, tp, 1 - tp)
        if p is None:
            return None
        # is_terminal_payoff 返回的是 "当前行动玩家" 视角；换算到 br 视角
        return p if tp == br else -p

    def ev(cards, history, policy):
        """br 按 policy（已定的 best response）、对手按 sigma 时，br 视角期望收益。"""
        tv = term_val_to_br(history, cards)
        if tv is not None:
            return tv
        player = len(history) % 2
        if player == br:
            a = policy[str(cards[br]) + history]
            return ev(cards, history + ACTIONS[a], policy)
        strat = sig(str(cards[player]) + history)
        return sum(strat[a] * ev(cards, history + ACTIONS[a], policy)
                   for a in range(N_ACTIONS))

    def opp_reach(cards, history):
        """对手按 sigma 走到该节点的到达概率（不含 chance、不含 br 自己的动作）。"""
        r = 1.0
        h = ""
        for i, act in enumerate(history):
            actor = i % 2
            if actor != br:  # 这一步是对手走的
                r *= sig(str(cards[actor]) + h)[ACTIONS.index(act)]
            h += act
        return r

    # 收集 br 的全部信息集
    br_infosets = {}

    def collect(cards, history):
        if term_val_to_br(history, cards) is not None:
            return
        if len(history) % 2 == br:
            br_infosets[str(cards[br]) + history] = (cards[br], history)
        for a in range(N_ACTIONS):
            collect(cards, history + ACTIONS[a])

    for cards in DEALS:
        collect(cards, "")

    # 自底向上（历史最长的信息集先定）逐个挑 best response 动作
    policy = {}
    for key, (card, history) in sorted(br_infosets.items(), key=lambda kv: -len(kv[1][1])):
        best_a, best_v = 0, None
        for a in range(N_ACTIONS):
            v = 0.0
            for cards in DEALS:
                if cards[br] != card:
                    continue
                v += CHANCE * opp_reach(cards, history) * ev(cards, history + ACTIONS[a], policy)
            if best_v is None or v > best_v:
                best_v, best_a = v, a
        policy[key] = best_a

    return sum(CHANCE * ev(cards, "", policy) for cards in DEALS)


def exploitability(node_map):
    """两人零和：exploitability = (BR(P0) + BR(P1)) / 2，完美均衡 = 0。"""
    sigma = {k: v.average_strategy() for k, v in node_map.items()}
    return (best_response_value(0, sigma) + best_response_value(1, sigma)) / 2.0


# ---------------------------------------------------------------------------
# 训练 + 在快照点记录 exploitability 曲线
# ---------------------------------------------------------------------------
def train(iterations, plus, snapshots):
    node_map = {}
    snap_set = set(snapshots)
    curve = []  # [(t, exploitability), ...]
    for t in range(1, iterations + 1):
        for cards in DEALS:                       # 枚举全部发牌（精确，无采样）
            cfr(list(cards), "", [1.0, 1.0, CHANCE], node_map, t, plus)
        if t in snap_set:
            curve.append((t, exploitability(node_map)))
    return node_map, curve


def main():
    iterations = 5000
    snapshots = [1, 5, 20, 100, 500, 1000, 2000, 5000]

    nm_vanilla, curve_vanilla = train(iterations, plus=False, snapshots=snapshots)
    nm_plus, curve_plus = train(iterations, plus=True, snapshots=snapshots)

    # ---- exploitability 对照表 ----
    print(f"{'iter':>6} | {'vanilla CFR':>14} | {'CFR+':>14} | {'CFR+ 优势':>12}")
    print("-" * 60)
    for (t, ev_v), (_, ev_p) in zip(curve_vanilla, curve_plus):
        ratio = ev_v / ev_p if ev_p > 0 else float("inf")
        print(f"{t:>6} | {ev_v:>14.6f} | {ev_p:>14.6f} | {ratio:>10.2f}x")

    # 给个 log-log 斜率（两端比较），让收敛阶可见
    import math
    def slope(curve):
        (t1, v1), (t2, v2) = curve[0], curve[-1]
        return (math.log(v1) - math.log(v2)) / (math.log(t2) - math.log(t1))
    print(f"\nlog-log 斜率（理论 vanilla≈0.5 即 1/sqrt(T)）："
          f" vanilla≈{slope(curve_vanilla):.2f}   CFR+≈{slope(curve_plus):.2f}")

    # ---- 精确博弈价值验证（升级版：精确遍历，非采样）----
    for name, nm in (("vanilla", nm_vanilla), ("CFR+", nm_plus)):
        sigma = {k: v.average_strategy() for k, v in nm.items()}
        gv = profile_value(sigma)
        err = abs(gv - NASH_VALUE_P0)
        flag = "[OK]" if err < 0.01 else "[FAIL]"
        print(f"[验证 {name}] P1 博弈价值 = {gv:.4f} "
              f"(精确解 {NASH_VALUE_P0:.4f})  |误差| = {err:.5f}  {flag}")

    # ---- CFR+ 最终平均策略 ----
    print(f"\nCFR+ 最终平均策略：")
    print(f"{'infoset':<10}{'pass':>8}{'bet':>8}")
    print("-" * 26)
    for key in sorted(nm_plus.keys(), key=lambda k: (len(k), k)):
        avg = nm_plus[key].average_strategy()
        print(f"{key:<10}{avg[0]:>8.3f}{avg[1]:>8.3f}")


if __name__ == "__main__":
    main()
