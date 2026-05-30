"""
kuhn_cfr.py
===========
从零实现 vanilla CFR（Counterfactual Regret Minimization），在 Kuhn poker 上求解
近似纳什均衡。这是整个不完美信息博弈 / GTO 求解领域的 "hello world"。

吃透这个文件 = 吃透 CFR 的全部核心机制：
    - information set（信息集）：玩家"看得到的信息"决定决策点，而非完整状态
    - counterfactual regret（反事实遗憾）：如果当时选了别的动作，能多赚多少
    - regret matching：把策略调成正比于"正遗憾"
    - average strategy（平均策略）：收敛到纳什的是迭代过程的【平均】策略，不是最后一轮

参考：Neller & Lanctot, "An Introduction to Counterfactual Regret Minimization" (2013)
后续所有主流方法（MCCFR / Deep CFR / ReBeL）都是在这套骨架上做替换，见 ROADMAP.md。

Kuhn poker 规则：
    3 张牌 {J=1, Q=2, K=3}，两名玩家各下底注 1，各发一张牌。
    P1 先行动，动作 ∈ {pass(p), bet(b)}。
        P1 pass -> P2 pass：摊牌比大小，赢家 +1
                -> P2 bet  -> P1 pass(弃牌)：P2 赢 1
                           -> P1 bet (跟注)：摊牌比大小，赢家 +2
        P1 bet  -> P2 pass(弃牌)：P1 赢 1
                -> P2 bet (跟注)：摊牌比大小，赢家 +2

已知精确解（用于验证）：
    P1 的博弈价值 = -1/18 ≈ -0.0556
    存在一族均衡，参数 alpha ∈ [0, 1/3]：P1 拿 J 以概率 alpha 诈唬，拿 K 以 3*alpha 下注
"""

import numpy as np

ACTIONS = ["p", "b"]          # 0 = pass, 1 = bet
N_ACTIONS = len(ACTIONS)


class Node:
    """一个信息集（infoset）上的统计量。key = 玩家手牌 + 行动历史，例如 '1pb'。"""

    def __init__(self):
        self.regret_sum = np.zeros(N_ACTIONS)     # 累计反事实遗憾
        self.strategy_sum = np.zeros(N_ACTIONS)   # 累计（按到达概率加权的）策略，用于求平均

    def strategy(self, realization_weight):
        """regret matching：当前策略 ∝ max(累计遗憾, 0)；全非正则均匀分布。"""
        s = np.maximum(self.regret_sum, 0.0)
        total = s.sum()
        s = s / total if total > 0 else np.full(N_ACTIONS, 1.0 / N_ACTIONS)
        # 关键：用【到达本信息集的概率】给平均策略加权（CFR 收敛的核心）
        self.strategy_sum += realization_weight * s
        return s

    def average_strategy(self):
        total = self.strategy_sum.sum()
        if total > 0:
            return self.strategy_sum / total
        return np.full(N_ACTIONS, 1.0 / N_ACTIONS)


def is_terminal_payoff(history, cards, player, opponent):
    """若 history 已到终局，返回当前 player 视角的收益；否则返回 None。"""
    plays = len(history)
    if plays < 2:
        return None
    last_pass = history[-1] == "p"
    double_bet = history[-2:] == "bb"
    player_wins_showdown = cards[player] > cards[opponent]
    if last_pass:
        if history == "pp":                       # 两家都过 -> 摊牌争底注
            return 1 if player_wins_showdown else -1
        return 1                                   # 有人 bet 后对手弃牌 -> 当前 player 收 1
    if double_bet:                                 # bet 被 call -> 摊牌争 2
        return 2 if player_wins_showdown else -2
    return None


def cfr(cards, history, p_reach, node_map):
    """
    递归遍历博弈树。
        p_reach[i] = 玩家 i 按当前策略走到这个节点的概率（reach probability）
    返回：当前行动玩家视角的【反事实期望收益】。
    """
    player = len(history) % 2
    opponent = 1 - player

    payoff = is_terminal_payoff(history, cards, player, opponent)
    if payoff is not None:
        return payoff

    infoset = str(cards[player]) + history
    node = node_map.setdefault(infoset, Node())

    # 用对手到达本节点的概率作为"实现权重"给平均策略加权
    strategy = node.strategy(p_reach[player])

    action_util = np.zeros(N_ACTIONS)
    node_util = 0.0
    for a in range(N_ACTIONS):
        next_reach = p_reach.copy()
        next_reach[player] *= strategy[a]
        # 递归返回的是【下一手玩家】视角，取负号转回当前 player 视角
        action_util[a] = -cfr(cards, history + ACTIONS[a], next_reach, node_map)
        node_util += strategy[a] * action_util[a]

    # 反事实遗憾：用【对手的到达概率】加权（counterfactual = "假设我必到这里"）
    for a in range(N_ACTIONS):
        regret = action_util[a] - node_util
        node.regret_sum[a] += p_reach[opponent] * regret

    return node_util


def train(iterations, seed=0):
    rng = np.random.default_rng(seed)
    cards = np.array([1, 2, 3])
    node_map = {}
    util = 0.0
    for _ in range(iterations):
        rng.shuffle(cards)
        util += cfr(cards, "", np.ones(2), node_map)
    return util / iterations, node_map


def main():
    iterations = 200_000
    game_value, node_map = train(iterations)

    print(f"迭代次数: {iterations}")
    print(f"P1 平均博弈价值: {game_value:.4f}   (精确解 = -1/18 ≈ {-1/18:.4f})\n")
    print(f"{'infoset':<10}{'pass':>8}{'bet':>8}")
    print("-" * 26)
    for key in sorted(node_map.keys(), key=lambda k: (len(k), k)):
        avg = node_map[key].average_strategy()
        print(f"{key:<10}{avg[0]:>8.3f}{avg[1]:>8.3f}")

    # 自动验证：博弈价值应非常接近 -1/18
    err = abs(game_value - (-1 / 18))
    print(f"\n[验证] |博弈价值 - (-1/18)| = {err:.5f}", "  ✓ 通过" if err < 0.01 else "  ✗")


if __name__ == "__main__":
    main()
