"""
solver.py
=========
ROADMAP 阶梯 2：通用 CFR / CFR+ + best-response / exploitability。

【完全跑在 games.py 的 State 接口上】，不知道也不关心是哪个博弈。
同一份代码可同时解 Kuhn 与 Leduc——这就是抽象出接口的意义。

跑法：
    python solver.py kuhn        # 解 Kuhn（验证 -1/18，exploitability → 0）
    python solver.py leduc       # 解 Leduc（验证 exploitability 单调下降）
"""

import sys
import math
import time

import numpy as np

from games import kuhn_root, leduc_root

# Windows 控制台默认 GBK，强制 UTF-8
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass


# ===========================================================================
# 信息集节点
# ===========================================================================
class Node:
    __slots__ = ('regret_sum', 'strategy_sum', 'n')

    def __init__(self, n):
        self.n = n
        self.regret_sum = np.zeros(n)
        self.strategy_sum = np.zeros(n)

    def regret_matching(self):
        s = np.maximum(self.regret_sum, 0.0)
        total = s.sum()
        if total > 0:
            return s / total
        return np.full(self.n, 1.0 / self.n)

    def average_strategy(self):
        total = self.strategy_sum.sum()
        if total > 0:
            return self.strategy_sum / total
        return np.full(self.n, 1.0 / self.n)


# ===========================================================================
# CFR / CFR+ 核心（plus=True 启用 RM+ + 线性加权平均）
# ===========================================================================
def cfr(state, reach, node_map, t, plus, np_players):
    """
    reach: 长度 np_players+1，最后一项是 chance 到达概率。
    返回：每个玩家视角的期望收益（list）。
    """
    if state.is_terminal():
        return state.returns()

    if state.is_chance():
        v = [0.0] * np_players
        for action, prob in state.chance_outcomes():
            new_reach = reach.copy()
            new_reach[-1] *= prob
            sub = cfr(state.child(action), new_reach, node_map, t, plus, np_players)
            for i in range(np_players):
                v[i] += prob * sub[i]
        return v

    player = state.current_player()
    legal = state.legal_actions()
    n = len(legal)
    key = state.information_state(player)
    node = node_map.get(key)
    if node is None:
        node = Node(n)
        node_map[key] = node
    strategy = node.regret_matching()

    # 平均策略权重：vanilla=1，CFR+=t
    weight = float(t) if plus else 1.0
    node.strategy_sum += weight * reach[player] * strategy

    action_utils = [None] * n
    node_util = [0.0] * np_players
    for i, a in enumerate(legal):
        new_reach = reach.copy()
        new_reach[player] *= strategy[i]
        sub = cfr(state.child(a), new_reach, node_map, t, plus, np_players)
        action_utils[i] = sub
        for p in range(np_players):
            node_util[p] += strategy[i] * sub[p]

    # 反事实权重 = 除 player 外所有 reach 之积（含 chance）
    cf = 1.0
    for j in range(np_players + 1):
        if j != player:
            cf *= reach[j]

    for i in range(n):
        regret = cf * (action_utils[i][player] - node_util[player])
        if plus:
            node.regret_sum[i] = max(node.regret_sum[i] + regret, 0.0)
        else:
            node.regret_sum[i] += regret

    return node_util


# ===========================================================================
# 精确博弈价值（两家都按 average strategy 走）
# ===========================================================================
def profile_value(node_map, root_factory):
    sigma = {k: v.average_strategy() for k, v in node_map.items()}
    np_players = root_factory().NUM_PLAYERS

    def ev(state):
        if state.is_terminal():
            return state.returns()
        if state.is_chance():
            v = [0.0] * np_players
            for a, p in state.chance_outcomes():
                sub = ev(state.child(a))
                for i in range(np_players):
                    v[i] += p * sub[i]
            return v
        player = state.current_player()
        legal = state.legal_actions()
        key = state.information_state(player)
        strat = sigma.get(key, np.full(len(legal), 1.0 / len(legal)))
        v = [0.0] * np_players
        for i, a in enumerate(legal):
            sub = ev(state.child(a))
            for j in range(np_players):
                v[j] += strat[i] * sub[j]
        return v

    return ev(root_factory())[0]   # P0 视角


# ===========================================================================
# Best response / exploitability（精确，跑在通用接口上）
# ===========================================================================
def best_response_value(br, sigma, root_factory):
    """
    玩家 br 对固定对手策略 sigma 做 best response 时，br 能拿到的期望收益。
    关键：br 在一个信息集里必须挑【单一】动作（不能偷看对手手牌），
    所以要按 cf_reach（chance × 对手到达概率）加权后再 argmax。

    流程：
      1) 一次树遍历，收集每个 br 信息集下的全部一致状态 + 各自 cf_reach。
      2) 按【实际动作深度】降序逐个决定 BR 动作（深的子孙先定，浅的根后定）。
      3) 最终从根 ev 出 BR value。
    """
    np_players = root_factory().NUM_PLAYERS

    def get_strat(state, player, legal):
        return sigma.get(state.information_state(player),
                         np.full(len(legal), 1.0 / len(legal)))

    br_infosets = {}    # key -> list of (state, cf_reach)

    def collect(state, cf_reach):
        if state.is_terminal():
            return
        if state.is_chance():
            for a, p in state.chance_outcomes():
                collect(state.child(a), cf_reach * p)
            return
        player = state.current_player()
        legal = state.legal_actions()
        if player == br:
            key = state.information_state(br)
            br_infosets.setdefault(key, []).append((state, cf_reach))
            # br 自己的动作不计入 cf_reach
            for a in legal:
                collect(state.child(a), cf_reach)
        else:
            strat = get_strat(state, player, legal)
            for i, a in enumerate(legal):
                collect(state.child(a), cf_reach * strat[i])

    collect(root_factory(), 1.0)

    policy = {}

    def ev(state):
        if state.is_terminal():
            return state.returns()[br]
        if state.is_chance():
            return sum(p * ev(state.child(a)) for a, p in state.chance_outcomes())
        player = state.current_player()
        legal = state.legal_actions()
        if player == br:
            key = state.information_state(br)
            a = policy[key]
            return ev(state.child(a))
        strat = get_strat(state, player, legal)
        return sum(strat[i] * ev(state.child(a)) for i, a in enumerate(legal))

    # 按【动作深度】降序——深的子孙先定；len(key) 在 Kuhn 上等价，但 Leduc 必须用真深度
    sorted_keys = sorted(br_infosets,
                         key=lambda k: -br_infosets[k][0][0].depth())
    for key in sorted_keys:
        states = br_infosets[key]
        legal = states[0][0].legal_actions()
        best_a, best_v = legal[0], None
        for a in legal:
            cfv = 0.0
            for st, cf_reach in states:
                cfv += cf_reach * ev(st.child(a))
            if best_v is None or cfv > best_v:
                best_v, best_a = cfv, a
        policy[key] = best_a

    return ev(root_factory())


def exploitability(node_map, root_factory):
    sigma = {k: v.average_strategy() for k, v in node_map.items()}
    return (best_response_value(0, sigma, root_factory)
            + best_response_value(1, sigma, root_factory)) / 2.0


# ===========================================================================
# 训练循环 + 在快照点记录 exploitability
# ===========================================================================
def train(root_factory, iterations, plus, snapshots):
    node_map = {}
    snap_set = set(snapshots)
    curve = []
    np_players = root_factory().NUM_PLAYERS
    for t in range(1, iterations + 1):
        reach = [1.0] * (np_players + 1)
        cfr(root_factory(), reach, node_map, t, plus, np_players)
        if t in snap_set:
            curve.append((t, exploitability(node_map, root_factory)))
    return node_map, curve


# ===========================================================================
# 主程序
# ===========================================================================
GAMES = {
    "kuhn":  dict(root=kuhn_root,  iters=2000, snaps=[10, 50, 200, 500, 1000, 2000],
                  known_value=-1/18, value_label="-1/18"),
    "leduc": dict(root=leduc_root, iters=800,  snaps=[10, 50, 100, 200, 400, 800],
                  known_value=None,  value_label="文献参考 ≈ -0.085"),
}


def main():
    game = sys.argv[1] if len(sys.argv) > 1 else "kuhn"
    if game not in GAMES:
        print(f"未知博弈: {game}；可选: {list(GAMES)}")
        return 1
    cfg = GAMES[game]
    root, iters, snaps = cfg["root"], cfg["iters"], cfg["snaps"]

    print(f"=== 博弈: {game}  迭代: {iters}  快照: {snaps} ===")

    t0 = time.time()
    nm_v, curve_v = train(root, iters, plus=False, snapshots=snaps)
    t1 = time.time()
    nm_p, curve_p = train(root, iters, plus=True, snapshots=snaps)
    t2 = time.time()
    print(f"训练耗时: vanilla {t1-t0:.1f}s   CFR+ {t2-t1:.1f}s")
    print(f"信息集数: vanilla {len(nm_v)}   CFR+ {len(nm_p)}")

    # --- exploitability 对照 ---
    print(f"\n{'iter':>6} | {'vanilla expl':>14} | {'CFR+ expl':>14} | {'CFR+ 优势':>10}")
    print("-" * 60)
    for (t, ev_v), (_, ev_p) in zip(curve_v, curve_p):
        ratio = ev_v / ev_p if ev_p > 0 else float("inf")
        print(f"{t:>6} | {ev_v:>14.6f} | {ev_p:>14.6f} | {ratio:>8.2f}x")

    def slope(curve):
        (t1, v1), (t2, v2) = curve[0], curve[-1]
        if v1 <= 0 or v2 <= 0:
            return float("nan")
        return (math.log(v1) - math.log(v2)) / (math.log(t2) - math.log(t1))
    print(f"\nlog-log 斜率（理论下界 ≈ 0.5）："
          f" vanilla≈{slope(curve_v):.2f}   CFR+≈{slope(curve_p):.2f}")

    # --- 精确博弈价值 ---
    for name, nm in (("vanilla", nm_v), ("CFR+", nm_p)):
        gv = profile_value(nm, root)
        if cfg["known_value"] is not None:
            err = abs(gv - cfg["known_value"])
            flag = "[OK]" if err < 0.01 else "[FAIL]"
            print(f"[验证 {name}] P0 博弈价值 = {gv:.4f}  "
                  f"(精确解 {cfg['known_value']:.4f}, {cfg['value_label']})  "
                  f"|误差|={err:.5f}  {flag}")
        else:
            print(f"[{name}] P0 博弈价值 = {gv:.4f}  ({cfg['value_label']})")

    # --- Leduc 时打印若干典型 infoset ---
    if game == "leduc":
        keys = sorted(nm_p.keys())
        # 取几个有代表性的：根、各私牌的开局、面对加注
        showcases = [k for k in keys if k.endswith('|/')][:3]   # 开局首决策
        showcases += [k for k in keys if 'r/' in k and k.count('|') == 2][:3]
        showcases += [k for k in keys if '/r' in k][:3]
        showcases = list(dict.fromkeys(showcases))   # 去重保序
        print("\n[CFR+ Leduc 部分平均策略]")
        for k in showcases:
            avg = nm_p[k].average_strategy()
            legal = None  # 无法从 key 反查 legal，但我们知道动作顺序由 LeducState 决定
            print(f"  {k:<22}  -> {np.round(avg, 3)}")

    if game == "kuhn":
        print("\n[CFR+ Kuhn 最终平均策略]")
        print(f"{'infoset':<10}{'pass':>8}{'bet':>8}")
        print("-" * 26)
        for k in sorted(nm_p.keys(), key=lambda x: (len(x), x)):
            avg = nm_p[k].average_strategy()
            print(f"{k:<10}{avg[0]:>8.3f}{avg[1]:>8.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
