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
# External-Sampling MCCFR（阶梯 3）
# ===========================================================================
# 与 full-traversal CFR 的核心区别：
#   - chance 节点：按概率【采样 1 个】结果（而不是枚举全部）
#   - 对手决策点：按对手 sigma【采样 1 个】动作，顺手把对手 sigma 累进 strategy_sum
#   - 更新者自己决策点：【全枚举】所有动作，算每个动作的反事实值，更新自己的遗憾
# 关键性质：外部采样下，更新者的遗憾估计【天然无偏】，无需 importance weight。
# 代价：每 iter 只摸到树的一条路径，估计带噪；但每 iter 便宜得多——这是用 wall-clock
#       而非 iter count 才能看出来的优势。
# ---------------------------------------------------------------------------
def _sample(probs, rng):
    """手写 inverse-CDF；小数组上比 rng.choice(p=...) 快约 15x。"""
    r = rng.random()
    c = 0.0
    for i, p in enumerate(probs):
        c += p
        if r < c:
            return i
    return len(probs) - 1


def es_mccfr(state, sample_player, t, plus, node_map, rng):
    """对玩家 sample_player 做一次外部采样遍历，返回他在本路径上的收益。"""
    if state.is_terminal():
        return state.returns()[sample_player]

    if state.is_chance():
        outcomes = state.chance_outcomes()
        idx = _sample([p for _, p in outcomes], rng)
        return es_mccfr(state.child(outcomes[idx][0]), sample_player, t, plus, node_map, rng)

    player = state.current_player()
    legal = state.legal_actions()
    n = len(legal)
    key = state.information_state(player)
    node = node_map.get(key)
    if node is None:
        node = Node(n)
        node_map[key] = node
    sigma = node.regret_matching()

    if player == sample_player:
        # 全枚举更新者自己的动作
        utils = np.zeros(n)
        for i, a in enumerate(legal):
            utils[i] = es_mccfr(state.child(a), sample_player, t, plus, node_map, rng)
        node_util = float(sigma @ utils)
        for i in range(n):
            r = utils[i] - node_util
            if plus:
                node.regret_sum[i] = max(node.regret_sum[i] + r, 0.0)
            else:
                node.regret_sum[i] += r
        return node_util

    # 对手：累计平均策略 + 采样 1 个动作
    weight = float(t) if plus else 1.0
    node.strategy_sum += weight * sigma
    idx = _sample(sigma, rng)
    return es_mccfr(state.child(legal[idx]), sample_player, t, plus, node_map, rng)


# ===========================================================================
# 训练循环（full / mccfr 统一接口；返回 [(iter, wall_sec, exploitability), ...]）
# ===========================================================================
def train(root_factory, iterations, plus, snapshots, algo="full", seed=0):
    """algo ∈ {'full','mccfr'}。"""
    node_map = {}
    snap_set = set(snapshots)
    curve = []
    np_players = root_factory().NUM_PLAYERS
    rng = np.random.default_rng(seed)
    t_start = time.time()
    for t in range(1, iterations + 1):
        if algo == "full":
            reach = [1.0] * (np_players + 1)
            cfr(root_factory(), reach, node_map, t, plus, np_players)
        else:
            for sp in (0, 1):           # 交替更新两个玩家
                es_mccfr(root_factory(), sp, t, plus, node_map, rng)
        if t in snap_set:
            wall = time.time() - t_start
            curve.append((t, wall, exploitability(node_map, root_factory)))
    return node_map, curve


# ===========================================================================
# 主程序
# ===========================================================================
GAMES = {
    "kuhn":  dict(root=kuhn_root,  known_value=-1/18, value_label="-1/18",
                  full_iters=2000,  full_snaps=[10, 50, 200, 500, 1000, 2000],
                  mccfr_iters=30000, mccfr_snaps=[100, 500, 2000, 10000, 30000]),
    "leduc": dict(root=leduc_root, known_value=None,  value_label="文献参考 ≈ -0.085",
                  full_iters=800,   full_snaps=[50, 100, 200, 400, 800],
                  mccfr_iters=30000, mccfr_snaps=[300, 1000, 3000, 10000, 30000]),
}


def _slope(curve):
    """log-log 斜率（用 (iter, expl) 两端估计）。"""
    (t1, _, v1), (t2, _, v2) = curve[0], curve[-1]
    if v1 <= 0 or v2 <= 0:
        return float("nan")
    return (math.log(v1) - math.log(v2)) / (math.log(t2) - math.log(t1))


def _print_curve(name, curve):
    print(f"\n[{name}]   {'iter':>7} | {'wall(s)':>8} | {'expl':>10}")
    for t, w, e in curve:
        print(f"{'':>{len(name)+3}}  {t:>7} | {w:>8.2f} | {e:>10.6f}")
    print(f"   log-log 斜率(iter→expl)≈ {_slope(curve):.2f}")


def _interp_expl_at_wall(curve, target_wall):
    """在 (wall, expl) 曲线上做 log-log 线性插值；target_wall 越界用最近端点。"""
    pts = [(w, e) for _, w, e in curve if e > 0]
    if not pts:
        return float("nan")
    if target_wall <= pts[0][0]:
        return pts[0][1]
    if target_wall >= pts[-1][0]:
        return pts[-1][1]
    for (w0, e0), (w1, e1) in zip(pts, pts[1:]):
        if w0 <= target_wall <= w1:
            a = (math.log(target_wall) - math.log(w0)) / (math.log(w1) - math.log(w0))
            return math.exp(math.log(e0) + a * (math.log(e1) - math.log(e0)))
    return float("nan")


def main():
    game = sys.argv[1] if len(sys.argv) > 1 else "kuhn"
    algo = sys.argv[2] if len(sys.argv) > 2 else "both"
    if game not in GAMES:
        print(f"未知博弈: {game}；可选: {list(GAMES)}")
        return 1
    if algo not in ("full", "mccfr", "both"):
        print(f"未知算法: {algo}；可选: full / mccfr / both")
        return 1
    cfg = GAMES[game]
    root = cfg["root"]

    print(f"=== 博弈: {game}  算法: {algo} ===")

    full_curve = mccfr_curve = None
    nm_full = nm_mccfr = None

    if algo in ("full", "both"):
        nm_full, full_curve = train(root, cfg["full_iters"], plus=True,
                                    snapshots=cfg["full_snaps"], algo="full")
        _print_curve("full CFR+", full_curve)
        print(f"  信息集数: {len(nm_full)}")

    if algo in ("mccfr", "both"):
        nm_mccfr, mccfr_curve = train(root, cfg["mccfr_iters"], plus=True,
                                      snapshots=cfg["mccfr_snaps"], algo="mccfr", seed=0)
        _print_curve("ES-MCCFR+", mccfr_curve)
        print(f"  信息集数: {len(nm_mccfr)}")

    # --- wall-clock 对照（阶梯 3 的真正卖点）---
    if algo == "both":
        # 在两个算法都跑过的 wall-clock 区间挑几个点对比
        max_overlap = min(full_curve[-1][1], mccfr_curve[-1][1])
        targets = [w for w in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0) if w <= max_overlap]
        print(f"\n=== wall-clock 对照 (相同墙钟下 expl 谁更低) ===")
        print(f"{'wall(s)':>8} | {'full CFR+ expl':>16} | {'MCCFR+ expl':>14} | {'MCCFR 优势':>10}")
        print("-" * 64)
        for w in targets:
            ef = _interp_expl_at_wall(full_curve, w)
            em = _interp_expl_at_wall(mccfr_curve, w)
            ratio = ef / em if em > 0 else float('inf')
            print(f"{w:>8.1f} | {ef:>16.6f} | {em:>14.6f} | {ratio:>8.2f}x")

    # --- 精确博弈价值（用末尾的节点表）---
    for name, nm in (("full CFR+", nm_full), ("ES-MCCFR+", nm_mccfr)):
        if nm is None:
            continue
        gv = profile_value(nm, root)
        if cfg["known_value"] is not None:
            err = abs(gv - cfg["known_value"])
            flag = "[OK]" if err < 0.01 else "[FAIL]"
            print(f"[验证 {name}] P0 博弈价值 = {gv:.4f}  "
                  f"(精确解 {cfg['known_value']:.4f}, {cfg['value_label']})  "
                  f"|误差|={err:.5f}  {flag}")
        else:
            print(f"[{name}] P0 博弈价值 = {gv:.4f}  ({cfg['value_label']})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
