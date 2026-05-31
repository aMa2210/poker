"""
push_fold.py
============
ROADMAP §3 实战路径 Phase 1: 2P 短码 NLHE push/fold (heads-up).

游戏:
  - 2P heads-up, 双方等筹码 S bb (default 10).
  - SB (P0) posts 0.5, BB (P1) posts 1.
  - SB 决策: PUSH all-in 或 FOLD.
  - 若 SB push, BB 决策: CALL 或 FOLD.
  - CALL → showdown, equity-based payoff.

收益 (P0 视角):
  SB fold:                                  -0.5
  SB push, BB fold:                         +1.0
  SB push, BB call:                         (2*equity - 1) * S
其中 equity = P0 在摊牌中胜率 (按 hand class 算 all-in equity).

抽象:
  - 169 个 hand class (AA/AKs/AKo/.../22), 抹掉花色对称.
  - chance 用独立联合分布 P(h0,h1) = combos(h0)*combos(h1)/1326^2 (忽略移卡相关性).

求解器:
  游戏结构特殊 (2 个 infoset 层 × 2 action × joint chance 28561 个), 走 solver.py
  的 generic State 接口太慢. 直接写向量化 CFR+ on numpy: 每 iter ~ms, 2000 iters
  几秒收敛.

验证:
  - 公开 Nash push/fold chart 在 10bb 上: SB push ~58% 范围, BB call ~30% 范围.
  - AA 必 push 必 call, 72o 必不 push 必不 call. 这两条是 sanity floor.

两次精度实验的实测发现 (重要, 修正之前的错误归因):

  实验 1: 200 vs 1000 Monte Carlo samples
    聚合 push/call% 差异 < 1%. → 蒙特卡洛噪声不是瓶颈.

  实验 2: 独立联合分布 P(h0)P(h1) vs 精确联合分布 (含卡片移除)
    精确版 0.1 秒预算之内算出. 聚合差异:
      SB push%: ±0.0 ~ -0.8%  (基本不动)
      BB call%: +0.4 ~ +0.8%  (略放宽)
      P0 EV:    +0.01 ~ +0.02 bb  (系统性 SB 微利)
    → 独立近似的偏差小, 不是数 %, 是数 ‰.

  结论: 我们的 push/fold solver 跟公开 Nash 表的剩余微小差距 (如果有) 主要来自:
    (a) 单代表 combo 的 equity 没对 4 种花色平均 (~0.5% 量级估计).
    (b) 公开 Nash 表的版本差异 (ICM vs chip-EV, 不同 author 表也有 1-2% 差).
  之前 commit log 把"偏紧 1-3%"归因到 (1)/(2) 不全对, 实测 (1) 占大头中的小头.

跑法:
    python push_fold.py                     # 默认 10bb
    python push_fold.py --stack 15
    python push_fold.py --sweep             # stack 扫描 5-20bb
    # 首次运行 ~2.5 min 算 equity 表 (200 samples), 缓存到 equity_table_N200.pkl
"""

import sys
import os
import pickle
import time
import argparse

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass


# ===========================================================================
# 卡牌表示
# ===========================================================================
RANKS = "23456789TJQKA"       # 0=2, 12=A
SUITS = "shdc"


def card(rank, suit):
    return rank * 4 + suit


# ===========================================================================
# 169 个 hand class
# ===========================================================================
HAND_CLASS_NAMES = []
HAND_CLASS_REP = {}        # name -> (card0, card1) 代表性两张牌
HAND_CLASS_COMBOS = {}     # name -> combos 数


def _init_classes():
    for r in range(12, -1, -1):
        n = RANKS[r] + RANKS[r]
        HAND_CLASS_NAMES.append(n)
        HAND_CLASS_REP[n] = (card(r, 0), card(r, 1))
        HAND_CLASS_COMBOS[n] = 6
    for r1 in range(12, -1, -1):
        for r2 in range(r1 - 1, -1, -1):
            n = RANKS[r1] + RANKS[r2] + 's'
            HAND_CLASS_NAMES.append(n)
            HAND_CLASS_REP[n] = (card(r1, 0), card(r2, 0))
            HAND_CLASS_COMBOS[n] = 4
    for r1 in range(12, -1, -1):
        for r2 in range(r1 - 1, -1, -1):
            n = RANKS[r1] + RANKS[r2] + 'o'
            HAND_CLASS_NAMES.append(n)
            HAND_CLASS_REP[n] = (card(r1, 0), card(r2, 1))
            HAND_CLASS_COMBOS[n] = 12


_init_classes()
assert len(HAND_CLASS_NAMES) == 169, len(HAND_CLASS_NAMES)
assert sum(HAND_CLASS_COMBOS.values()) == 1326


def class_combos(name):
    """枚举一个 hand class 的所有 (card0, card1) combo (具体花色)."""
    if len(name) == 2:                                # pair
        r = RANKS.index(name[0])
        return [(card(r, s0), card(r, s1))
                for s0 in range(4) for s1 in range(s0 + 1, 4)]
    r1 = RANKS.index(name[0])
    r2 = RANKS.index(name[1])
    if name[2] == 's':                                 # suited: 同花
        return [(card(r1, s), card(r2, s)) for s in range(4)]
    # offsuit
    return [(card(r1, s1), card(r2, s2))
            for s1 in range(4) for s2 in range(4) if s1 != s2]


def compute_exact_joint_weights():
    """精确联合分布 P[i, j] = (h0=class_i, h1=class_j) 的合法 (combo0, combo1) 配对数
       / 1326 × 1225 = 1,624,350. 取代独立近似 P(h0)P(h1).

       影响最大的修正: 同 rank 的 class 对 (AA vs AA, AA vs Ax, etc.) 在真实分布里
       概率比独立模型低 (because 卡片移除限制), 现在被正确削权.
    """
    n = 169
    counts = np.zeros((n, n), dtype=np.int64)
    cached = [class_combos(h) for h in HAND_CLASS_NAMES]
    for i, c0_list in enumerate(cached):
        for j, c1_list in enumerate(cached):
            cnt = 0
            for a, b in c0_list:
                for c, d in c1_list:
                    if a != c and a != d and b != c and b != d:
                        cnt += 1
            counts[i, j] = cnt
    total = int(counts.sum())
    assert total == 1326 * 1225, f"counts sum {total} != {1326*1225}"
    return counts.astype(np.float64) / total


# ===========================================================================
# 7-card hand evaluator (纯 Python)
#   返回 int rank, 越大越强. 数字编码方案保证不同类别的牌型大小关系正确,
#   同类别内按 high-card 等次序细比.
# ===========================================================================
def evaluate_7card(cards):
    rc = [0] * 13
    sc = [0] * 4
    for c in cards:
        rc[c >> 2] += 1
        sc[c & 3] += 1

    # ---- 花色检查 ----
    flush_suit = -1
    for s in range(4):
        if sc[s] >= 5:
            flush_suit = s
            break
    flush_ranks = None
    if flush_suit >= 0:
        flush_ranks = sorted((c >> 2) for c in cards if (c & 3) == flush_suit)
        flush_ranks.reverse()

    # ---- 顺子检查 helper ----
    def straight_top(rank_list):
        # rank_list: 已排序 (任意顺序), 内可有重复
        seen = sorted(set(rank_list), reverse=True)
        if 12 in seen:
            seen.append(-1)        # 处理 A-5-4-3-2 wheel
        for i in range(len(seen) - 4):
            if seen[i] - seen[i + 4] == 4:
                return seen[i]
        return -1

    # Straight flush
    if flush_ranks is not None:
        sft = straight_top(flush_ranks)
        if sft >= 0:
            return 9 * 10 ** 8 + sft

    # rank 多重计数, 降序排列 (count 倒序, rank 倒序)
    sorted_rc = sorted(((rc[r], r) for r in range(13) if rc[r] > 0),
                       key=lambda x: (-x[0], -x[1]))

    # Quads
    if sorted_rc[0][0] == 4:
        quad = sorted_rc[0][1]
        kicker = max(r for c, r in sorted_rc[1:])
        return 8 * 10 ** 8 + quad * 100 + kicker

    # Full house
    if sorted_rc[0][0] == 3 and len(sorted_rc) > 1 and sorted_rc[1][0] >= 2:
        return 7 * 10 ** 8 + sorted_rc[0][1] * 100 + sorted_rc[1][1]

    # Flush
    if flush_ranks is not None:
        t5 = flush_ranks[:5]
        return 6 * 10 ** 8 + t5[0] * 15**4 + t5[1] * 15**3 + t5[2] * 15**2 + t5[3] * 15 + t5[4]

    # Straight
    ranks_list = [c >> 2 for c in cards]
    sttop = straight_top(ranks_list)
    if sttop >= 0:
        return 5 * 10 ** 8 + sttop

    # Trips
    if sorted_rc[0][0] == 3:
        trip = sorted_rc[0][1]
        kickers = sorted((r for c, r in sorted_rc if r != trip), reverse=True)[:2]
        return 4 * 10 ** 8 + trip * 10000 + kickers[0] * 100 + kickers[1]

    # Two pair
    if sorted_rc[0][0] == 2 and len(sorted_rc) > 1 and sorted_rc[1][0] == 2:
        p1, p2 = sorted_rc[0][1], sorted_rc[1][1]
        kicker = max(r for c, r in sorted_rc[2:])
        return 3 * 10 ** 8 + p1 * 10000 + p2 * 100 + kicker

    # Pair
    if sorted_rc[0][0] == 2:
        p = sorted_rc[0][1]
        kickers = sorted((r for c, r in sorted_rc if r != p), reverse=True)[:3]
        return 2 * 10 ** 8 + p * 10**6 + kickers[0] * 10**4 + kickers[1] * 10**2 + kickers[2]

    # High card
    t5 = sorted(set(ranks_list), reverse=True)[:5]
    return 1 * 10 ** 8 + t5[0] * 15**4 + t5[1] * 15**3 + t5[2] * 15**2 + t5[3] * 15 + t5[4]


# ===========================================================================
# Equity table 计算
# ===========================================================================
def _resolve_reps(h0, h1):
    """给 (h0, h1) 找一对不冲突的代表牌. 返回 (cards0, cards1) 或 None."""
    cards0 = list(HAND_CLASS_REP[h0])
    used = set(cards0)
    # h1 是 pair?
    if len(h1) == 2:
        r = RANKS.index(h1[0])
        avail = [s for s in range(4) if card(r, s) not in used]
        if len(avail) >= 2:
            return cards0, [card(r, avail[0]), card(r, avail[1])]
        return None
    r1 = RANKS.index(h1[0])
    r2 = RANKS.index(h1[1])
    if h1[2] == 's':                            # suited: 同花
        for s in range(4):
            if card(r1, s) not in used and card(r2, s) not in used:
                return cards0, [card(r1, s), card(r2, s)]
        return None
    # offsuit
    for s1 in range(4):
        if card(r1, s1) in used:
            continue
        for s2 in range(4):
            if s2 == s1 or card(r2, s2) in used:
                continue
            return cards0, [card(r1, s1), card(r2, s2)]
    return None


def _equity_one_pair(cards0, cards1, n_samples, rng):
    used = set(cards0) | set(cards1)
    deck = np.array([c for c in range(52) if c not in used])
    wins = 0.0
    for _ in range(n_samples):
        board = rng.choice(deck, size=5, replace=False)
        v0 = evaluate_7card(list(cards0) + list(board))
        v1 = evaluate_7card(list(cards1) + list(board))
        if v0 > v1:
            wins += 1.0
        elif v0 == v1:
            wins += 0.5
    return wins / n_samples


def compute_equity_table(n_samples=200, cache_file=None):
    if cache_file is None:
        cache_file = f"equity_table_N{n_samples}.pkl"
    if os.path.exists(cache_file):
        print(f"  loading cached equity table: {cache_file}")
        with open(cache_file, 'rb') as f:
            return pickle.load(f)

    print(f"  computing equity table: 169 × 169 entries, "
          f"Monte Carlo {n_samples} boards each ...")
    t0 = time.time()
    rng = np.random.default_rng(0)
    equity = {}
    for i, h0 in enumerate(HAND_CLASS_NAMES):
        for h1 in HAND_CLASS_NAMES:
            reps = _resolve_reps(h0, h1)
            if reps is None:
                continue
            equity[(h0, h1)] = _equity_one_pair(reps[0], reps[1], n_samples, rng)
        if (i + 1) % 10 == 0 or i + 1 == 169:
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (169 - i - 1)
            print(f"    h0 {i+1:>3}/169  done {len(equity):>5}  "
                  f"elapsed {elapsed:5.0f}s  eta {eta:5.0f}s")
    print(f"  done: {len(equity)} entries, wall {time.time()-t0:.0f}s")
    with open(cache_file, 'wb') as f:
        pickle.dump(equity, f)
    return equity


# ===========================================================================
# 向量化 CFR+ for push/fold
# ===========================================================================
def solve_push_fold(equity_table, stack_bb, iterations=2000, joint_weights=None):
    """返回 (avg_SB, avg_BB), 都是 (169, 2) 数组:
       avg_SB[i, 0] = SB 拿 hand class i 时的 push 概率
       avg_BB[i, 0] = BB 拿 hand class i 时面对 push 的 call 概率

       joint_weights:
         None -> 独立近似 P(h0, h1) = P(h0) * P(h1) (忽略卡片移除).
         给定 (169, 169) 矩阵 -> 用作精确联合分布. 见 compute_exact_joint_weights().
    """
    n = 169
    classes = HAND_CLASS_NAMES
    S = float(stack_bb)

    if joint_weights is None:
        # 独立联合分布 P(h0, h1) = P(h0) * P(h1) - 忽略卡片移除
        combos = np.array([HAND_CLASS_COMBOS[h] for h in classes], dtype=np.float64)
        p_marg = combos / 1326.0
        P = np.outer(p_marg, p_marg)            # (169, 169)
    else:
        P = joint_weights

    # equity 矩阵 (h0, h1) → P0 胜率
    E = np.full((n, n), 0.5)
    for i, h0 in enumerate(classes):
        for j, h1 in enumerate(classes):
            if (h0, h1) in equity_table:
                E[i, j] = equity_table[(h0, h1)]

    P_h0 = P.sum(axis=1)                        # 应等于 p_marg

    # CFR+ 状态
    regret_SB = np.zeros((n, 2))                # [push, fold]
    regret_BB = np.zeros((n, 2))                # [call, fold]
    s_sum_SB = np.zeros((n, 2))
    s_sum_BB = np.zeros((n, 2))

    def rm(regrets):
        pos = np.maximum(regrets, 0.0)
        sums = pos.sum(axis=1, keepdims=True)
        out = np.where(sums > 0, pos / np.maximum(sums, 1e-300),
                       np.full_like(pos, 0.5))
        return out

    for t in range(1, iterations + 1):
        s_SB = rm(regret_SB)
        s_BB = rm(regret_BB)
        # CFR+ 线性加权累加平均策略
        s_sum_SB += t * s_SB
        s_sum_BB += t * s_BB

        push_p = s_SB[:, 0]                     # (n,) SB push 概率
        call_p = s_BB[:, 0]                     # (n,) BB call 概率

        # ---- SB 遗憾更新 ----
        # u_SB(push | h0, h1) = (1-call_p[h1])*1 + call_p[h1]*(2*E[h0,h1]-1)*S
        # u_SB(fold | h0, h1) = -0.5
        push_payoff_per = (1 - call_p[None, :]) * 1.0 \
                          + call_p[None, :] * (2 * E - 1) * S      # (h0, h1)
        cfv_SB_push = (P * push_payoff_per).sum(axis=1)             # (n,)
        cfv_SB_fold = P_h0 * (-0.5)                                  # (n,)
        node_util_SB = push_p * cfv_SB_push + (1 - push_p) * cfv_SB_fold
        regret_SB[:, 0] += cfv_SB_push - node_util_SB
        regret_SB[:, 1] += cfv_SB_fold - node_util_SB
        regret_SB = np.maximum(regret_SB, 0.0)                       # RM+

        # ---- BB 遗憾更新 ----
        # u_BB(call | h0, h1) = -(2*E[h0,h1]-1)*S = (1-2*E[h0,h1])*S
        # u_BB(fold | h0, h1) = -1
        # cfv 按 h0 求和, 用 P(h0,h1)*push_p[h0] 加权 (cf-reach for BB = P × σ_SB push)
        weighted_push = P * push_p[:, None]                          # (h0, h1)
        cfv_BB_call = (weighted_push * (1 - 2 * E) * S).sum(axis=0)  # (n,) over h0
        cfv_BB_fold = (weighted_push * (-1.0)).sum(axis=0)           # (n,)
        node_util_BB = call_p * cfv_BB_call + (1 - call_p) * cfv_BB_fold
        regret_BB[:, 0] += cfv_BB_call - node_util_BB
        regret_BB[:, 1] += cfv_BB_fold - node_util_BB
        regret_BB = np.maximum(regret_BB, 0.0)

    avg_SB = s_sum_SB / np.maximum(s_sum_SB.sum(axis=1, keepdims=True), 1e-300)
    avg_BB = s_sum_BB / np.maximum(s_sum_BB.sum(axis=1, keepdims=True), 1e-300)
    return avg_SB, avg_BB


# ===========================================================================
# 评估: 全游戏 P0 期望价值 + exploitability
# ===========================================================================
def evaluate_strategies(avg_SB, avg_BB, E, P, stack_bb):
    """算 P0 期望价值, 以及 σ 在精确 BR 下的 exploitability."""
    S = float(stack_bb)
    push_p = avg_SB[:, 0]
    call_p = avg_BB[:, 0]

    # P0 价值 = sum_{h0,h1} P(h0,h1) * u_SB(h0,h1)
    push_payoff = (1 - call_p[None, :]) * 1.0 \
                  + call_p[None, :] * (2 * E - 1) * S
    u_SB = push_p[:, None] * push_payoff + (1 - push_p[:, None]) * (-0.5)
    p0_value = float((P * u_SB).sum())

    # BR(P1) value: P1 在每个 h1 上挑 max(call, fold) 期望
    # cfv(BB, h1, call) per occurrence: 按 P(h0|h1) * push_p[h0] 加权
    # 简化: 直接算 BR 收益和
    cfv_call_per_h1 = ((P * push_p[:, None]) * (1 - 2 * E) * S).sum(axis=0)
    cfv_fold_per_h1 = ((P * push_p[:, None]) * (-1.0)).sum(axis=0)
    # P1 在 face push 时的最优值; 不 face push (= SB fold) 时 P1 收 +0.5
    # BR P1 value 整体 = sum_h0 (1-push_p[h0]) * P(h0) * 0.5 + max(cfv_call, cfv_fold) sum
    br_p1_value = float(((1 - push_p) * p_marg_from_P(P)).sum() * 0.5
                        + np.maximum(cfv_call_per_h1, cfv_fold_per_h1).sum())

    # BR(P0) value: P0 每个 h0 挑 max(push, fold)
    cfv_push_per_h0 = (P * push_payoff).sum(axis=1)
    cfv_fold_per_h0 = P_h0_from_P(P) * (-0.5)
    br_p0_value = float(np.maximum(cfv_push_per_h0, cfv_fold_per_h0).sum())

    # exploitability = ((BR(P0) - p0_value) + (BR(P1) - (-p0_value))) / 2
    expl = ((br_p0_value - p0_value) + (br_p1_value - (-p0_value))) / 2.0
    return p0_value, expl


def p_marg_from_P(P):
    return P.sum(axis=1)


def P_h0_from_P(P):
    return P.sum(axis=1)


# ===========================================================================
# 扩展实验: stack 扫描——看 Nash push / call 范围随筹码深度的变化
# ===========================================================================
def run_sweep(eq, stacks, iters=2000):
    """对一组 stack size 各跑一次 CFR+, 同时用【独立近似】和【精确联合分布】对比."""
    n = 169
    combos = np.array([HAND_CLASS_COMBOS[h] for h in HAND_CLASS_NAMES], dtype=np.float64)
    P_indep = np.outer(combos / 1326.0, combos / 1326.0)
    print(f"\n  precomputing exact joint weights ...")
    t0 = time.time()
    P_exact = compute_exact_joint_weights()
    print(f"    done in {time.time()-t0:.1f}s")

    E = np.full((n, n), 0.5)
    for i, h0 in enumerate(HAND_CLASS_NAMES):
        for j, h1 in enumerate(HAND_CLASS_NAMES):
            if (h0, h1) in eq:
                E[i, j] = eq[(h0, h1)]

    print(f"\n=== Stack 扫描 ({len(stacks)} 个筹码深度, CFR+ {iters} iter, 两种联合分布对比) ===\n")
    print(f"  {'stack':>6}  "
          f"{'indep SB%':>10}{'exact SB%':>10}{'ΔSB':>7}  "
          f"{'indep BB%':>10}{'exact BB%':>10}{'ΔBB':>7}  "
          f"{'indep EV':>10}{'exact EV':>10}")
    print("  " + "-" * 100)

    strategies = []
    for s in stacks:
        avg_SB_i, avg_BB_i = solve_push_fold(eq, s, iters)
        avg_SB_e, avg_BB_e = solve_push_fold(eq, s, iters, joint_weights=P_exact)
        sb_i = float((avg_SB_i[:, 0] * combos).sum() / 1326 * 100)
        sb_e = float((avg_SB_e[:, 0] * combos).sum() / 1326 * 100)
        bb_i = float((avg_BB_i[:, 0] * combos).sum() / 1326 * 100)
        bb_e = float((avg_BB_e[:, 0] * combos).sum() / 1326 * 100)
        ev_i, _ = evaluate_strategies(avg_SB_i, avg_BB_i, E, P_indep, s)
        ev_e, _ = evaluate_strategies(avg_SB_e, avg_BB_e, E, P_exact, s)
        print(f"  {s:>6.1f}  "
              f"{sb_i:>10.1f}{sb_e:>10.1f}{sb_e-sb_i:>+7.1f}  "
              f"{bb_i:>10.1f}{bb_e:>10.1f}{bb_e-bb_i:>+7.1f}  "
              f"{ev_i:>+10.4f}{ev_e:>+10.4f}")
        # exact 版本用于后续 hand-level chart
        strategies.append((s, avg_SB_e, avg_BB_e))

    # 关键边界手牌的频率随 stack 变化
    n2i = {h: i for i, h in enumerate(HAND_CLASS_NAMES)}

    sb_marginal = ['AA', 'TT', '66', '22',
                   'AKo', 'A8o', 'A5o', 'A2o',
                   'KQs', 'KJo', 'K9o', 'K5o',
                   'QJo', 'Q9o', 'T9s', '76s', 'J5o', '54s']
    bb_marginal = ['AA', 'JJ', '88', '55', '22',
                   'AKo', 'AJo', 'A8o', 'A5o', 'A2o', 'A2s',
                   'KQo', 'KJo', 'K9o',
                   'QJs', 'QJo', 'JTs', 'T9s']

    print(f"\n  SB push 频率 (1.00=必 push, 0.00=必 fold):")
    print(f"  {'hand':<6}  " + "".join(f"{s:>8.1f}" for s in stacks))
    for h in sb_marginal:
        i = n2i[h]
        vals = "".join(f"{st[1][i, 0]:>8.2f}" for st in strategies)
        print(f"  {h:<6}  {vals}")

    print(f"\n  BB call 频率 (面对 push, 1.00=必 call, 0.00=必 fold):")
    print(f"  {'hand':<6}  " + "".join(f"{s:>8.1f}" for s in stacks))
    for h in bb_marginal:
        i = n2i[h]
        vals = "".join(f"{st[2][i, 0]:>8.2f}" for st in strategies)
        print(f"  {h:<6}  {vals}")

    # 趋势解读
    sb_pcts = [float((avg_SB[:, 0] * combos).sum() / 1326 * 100)
               for _, avg_SB, _ in strategies]
    bb_pcts = [float((avg_BB[:, 0] * combos).sum() / 1326 * 100)
               for _, _, avg_BB in strategies]

    print(f"\n  趋势:")
    print(f"    SB push% 随 stack 变化: {stacks[0]}bb→{sb_pcts[0]:.0f}%  "
          f"...  {stacks[-1]}bb→{sb_pcts[-1]:.0f}%   "
          f"(stack 越深 SB 越紧)")
    print(f"    BB call% 随 stack 变化: {stacks[0]}bb→{bb_pcts[0]:.0f}%  "
          f"...  {stacks[-1]}bb→{bb_pcts[-1]:.0f}%   "
          f"(stack 越深 BB 越紧)")
    print(f"    这符合直觉: 短码下'反正都得 all-in', 双方倾向于宽; "
          f"深码下 push/fold 不再是最优博弈形式, 实战会改用小注 raise.")


# ===========================================================================
# 13×13 chart 打印
# ===========================================================================
def print_chart(strategy, action_idx, title):
    """strategy: (169, 2). 打印 13x13 push/call chart."""
    name_to_idx = {h: i for i, h in enumerate(HAND_CLASS_NAMES)}
    print(f"\n{title}")
    # 列头 (高位 rank)
    print("       " + "  ".join(f"{RANKS[r]:>2}" for r in range(12, -1, -1)))
    for r1 in range(12, -1, -1):                # 行: 高位
        row = f"   {RANKS[r1]:>2}: "
        for r2 in range(12, -1, -1):            # 列: 低位
            if r1 == r2:
                name = RANKS[r1] * 2
            elif r1 > r2:                       # 行 rank > 列 rank: suited
                name = RANKS[r1] + RANKS[r2] + 's'
            else:                                # 行 rank < 列 rank: offsuit
                name = RANKS[r2] + RANKS[r1] + 'o'
            idx = name_to_idx[name]
            p = strategy[idx, action_idx]
            if p >= 0.95:
                ch = '##'
            elif p >= 0.5:
                ch = '::'
            elif p >= 0.1:
                ch = '..'
            else:
                ch = '  '
            row += ch + '  '
        print(row)
    print(f"   图例: ##≥95%  ::≥50%  ..≥10%  (空白)<10%")


# ===========================================================================
# Main
# ===========================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stack', type=float, default=10.0,
                        help='effective stack (bb)')
    parser.add_argument('--iters', type=int, default=2000)
    parser.add_argument('--samples', type=int, default=200,
                        help='Monte Carlo boards per (h0, h1) equity')
    parser.add_argument('--sweep', action='store_true',
                        help='扫描多个 stack size, 输出对比表 (跳过 chart)')
    args = parser.parse_args()

    print(f"=== Phase 1: HU NLHE push/fold  S={args.stack}bb  CFR+ {args.iters} iters ===\n")

    # 1. equity table
    print("[1/3] equity table")
    eq = compute_equity_table(n_samples=args.samples)
    print(f"  {len(eq)} entries\n")

    if args.sweep:
        run_sweep(eq, stacks=[5.0, 7.5, 10.0, 12.5, 15.0, 20.0], iters=args.iters)
        return

    # spot checks
    print("  sanity 检查 (P0 胜率):")
    for h0, h1 in [('AA', '72o'), ('AA', 'KK'), ('AKs', 'QQ'),
                    ('72o', 'AA'), ('AKs', 'AKo')]:
        e = eq.get((h0, h1))
        print(f"    {h0:>4} vs {h1:>4}: {e:.3f}" if e is not None
              else f"    {h0:>4} vs {h1:>4}: (impossible)")

    # 2. solve
    print(f"\n[2/3] CFR+ solve ({args.iters} iters)")
    t0 = time.time()
    avg_SB, avg_BB = solve_push_fold(eq, args.stack, args.iters)
    print(f"  wall {time.time()-t0:.2f}s")

    # 3. evaluate
    combos = np.array([HAND_CLASS_COMBOS[h] for h in HAND_CLASS_NAMES], dtype=np.float64)
    p_marg = combos / 1326.0
    P = np.outer(p_marg, p_marg)
    E = np.full((169, 169), 0.5)
    for i, h0 in enumerate(HAND_CLASS_NAMES):
        for j, h1 in enumerate(HAND_CLASS_NAMES):
            if (h0, h1) in eq:
                E[i, j] = eq[(h0, h1)]
    p0_val, expl = evaluate_strategies(avg_SB, avg_BB, E, P, args.stack)
    print(f"\n[3/3] 结果\n  P0 (SB) 期望价值 = {p0_val:+.4f} bb")
    print(f"  exploitability    = {expl:.4f} bb")

    # 4. 打印 chart
    print_chart(avg_SB, 0, f"SB push range ({args.stack}bb)")
    print_chart(avg_BB, 0, f"BB call range ({args.stack}bb, 面对 push)")

    # 5. 范围占比
    sb_push_pct = float((avg_SB[:, 0] * combos).sum() / 1326 * 100)
    bb_call_pct = float((avg_BB[:, 0] * combos).sum() / 1326 * 100)
    print(f"\nSB push 范围: {sb_push_pct:.1f}% of all hands")
    print(f"BB call 范围: {bb_call_pct:.1f}% of all hands")

    # 6. sanity floor 验证
    name_to_idx = {h: i for i, h in enumerate(HAND_CLASS_NAMES)}
    aa_push = avg_SB[name_to_idx['AA'], 0]
    aa_call = avg_BB[name_to_idx['AA'], 0]
    h72o_push = avg_SB[name_to_idx['72o'], 0]
    h72o_call = avg_BB[name_to_idx['72o'], 0]
    print(f"\nSanity:")
    print(f"  AA  push={aa_push:.3f}  call={aa_call:.3f}  (期望 ≈ 1.000)")
    print(f"  72o push={h72o_push:.3f}  call={h72o_call:.3f}  (期望 ≈ 0.000)")


if __name__ == '__main__':
    main()
