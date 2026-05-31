"""
subgame.py
==========
ROADMAP 阶梯 6: subgame re-solving on Leduc (Phase A unsafe + Phase B safe gadget)。

核心问题（ROADMAP §0）：不完美信息下不能孤立解子博弈——子博弈的值取决于双方
"带着什么 range 走进来"，而 range 是【整棵树】策略的函数。

Phase A（unsafe re-solving）：
  1) 离线：CFR+ 解全 Leduc → blueprint σ_bp。
  2) 实时（每个 round-2 入口 h_pub = (r1 history, public card)）：
     a. Belief 传播：用 σ_bp 算双方私牌的联合后验
        P(c0,c1 | h_pub) ∝ P(c0,c1) · P(public | c0,c1) · Π σ_bp(I_i)[a_i]。
     b. 构造 subgame：根 chance 按 belief 采样 (c0, c1)，子节点接普通 LeducState。
     c. 在 subgame 上跑 CFR+ → σ_re。
  3) 拼接 σ_spliced = σ_bp ∪ σ_re，在全 Leduc 上算 expl。
  → 实测：Δexpl 可能为正（unsafe 暴露 BR 剥削）也可能为负。没保证。

Phase B（safe re-solving with max-margin gadget, Burch & Bowling 2014）：
  装"gadget"约束再解，保证 Δexpl ≤ 0：
  - gadget 在 opp 玩家头上：opp 在每个 (c_opp, h_pub) 起点上多一个 "leave" 选项，
    leave terminal payoff = v_bp_cf(opp, c_opp, h_pub) / P(c_opp | h_pub)。
    Nash 平衡里 opp 会选 enter ⟺ σ_re_player 给 opp 的 BR 值 ≥ blueprint 保底，
    所以 σ_re_player 不能让 opp 的 BR 值超过 blueprint——这就是安全保证。
  - 每个子博弈跑两遍 gadget（一遍 opp=P0, 一遍 opp=P1），每遍只拼【非 gadget 玩家】
    的 round-2 infoset，两边都安全。

跑法：
    python subgame.py        # 跑两个 phase, 对比 expl
"""
import sys
import time

import numpy as np

from games import LeducState, leduc_root
from solver import train, best_response_value, profile_value

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass


# ===========================================================================
# Round-1 自然结束的所有 history（没有 fold；如果有 fold 则博弈早终结，不存在 round 2）
# ===========================================================================
ROUND1_ENDED_HISTORIES = ("cc", "rc", "crc", "rrc", "crrc")


# ===========================================================================
# Belief 传播
# ===========================================================================
def round1_action_prob(sigma_bp, c0, c1, r1):
    """走 r1 的每一步，累乘 σ_bp 在【实际行动者】的 infoset 上对该 action 的概率。
       返回 P(r1 行动序列 | (c0,c1), σ_bp)。任一步概率 0 则整体 0。
    """
    prob = 1.0
    prefix = ""
    for i, action in enumerate(r1):
        player = i % 2
        priv_rank = c0 if player == 0 else c1
        priv = LeducState.RANK_NAMES[priv_rank]
        key = f"{priv}|?|{prefix}/"
        legal = LeducState._legal_round_actions(prefix)
        strat = sigma_bp.get(key)
        if strat is None or action not in legal:
            return 0.0
        prob *= strat[legal.index(action)]
        if prob == 0.0:
            return 0.0
        prefix += action
    return prob


def compute_beliefs(sigma_bp, r1, public_card):
    """返回 {(c0,c1): 后验概率}，归一化。

    P(c0,c1 | h_pub, σ_bp) ∝ P(c0,c1) · P(public | c0,c1) · P(r1 | (c0,c1), σ_bp)

    任一项 0 → 该 (c0,c1) 不出现在 belief 里。
    若总和 0 → subgame 在 σ_bp 下不可达，返回空 dict。
    """
    raw = {}
    total = 0.0
    for c0 in range(3):
        for c1 in range(3):
            # 私牌联合先验（与 LeducState.chance_outcomes 一致）
            n0 = 2
            n1 = 2 - (1 if c0 == c1 else 0)
            prior = n0 * n1 / 30.0
            if prior == 0:
                continue
            # P(public | c0, c1)：剩余 4 张牌里有几张是 public_card
            counts = [2, 2, 2]
            counts[c0] -= 1
            counts[c1] -= 1
            if counts[public_card] <= 0:
                continue
            pub_prob = counts[public_card] / 4.0
            # P(r1 | (c0, c1), σ_bp)
            r1_prob = round1_action_prob(sigma_bp, c0, c1, r1)
            joint = prior * pub_prob * r1_prob
            if joint > 0:
                raw[(c0, c1)] = joint
                total += joint
    if total == 0.0:
        return {}
    return {k: v / total for k, v in raw.items()}


# ===========================================================================
# SubgameRoot: 实现 State 接口的特殊 chance 节点，作为 subgame CFR 的根
# ===========================================================================
class SubgameRoot:
    """根 chance 节点：按 belief 采样 (c0, c1)，子节点是普通 LeducState round-2 状态。"""
    NUM_PLAYERS = 2
    __slots__ = ('beliefs_list', 'r1', 'pub')

    def __init__(self, beliefs, r1, public_card):
        self.beliefs_list = list(beliefs.items())   # [((c0,c1), prob), ...]
        self.r1 = r1
        self.pub = public_card

    def is_terminal(self):
        return False

    def is_chance(self):
        return True

    def chance_outcomes(self):
        return self.beliefs_list

    def child(self, action):
        # action = (c0, c1) 元组
        return LeducState(private=action, public=self.pub,
                          round1=self.r1, round2="")

    def depth(self):
        return 0

    # 以下几个 chance 根节点不会被调用，但接口要求实现
    def current_player(self):
        raise RuntimeError("chance node")

    def legal_actions(self):
        raise RuntimeError("chance node")

    def information_state(self, player):
        raise RuntimeError("chance node")

    def returns(self):
        raise RuntimeError("not terminal")


# ===========================================================================
# Phase B: max-margin gadget
# ===========================================================================

def compute_entry_cfvs(player, sigma_bp, root_factory=leduc_root):
    """对每个 round-2 入口 (c, r1, public_card)，算 player 的【反事实 BR 价值】
       v_bp_cf 与对应的 pi_{-player} 反事实到达概率。

       u_leave 该用 v_bp_cf / pi_{-opp}（不是 / marginal_belief, 那会多吃一个
       σ_bp_opp 的因子）, 所以两个值都返回, gadget 自己 / 一下。

       Step 1: 收集 player 的所有 BR 信息集 + 每个一致状态的 cf_reach。
       Step 2: 自底向上挑 BR 动作 (depth 降序)。
       Step 3: 再走一遍树, 在 round-2 入口同时累加 cf_reach·ev 与 cf_reach。
    """
    def get_strat(state, p, legal):
        return sigma_bp.get(state.information_state(p),
                            np.full(len(legal), 1.0 / len(legal)))

    # Step 1
    br_infosets = {}

    def collect(state, cf_reach):
        if state.is_terminal():
            return
        if state.is_chance():
            for a, p in state.chance_outcomes():
                collect(state.child(a), cf_reach * p)
            return
        pl = state.current_player()
        legal = state.legal_actions()
        if pl == player:
            key = state.information_state(player)
            br_infosets.setdefault(key, []).append((state, cf_reach))
            for a in legal:
                collect(state.child(a), cf_reach)
        else:
            strat = get_strat(state, pl, legal)
            for i, a in enumerate(legal):
                collect(state.child(a), cf_reach * strat[i])

    collect(root_factory(), 1.0)

    # Step 2
    policy = {}

    def ev(state):
        if state.is_terminal():
            return state.returns()[player]
        if state.is_chance():
            return sum(p * ev(state.child(a)) for a, p in state.chance_outcomes())
        pl = state.current_player()
        legal = state.legal_actions()
        if pl == player:
            a = policy[state.information_state(player)]
            return ev(state.child(a))
        strat = get_strat(state, pl, legal)
        return sum(strat[i] * ev(state.child(a)) for i, a in enumerate(legal))

    for key in sorted(br_infosets, key=lambda k: -br_infosets[k][0][0].depth()):
        states = br_infosets[key]
        legal = states[0][0].legal_actions()
        best_a, best_v = legal[0], None
        for a in legal:
            cfv = sum(cf * ev(st.child(a)) for st, cf in states)
            if best_v is None or cfv > best_v:
                best_v, best_a = cfv, a
        policy[key] = best_a

    # Step 3: round-2 入口状态累加 cf_reach·ev 与 cf_reach。
    entry_cfv = {}
    entry_cf_reach = {}

    def walk(state, cf_reach):
        if state.is_terminal():
            return
        if (isinstance(state, LeducState)
                and state.public is not None and state.round2 == ""):
            c0, c1 = state.private
            c = c1 if player == 1 else c0
            key = (c, state.round1, state.public)
            entry_cfv[key] = entry_cfv.get(key, 0.0) + cf_reach * ev(state)
            entry_cf_reach[key] = entry_cf_reach.get(key, 0.0) + cf_reach
            return
        if state.is_chance():
            for a, p in state.chance_outcomes():
                walk(state.child(a), cf_reach * p)
            return
        pl = state.current_player()
        legal = state.legal_actions()
        if pl == player:
            for a in legal:
                walk(state.child(a), cf_reach)
        else:
            strat = get_strat(state, pl, legal)
            for i, a in enumerate(legal):
                walk(state.child(a), cf_reach * strat[i])

    walk(root_factory(), 1.0)
    return entry_cfv, entry_cf_reach


class GadgetRoot:
    """gadget subgame 根: chance 节点, 按 marginal P(c_opp | h_pub) 采样。"""
    NUM_PLAYERS = 2
    __slots__ = ('opp', 'beliefs', 'r1', 'pub', 'entry_cfvs', 'entry_cf_reach', 'marg')

    def __init__(self, opp, beliefs, r1, public_card, entry_cfvs, entry_cf_reach):
        self.opp = opp
        self.beliefs = beliefs
        self.r1 = r1
        self.pub = public_card
        self.entry_cfvs = entry_cfvs
        self.entry_cf_reach = entry_cf_reach
        marg = {}
        for (c0, c1), p in beliefs.items():
            c_opp = c1 if opp == 1 else c0
            marg[c_opp] = marg.get(c_opp, 0.0) + p
        self.marg = marg

    def is_terminal(self):
        return False

    def is_chance(self):
        return True

    def chance_outcomes(self):
        return [(c, p) for c, p in self.marg.items()]

    def child(self, c_opp):
        return GadgetDecision(self.opp, c_opp, self.beliefs, self.marg,
                              self.r1, self.pub, self.entry_cfvs, self.entry_cf_reach)

    def depth(self):
        return 0

    def current_player(self):
        raise RuntimeError("chance")

    def legal_actions(self):
        raise RuntimeError("chance")

    def information_state(self, p):
        raise RuntimeError("chance")

    def returns(self):
        raise RuntimeError("not terminal")


class GadgetDecision:
    """opp 在 (c_opp, h_pub) 上的 enter/leave 决策。infoset key 用 "GADGET|..." 防冲突。"""
    NUM_PLAYERS = 2
    __slots__ = ('opp', 'c_opp', 'beliefs', 'marg', 'r1', 'pub', 'entry_cfvs', 'entry_cf_reach')

    def __init__(self, opp, c_opp, beliefs, marg, r1, pub, entry_cfvs, entry_cf_reach):
        self.opp = opp
        self.c_opp = c_opp
        self.beliefs = beliefs
        self.marg = marg
        self.r1 = r1
        self.pub = pub
        self.entry_cfvs = entry_cfvs
        self.entry_cf_reach = entry_cf_reach

    def is_terminal(self):
        return False

    def is_chance(self):
        return False

    def current_player(self):
        return self.opp

    def legal_actions(self):
        return ('enter', 'leave')

    def information_state(self, p):
        priv = LeducState.RANK_NAMES[self.c_opp]
        pubn = LeducState.RANK_NAMES[self.pub]
        return f"GADGET|{priv}|{self.r1}|{pubn}|opp={self.opp}"

    def child(self, action):
        if action == 'leave':
            return GadgetLeave(self.opp, self.c_opp, self.r1, self.pub,
                               self.entry_cfvs, self.entry_cf_reach)
        return GadgetEnter(self.opp, self.c_opp, self.beliefs, self.marg,
                           self.r1, self.pub)

    def depth(self):
        return 0

    def chance_outcomes(self):
        raise RuntimeError("decision")

    def returns(self):
        raise RuntimeError("not terminal")


class GadgetLeave:
    """leave 终结: opp 拿到 v_bp_cf / pi_{-opp} = σ_bp 后验条件下 opp 的 BR 期望 EV。
       注意分母用 pi_{-opp} (entry_cf_reach), NOT marginal belief——后者会多吃一个 σ_bp_opp 因子。
    """
    NUM_PLAYERS = 2
    __slots__ = ('_returns',)

    def __init__(self, opp, c_opp, r1, pub, entry_cfvs, entry_cf_reach):
        cfv = entry_cfvs.get((c_opp, r1, pub), 0.0)
        cf_reach = entry_cf_reach.get((c_opp, r1, pub), 0.0)
        u_opp = cfv / cf_reach if cf_reach > 0 else 0.0
        # 零和: 另一方 = -u_opp
        self._returns = [u_opp, -u_opp] if opp == 0 else [-u_opp, u_opp]

    def is_terminal(self):
        return True

    def returns(self):
        return self._returns

    def is_chance(self):
        return False

    def depth(self):
        return 1

    def current_player(self):
        raise RuntimeError("terminal")

    def legal_actions(self):
        raise RuntimeError("terminal")

    def chance_outcomes(self):
        raise RuntimeError("terminal")

    def child(self, a):
        raise RuntimeError("terminal")

    def information_state(self, p):
        raise RuntimeError("terminal")


class GadgetEnter:
    """enter 后的 chance: 按 P(c_other | c_opp, h_pub) 条件采样, 子节点接 LeducState."""
    NUM_PLAYERS = 2
    __slots__ = ('opp', 'c_opp', 'r1', 'pub', 'cond')

    def __init__(self, opp, c_opp, beliefs, marg, r1, pub):
        self.opp = opp
        self.c_opp = c_opp
        self.r1 = r1
        self.pub = pub
        m = marg[c_opp]
        cond = []
        for (c0, c1), p in beliefs.items():
            this_c_opp = c1 if opp == 1 else c0
            if this_c_opp == c_opp:
                c_other = c0 if opp == 1 else c1
                cond.append((c_other, p / m if m > 0 else 0.0))
        self.cond = cond

    def is_terminal(self):
        return False

    def is_chance(self):
        return True

    def chance_outcomes(self):
        return self.cond

    def child(self, c_other):
        if self.opp == 1:
            return LeducState(private=(c_other, self.c_opp),
                              public=self.pub, round1=self.r1, round2="")
        return LeducState(private=(self.c_opp, c_other),
                          public=self.pub, round1=self.r1, round2="")

    def depth(self):
        return 1

    def current_player(self):
        raise RuntimeError("chance")

    def legal_actions(self):
        raise RuntimeError("chance")

    def information_state(self, p):
        raise RuntimeError("chance")

    def returns(self):
        raise RuntimeError("not terminal")


def leduc_round2_player(key):
    """给定 Leduc round-2 infoset key (格式 "X|Y|r1/r2"), 返回该 infoset 所属玩家。
       注意 round 2 永远从 P0 开始, 所以只看 r2 长度的奇偶——与 r1 长度无关。"""
    _, _, hist = key.split("|", 2)
    _, r2 = hist.split("/", 1)
    return len(r2) % 2


# ===========================================================================
# Phase A & B 实验主流程
# ===========================================================================
def _solve_with_gadget(sigma_bp, re_iters, entry_cfv_p0, entry_cfr_p0,
                       entry_cfv_p1, entry_cfr_p1):
    """跑全 15 个子博弈, 每个跑两遍 gadget, 拼出 sigma_safe。返回 sigma_safe 与总耗时。"""
    sigma_safe = dict(sigma_bp)
    t_total = 0.0
    for r1 in ROUND1_ENDED_HISTORIES:
        for pub in range(3):
            beliefs = compute_beliefs(sigma_bp, r1, pub)
            if not beliefs:
                continue
            for opp, cfv, cfr, splice_player in [
                    (1, entry_cfv_p1, entry_cfr_p1, 0),
                    (0, entry_cfv_p0, entry_cfr_p0, 1)]:
                def fac(o=opp, b=beliefs, r=r1, p=pub, c=cfv, cr=cfr):
                    return GadgetRoot(opp=o, beliefs=b, r1=r, public_card=p,
                                      entry_cfvs=c, entry_cf_reach=cr)
                t0 = time.time()
                nm_g, _ = train(fac, re_iters, plus=True, snapshots=[re_iters])
                t_total += time.time() - t0
                for k, node in nm_g.items():
                    if k.startswith("GADGET"):
                        continue
                    if leduc_round2_player(k) == splice_player:
                        sigma_safe[k] = node.average_strategy()
    return sigma_safe, t_total


def main():
    bp_iters = 500
    re_iters_unsafe = 1000   # Phase A: 子博弈纯 CFR 收敛快
    # Phase B 用 iter sweep——gadget 的 leave 跳变 payoff 让 CFR 收敛慢, 越多越接近 Δ ≤ 0 的理论保证

    # ---- 1. 离线 blueprint ----
    print(f"[1/3] 离线解 Leduc blueprint  CFR+ {bp_iters} iters ...")
    t0 = time.time()
    nm_bp, _ = train(leduc_root, bp_iters, plus=True, snapshots=[bp_iters])
    bp_time = time.time() - t0
    sigma_bp = {k: v.average_strategy() for k, v in nm_bp.items()}
    expl_bp = (best_response_value(0, sigma_bp, leduc_root) +
               best_response_value(1, sigma_bp, leduc_root)) / 2.0
    val_bp = profile_value(nm_bp, leduc_root)
    print(f"  |I|={len(nm_bp)}  wall={bp_time:.1f}s  "
          f"expl={expl_bp:.4f}  P0 价值={val_bp:+.4f}\n")

    # ---- 2. Phase A: unsafe re-solve ----
    print(f"[2/3] Phase A · unsafe re-solve  ({re_iters_unsafe} iters / subgame) ...")
    sigma_unsafe = dict(sigma_bp)
    t_unsafe = 0.0

    for r1 in ROUND1_ENDED_HISTORIES:
        for pub in range(3):
            beliefs = compute_beliefs(sigma_bp, r1, pub)
            if not beliefs:
                continue

            def factory(b=beliefs, r=r1, p=pub):
                return SubgameRoot(b, r, p)

            t0 = time.time()
            nm_re, _ = train(factory, re_iters_unsafe, plus=True,
                             snapshots=[re_iters_unsafe])
            t_unsafe += time.time() - t0
            sigma_re = {k: v.average_strategy() for k, v in nm_re.items()}
            sigma_unsafe.update(sigma_re)

    expl_unsafe = (best_response_value(0, sigma_unsafe, leduc_root) +
                   best_response_value(1, sigma_unsafe, leduc_root)) / 2.0
    print(f"  15 个子博弈再解共耗时 {t_unsafe:.1f}s  spliced expl={expl_unsafe:.4f}  "
          f"Δ={expl_unsafe-expl_bp:+.4f}\n")

    # ---- 3. Phase B: safe re-solve with max-margin gadget, iter sweep ----
    print(f"[3/3] Phase B · safe re-solve (max-margin gadget), iter sweep ...")
    t0 = time.time()
    entry_cfv_p0, entry_cfr_p0 = compute_entry_cfvs(0, sigma_bp)
    entry_cfv_p1, entry_cfr_p1 = compute_entry_cfvs(1, sigma_bp)
    print(f"  compute_entry_cfvs (both players): wall={time.time()-t0:.2f}s\n")

    print(f"  {'re_iters':>10}{'wall(s)':>10}{'expl_safe':>12}{'Δ vs blueprint':>16}")
    print(f"  {'-'*10}{'-'*10}{'-'*12}{'-'*16}")
    safe_results = []
    for re_iters in (200, 1000, 3000):
        sigma_safe, t_safe = _solve_with_gadget(
            sigma_bp, re_iters,
            entry_cfv_p0, entry_cfr_p0, entry_cfv_p1, entry_cfr_p1)
        expl_safe = (best_response_value(0, sigma_safe, leduc_root) +
                     best_response_value(1, sigma_safe, leduc_root)) / 2.0
        delta = expl_safe - expl_bp
        print(f"  {re_iters:>10}{t_safe:>10.1f}{expl_safe:>12.6f}{delta:>+16.6f}")
        safe_results.append((re_iters, t_safe, expl_safe, delta))

    # ---- 解读 ----
    print(f"\n--- 解读 ---")
    print(f"  Blueprint        expl = {expl_bp:.6f}")
    print(f"  Phase A unsafe   expl = {expl_unsafe:.6f}  Δ={expl_unsafe-expl_bp:+.4f}")
    print(f"  Phase B safe (高 iter) expl = {safe_results[-1][2]:.6f}  "
          f"Δ={safe_results[-1][3]:+.4f}")

    print(f"\n  · Phase A: σ_re 拼回去后 BR 找到 round-1 / round-2 的不一致剥削,")
    print(f"            expl 比 blueprint 上升. 这是 ROADMAP §0 \"不完美信息不可做")
    print(f"            子博弈分解\" 的实证.")
    print(f"  · Phase B: gadget leave 选项把 σ_re_player 约束在 \"opp 的 BR cf 值不")
    print(f"            超过 blueprint 保底\" 之内. iter 越多越接近理论 Δ ≤ 0 的保证;")
    print(f"            iter 不够时 gadget Nash 没收敛干净, 表现为小幅正 Δ.")
    print(f"            (Burch & Bowling 2014 的 safe subgame solving 定理)")


if __name__ == "__main__":
    main()
