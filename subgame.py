"""
subgame.py
==========
ROADMAP 阶梯 6 Phase A: unsafe subgame re-solving on Leduc。

核心问题（ROADMAP §0）：不完美信息下不能孤立解子博弈——子博弈的值取决于双方
"带着什么 range 走进来"，而 range 是【整棵树】策略的函数。所以"实时只解当前子博弈"
必须先解决"对手的 range 是什么"。

Phase A 算法（unsafe 版）：
  1) 离线：CFR+ 解全 Leduc → blueprint σ_bp。
  2) 实时（每个 round-2 入口 h_pub = (r1 history, public card)）：
     a. Belief 传播：用 σ_bp 算双方私牌的联合后验 P(c0, c1 | h_pub, σ_bp)，公式：
        P(c0,c1 | h_pub) ∝ P(c0,c1) · P(public | c0,c1) · Π σ_bp(I_i)[a_i]
        其中 Π 是走 r1 history 时每一步行动者的 σ_bp 概率乘积。
     b. 构造 subgame：根是 chance 节点，按 belief 采样 (c0, c1)，
                      子节点接普通 LeducState round-2，零修改复用 solver。
     c. 在 subgame 上跑 CFR+ → σ_re。
  3) 拼接：σ_spliced = σ_bp ∪ σ_re（subgame 的 round-2 infoset 覆盖 blueprint 的）。
  4) 度量：σ_spliced 在【全 Leduc】上的 exploitability，与 σ_bp baseline 对比。

"Unsafe" 含义：没装 gadget。再解时 round-1 策略保持 σ_bp 不变，但 round-2 换成 σ_re，
              这种【局部改动 + 全局信念固定】组合可能被 BR 找到办法剥削回升。
              典型失败模式：BR 通过调整 round-1 行动"路由"到 σ_re 表现差的子博弈。
              Δexpl 既可能为正（运气好）也可能为负——没保证。
Phase B 加 max-margin gadget 保证 Δexpl ≤ 0（spliced 永不比 blueprint 更糟）。

跑法：
    python subgame.py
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
# 实验主流程
# ===========================================================================
def main():
    bp_iters = 500
    re_iters = 200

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

    # ---- 2. 子博弈再解 ----
    print(f"[2/3] 对每个 round-2 入口子博弈做 unsafe re-solve  CFR+ {re_iters} iters ...")
    sigma_spliced = dict(sigma_bp)
    re_total_time = 0.0
    rows = []
    n_skipped = 0

    for r1 in ROUND1_ENDED_HISTORIES:
        for pub in range(3):
            beliefs = compute_beliefs(sigma_bp, r1, pub)
            if not beliefs:
                n_skipped += 1
                continue

            def factory(b=beliefs, r=r1, p=pub):
                return SubgameRoot(b, r, p)

            t0 = time.time()
            nm_re, _ = train(factory, re_iters, plus=True, snapshots=[re_iters])
            dt = time.time() - t0
            re_total_time += dt

            sigma_re = {k: v.average_strategy() for k, v in nm_re.items()}
            sigma_spliced.update(sigma_re)

            rows.append((r1, LeducState.RANK_NAMES[pub], len(beliefs),
                         len(nm_re), dt))

    print(f"\n  {'(r1, pub)':<12}{'|beliefs|':>11}{'|subI|':>9}{'wall(s)':>9}")
    print(f"  {'-'*12}{'-'*11}{'-'*9}{'-'*9}")
    for r1, pub, nb, ni, dt in rows:
        print(f"  {r1+'/'+pub:<12}{nb:>11}{ni:>9}{dt:>9.2f}")
    if n_skipped:
        print(f"  (跳过 {n_skipped} 个 σ_bp 下不可达的子博弈)")
    print(f"\n  子博弈再解总耗时: {re_total_time:.1f}s")

    # ---- 3. 全 Leduc 上评估 spliced ----
    print(f"\n[3/3] 在全 Leduc 上算 spliced σ 的 exploitability ...")
    t0 = time.time()
    expl_spliced = (best_response_value(0, sigma_spliced, leduc_root) +
                    best_response_value(1, sigma_spliced, leduc_root)) / 2.0
    val_spliced = (best_response_value(0, sigma_spliced, leduc_root))   # for printing only
    eval_time = time.time() - t0
    print(f"  评估 wall={eval_time:.2f}s")

    # ---- 结果 ----
    delta = expl_spliced - expl_bp
    sign = "改善" if delta < 0 else ("回升" if delta > 0 else "持平")
    interp = {
        "改善": "unsafe 这次走运：子博弈再解出比 blueprint 投影更精的策略，且 round-1 暴露没被 BR 利用",
        "回升": "unsafe 暴露风险：BR 利用了 round-1 σ_bp 与 round-2 σ_re 的【不一致】",
        "持平": "再解几乎无效——σ_bp 在子博弈上已经接近最优",
    }[sign]

    print(f"\n--- 结果 ---")
    print(f"  Blueprint           expl = {expl_bp:.6f}")
    print(f"  Spliced (unsafe)    expl = {expl_spliced:.6f}")
    print(f"  Δexpl                    = {delta:+.6f}   ({sign})")
    print(f"\n  解读: {interp}")
    print(f"\n  Phase B 装 max-margin gadget 后, Δexpl 应 ≤ 0 (理论保证).")


if __name__ == "__main__":
    main()
