"""
abstraction.py
==============
ROADMAP 阶梯 4：动作抽象（action abstraction）。

实验设计：
  - 全游戏 = WideLeduc：每轮 2 种 raise size（s=小，b=大）。
  - 抽象  = WideLeduc 子类，把玩家的 raise 行动空间从 2 个压成 1 个：
              SmallRaiseLeduc 只允许 's'；BigRaiseLeduc 只允许 'b'。
  - 度量 = "抽象代价"
       1) 在抽象游戏里跑 CFR+ 求 σ_abs（抽象游戏自己被解开，内部 expl ≈ 0）。
       2) lift σ_abs 回全游戏的完整 action space —— 禁用 action 的概率设 0。
       3) 在【全游戏】里算 lifted σ 的 exploitability。
          BR 一方没有被抽象，会用未解锁的 raise size 系统性地剥削
          "固定模式"玩家。这个 expl 高出基线的部分就是抽象代价。

观察的三件事：
  - 压缩比：信息集 1680 -> 288，~5.8x。
  - 求解加速：单 iter 时间按比例下降。
  - 抽象代价：lifted σ 的 expl 比基线 σ 大多少。
这就是 ROADMAP §2.4 所说的"抽象粒度 ↔ 解的质量 ↔ 求解时间"三角。

跑法：
    python abstraction.py
"""
import sys
import time

import numpy as np

from games import (SmallRaiseLeduc, BigRaiseLeduc,
                   wide_leduc_root, small_raise_leduc_root, big_raise_leduc_root)
from solver import train, best_response_value, profile_value

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass


def lift_strategy(sigma_restricted, restricted_cls, full_root_factory):
    """把受限游戏的 σ 提升到全游戏 action space。
       - 受访 infoset：禁用 action 对应位置置 0，其他位置照搬。
       - 未访 infoset（全游戏可达但受限游戏不可达，如对手用了 'b' 引出的子树）：
                   在受限 actions 上 uniform，禁用 actions 置 0。
    遍历整棵全游戏树，每个信息集只算一次。
    """
    lifted = {}

    def walk(state):
        if state.is_terminal():
            return
        if state.is_chance():
            for a, _ in state.chance_outcomes():
                walk(state.child(a))
            return
        player = state.current_player()
        key = state.information_state(player)
        if key not in lifted:
            full_legal = state.legal_actions()
            # 构造同 history 的受限态——其 legal_actions 给出"σ_abs 在此 infoset 的形状"
            rstate = restricted_cls(private=state.private, public=state.public,
                                    round1=state.round1, round2=state.round2)
            rlegal = rstate.legal_actions()
            sigma = np.zeros(len(full_legal))
            if key in sigma_restricted:
                sr = sigma_restricted[key]
                for i, a in enumerate(full_legal):
                    if a in rlegal:
                        sigma[i] = sr[rlegal.index(a)]
            else:
                # 受限训练没见过：uniform over 受限 actions（绝不挑禁用 action）
                for i, a in enumerate(full_legal):
                    if a in rlegal:
                        sigma[i] = 1.0
                s = sigma.sum()
                sigma = (sigma / s) if s > 0 else np.full(len(full_legal), 1.0 / len(full_legal))
            lifted[key] = sigma
        for a in state.legal_actions():
            walk(state.child(a))

    walk(full_root_factory())
    return lifted


def expl(sigma, root_factory):
    return (best_response_value(0, sigma, root_factory) +
            best_response_value(1, sigma, root_factory)) / 2.0


def main():
    iters = 500          # CFR+ 在 Leduc 家族上几百 iter 即可收敛到 < 0.05 expl
    full_root = wide_leduc_root

    print("=== Stage 4: Action Abstraction Experiment (WideLeduc) ===\n")

    # 1. 全游戏基线
    print(f"[1/3] 全游戏 WideLeduc + CFR+ ({iters} iters)")
    t0 = time.time()
    nm_full, _ = train(full_root, iters, plus=True, snapshots=[iters])
    full_time = time.time() - t0
    sigma_full = {k: v.average_strategy() for k, v in nm_full.items()}
    expl_full = expl(sigma_full, full_root)
    val_full = profile_value(nm_full, full_root)
    print(f"  信息集={len(nm_full)}  wall={full_time:.2f}s  "
          f"expl={expl_full:.4f}  P0 价值={val_full:+.4f}")

    # 2-3. 抽象游戏
    results = []
    for idx, (name, cls, root) in enumerate([
        ("SmallRaise（只小注）", SmallRaiseLeduc, small_raise_leduc_root),
        ("BigRaise（只大注）",   BigRaiseLeduc,   big_raise_leduc_root),
    ], start=2):
        print(f"\n[{idx}/3] 抽象 {name} + CFR+ ({iters} iters)")
        t0 = time.time()
        nm_abs, _ = train(root, iters, plus=True, snapshots=[iters])
        abs_time = time.time() - t0
        sigma_abs = {k: v.average_strategy() for k, v in nm_abs.items()}
        val_abs = profile_value(nm_abs, root)

        expl_within = expl(sigma_abs, root)
        sigma_lifted = lift_strategy(sigma_abs, cls, full_root)
        expl_lifted = expl(sigma_lifted, full_root)

        print(f"  信息集={len(nm_abs)}  wall={abs_time:.2f}s   抽象内 P0 价值={val_abs:+.4f}")
        print(f"  抽象内 expl  = {expl_within:.4f}  (应≈0：抽象自己被解开)")
        print(f"  全游戏 expl  = {expl_lifted:.4f}  ← 抽象代价")
        print(f"  抽象代价相对基线: +{expl_lifted - expl_full:.4f}")
        results.append((name, len(nm_abs), abs_time, expl_within, expl_lifted))

    # 总结
    print("\n--- 总结：抽象粒度 ↔ 解的质量 ↔ 求解时间 ---")
    print(f"  {'方案':<20} {'信息集':>8} {'wall(s)':>10} {'内部 expl':>12} {'全游戏 expl':>14}")
    print(f"  {'-'*20} {'-'*8} {'-'*10} {'-'*12} {'-'*14}")
    print(f"  {'WideLeduc（基线）':<19} {len(nm_full):>8} {full_time:>10.2f} "
          f"{'—':>12} {expl_full:>14.4f}")
    for name, n, t, ew, el in results:
        print(f"  {name:<19} {n:>8} {t:>10.2f} {ew:>12.4f} {el:>14.4f}")

    speedup = full_time / max(r[2] for r in results)
    cost_small, cost_big = results[0][4] - expl_full, results[1][4] - expl_full
    print(f"\n  压缩比: 1680 -> 288  (5.8x 更小)")
    print(f"  求解加速: ~{speedup:.1f}x")
    print(f"  抽象代价（small / big）: +{cost_small:.4f} / +{cost_big:.4f} expl 单位")


if __name__ == "__main__":
    main()
