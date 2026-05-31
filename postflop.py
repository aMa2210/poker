"""
postflop.py
===========
Phase 2 脚手架: 微缩 river-only postflop solver (PioSolver 的最小可行版本).

游戏:
  river 起手 (5 张公共牌已发), 双方等 commit (各 P/2 在底池), 等筹码后手 S.
  动作树 (无 raise, 4 个 terminal):
      OOP root: x(check) 或 b(bet B)
          x → IP: x(check) 或 b(bet B)
              xx → showdown
              xb → OOP: f(fold) 或 c(call)
                  xbf → IP wins P/2 (B uncalled, returned)
                  xbc → showdown (each committed B in river)
          b → IP: f 或 c
              bf → OOP wins P/2 (B uncalled, returned)
              bc → showdown (each committed B)
  4 个 decision node: '', 'x', 'b', 'xb'.

新基础设施 vs push_fold:
  1. Range = 1326-dim 向量 (per-specific-hand, 含花色).
  2. Showdown matrix (n_valid × n_valid, int8): precomputed 给定 board.
  3. Card removal via bitmask overlap matrix.
  4. Vector CFR: σ 是 (n_valid, n_actions) 矩阵, range × σ 沿子树传播,
     没有显式 chance node——chance 折进【初始 range】.
  5. Per-hand cf-value: v[h] = winnings × (showdown @ opp_range), numpy
     matrix-vec 一次给出全部 ~1081 个 valid hands 的价值.

注意 σ_avg vs σ_last:
  - CFR 收敛到 Nash 的是【平均策略 σ_avg】, 不是最后一轮的 σ_last (regret matching
    瞬时输出). σ_last 在小博弈上有时和 σ_avg 差很远.
  - 验证 Nash 时务必用 σ_avg 算 cf-value, 否则会看到"v_a > v_b 但 σ_b 大"这种
    假矛盾——实际是 CFR 的 last-iter 没在 Nash 上.
  - 我们调试时踩了这个坑, 记在 commit log.

非平凡的 GTO 观察 (board = Ks 7h 2d Qc 5s, uniform ranges):
  - KK/QQ/77 (高/中 set) 价值下注 (σ_bet ≈ 99%).
  - 55/22 (低 set), AA (超对), AKo (top pair) 慢打/陷阱 (σ_bet ≈ 0-4%).
  - 这种不对称源于 BLOCKER 效应: 高牌持有屏蔽对手 top-pair 候选,
    减少对方 check 后的诈唬频率 → 慢打收益变小 → 直接下注更优.
    低 set 不屏蔽任何东西 → 对手保留全套诈唬空间 → 慢打吃他的诈唬.

跑法:
    python postflop.py
"""
import sys
import time

import numpy as np

from push_fold import RANKS, SUITS, card, evaluate_7card, HAND_CLASS_NAMES

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass


# ===========================================================================
# 卡牌 + hand class 工具
# ===========================================================================
def card_id_from_str(s):
    return card(RANKS.index(s[0]), SUITS.index(s[1]))


def parse_board(spec):
    return [card_id_from_str(s) for s in spec.split()]


# 全部 1326 个具体 2-card 手牌
ALL_HANDS = [(c0, c1) for c0 in range(52) for c1 in range(c0 + 1, 52)]
HAND_MASKS = np.array([(1 << c0) | (1 << c1) for (c0, c1) in ALL_HANDS], dtype=np.int64)
assert len(ALL_HANDS) == 1326


def hand_to_class_str(c0, c1):
    r0, r1 = c0 >> 2, c1 >> 2
    if r0 == r1:
        return RANKS[r0] * 2
    high, low = (r0, r1) if r0 > r1 else (r1, r0)
    return RANKS[high] + RANKS[low] + ('s' if (c0 & 3) == (c1 & 3) else 'o')


CLASS_NAME_TO_IDX = {n: i for i, n in enumerate(HAND_CLASS_NAMES)}
HAND_TO_CLASS = np.array([CLASS_NAME_TO_IDX[hand_to_class_str(c0, c1)]
                          for c0, c1 in ALL_HANDS], dtype=np.int32)


# ===========================================================================
# 给定 board 预计算 showdown / overlap 矩阵
# ===========================================================================
def precompute_showdown(board):
    """对给定 5-card board:
       valid_idx: (n_valid,) — 没和 board 共卡的 hand 的 ALL_HANDS 索引.
       showdown: (n_valid, n_valid) int8 — showdown[i, j] = +1 (i 胜 j) / -1 / 0(平或卡冲突).
       overlap : (n_valid, n_valid) bool — True 表示 i, j 共卡 (非法对).
       showdown 是【反对称】的——showdown[j, i] = -showdown[i, j].
    """
    board_mask = 0
    for c in board:
        board_mask |= (1 << c)
    valid_idx = np.array([i for i in range(1326)
                          if (HAND_MASKS[i] & board_mask) == 0], dtype=np.int32)
    n = len(valid_idx)

    # 每个 valid hand 在该 board 上的 7-card 牌型分数
    ranks = np.zeros(n, dtype=np.int64)
    for j, i in enumerate(valid_idx):
        c0, c1 = ALL_HANDS[i]
        ranks[j] = evaluate_7card([c0, c1] + list(board))

    # overlap: hand i 与 hand j 共卡
    masks = HAND_MASKS[valid_idx]
    overlap = (masks[:, None] & masks[None, :]) != 0

    # showdown: 比较 ranks, overlap 处归零
    diff = ranks[:, None] - ranks[None, :]
    showdown = np.zeros((n, n), dtype=np.int8)
    showdown[diff > 0] = 1
    showdown[diff < 0] = -1
    showdown[overlap] = 0

    return valid_idx, showdown, overlap


# ===========================================================================
# 游戏树
# ===========================================================================
DECISION_PLAYER = {'': 0, 'x': 1, 'b': 1, 'xb': 0}   # 0=OOP, 1=IP
DECISION_ACTIONS = {
    '':   ['x', 'b'],     # OOP root
    'x':  ['x', 'b'],     # IP after OOP check
    'b':  ['f', 'c'],     # IP after OOP bet
    'xb': ['f', 'c'],     # OOP after IP bet (in check-bet branch)
}
TERMINAL_HISTORIES = {'xx', 'bf', 'bc', 'xbf', 'xbc'}


def terminal_v(history, showdown_f, overlap_f, opp_range, P, B, perspective):
    """
    perspective: 'oop' 或 'ip', 决定 fold 类终局的符号 + 用哪个 range.
    showdown_f, overlap_f: float32 版本的矩阵 (预先 cast).
    opp_range: 对方的 range (对 OOP 视角就是 ip_range, 反之).

    showdown 反对称 → 双方都用同一个 'showdown @ opp_range' 公式.
    """
    opp_total = float(opp_range.sum())
    opp_blocking = overlap_f @ opp_range
    opp_compat = opp_total - opp_blocking

    if history == 'xx':
        return (P / 2.0) * (showdown_f @ opp_range)
    if history == 'bc' or history == 'xbc':
        return (P / 2.0 + B) * (showdown_f @ opp_range)

    # fold 类: 谁 fold 谁失 P/2, 另一方得 +P/2 (uncalled bet 返还)
    if history == 'bf':                     # OOP bet, IP fold
        return (P / 2.0) * opp_compat if perspective == 'oop' else -(P / 2.0) * opp_compat
    if history == 'xbf':                    # OOP check, IP bet, OOP fold
        return -(P / 2.0) * opp_compat if perspective == 'oop' else (P / 2.0) * opp_compat

    raise ValueError(history)


# ===========================================================================
# Vector CFR+ solver
# ===========================================================================
class PostflopSolver:
    def __init__(self, board, P_start, bet_size, oop_init_full, ip_init_full):
        self.board = board
        self.P = float(P_start)
        self.B = float(bet_size)
        self.valid_idx, self.showdown, self.overlap = precompute_showdown(board)
        self.n = len(self.valid_idx)
        # 预 cast 成 float32 避免每次终局重做
        self.showdown_f = self.showdown.astype(np.float32)
        self.overlap_f = self.overlap.astype(np.float32)
        # 过滤 input range 到 board-compatible
        self.oop_init = oop_init_full[self.valid_idx].astype(np.float32)
        self.ip_init = ip_init_full[self.valid_idx].astype(np.float32)

        self.regret = {}
        self.strategy_sum = {}
        for h, actions in DECISION_ACTIONS.items():
            self.regret[h] = np.zeros((self.n, len(actions)), dtype=np.float32)
            self.strategy_sum[h] = np.zeros((self.n, len(actions)), dtype=np.float32)

    def _rm(self, history):
        r = self.regret[history]
        pos = np.maximum(r, 0.0)
        sums = pos.sum(axis=1, keepdims=True)
        return np.where(sums > 0, pos / np.maximum(sums, 1e-12),
                        np.full_like(pos, 1.0 / r.shape[1]))

    def _terminal(self, history, oop_range, ip_range):
        v_oop = terminal_v(history, self.showdown_f, self.overlap_f, ip_range,
                           self.P, self.B, perspective='oop')
        v_ip = terminal_v(history, self.showdown_f, self.overlap_f, oop_range,
                          self.P, self.B, perspective='ip')
        return v_oop, v_ip

    def cfr(self, history, oop_range, ip_range, t):
        if history in TERMINAL_HISTORIES:
            return self._terminal(history, oop_range, ip_range)

        player = DECISION_PLAYER[history]
        actions = DECISION_ACTIONS[history]
        n_a = len(actions)
        sigma = self._rm(history)                       # (n, n_a)

        # CFR+ 线性加权累加平均策略 (权重 t × 自己 reach)
        own_range = oop_range if player == 0 else ip_range
        self.strategy_sum[history] += t * own_range[:, None] * sigma

        v_oop_per = []
        v_ip_per = []
        for a in range(n_a):
            if player == 0:
                new_oop = oop_range * sigma[:, a]
                vo, vi = self.cfr(history + actions[a], new_oop, ip_range, t)
            else:
                new_ip = ip_range * sigma[:, a]
                vo, vi = self.cfr(history + actions[a], oop_range, new_ip, t)
            v_oop_per.append(vo)
            v_ip_per.append(vi)

        # 节点价值
        # 自己价值: σ 加权平均 (per-hand cf-value).
        # 对方价值: 全部子动作之和 (对方"已经积分过自己的 σ", 不再额外加权).
        if player == 0:
            v_oop = sum(sigma[:, a] * v_oop_per[a] for a in range(n_a))
            v_ip = sum(v_ip_per[a] for a in range(n_a))
            for a in range(n_a):
                self.regret[history][:, a] += v_oop_per[a] - v_oop
        else:
            v_ip = sum(sigma[:, a] * v_ip_per[a] for a in range(n_a))
            v_oop = sum(v_oop_per[a] for a in range(n_a))
            for a in range(n_a):
                self.regret[history][:, a] += v_ip_per[a] - v_ip

        self.regret[history] = np.maximum(self.regret[history], 0.0)    # RM+
        return v_oop, v_ip

    def solve(self, iterations):
        for t in range(1, iterations + 1):
            self.cfr('', self.oop_init.copy(), self.ip_init.copy(), t)

    def avg_strategy(self, history):
        s = self.strategy_sum[history]
        sums = s.sum(axis=1, keepdims=True)
        return np.where(sums > 0, s / np.maximum(sums, 1e-12),
                        np.full_like(s, 1.0 / s.shape[1]))


# ===========================================================================
# 可视化: per-hand 平均到 169 hand class, 输出 13×13 chart
# ===========================================================================
def aggregate_to_169(strategy_n, valid_idx):
    """strategy_n: (n_valid, n_actions). 返回 (169, n_actions) 平均 + (169,) has flag."""
    n_a = strategy_n.shape[1]
    agg = np.zeros((169, n_a))
    cnt = np.zeros(169)
    for j, i in enumerate(valid_idx):
        cls = HAND_TO_CLASS[i]
        agg[cls] += strategy_n[j]
        cnt[cls] += 1
    has = cnt > 0
    agg[has] /= cnt[has, None]
    return agg, has


def print_chart_169(strategy_169, has, action_idx, title):
    print(f"\n{title}")
    print("       " + "  ".join(f"{RANKS[r]:>2}" for r in range(12, -1, -1)))
    for r1 in range(12, -1, -1):
        row = f"   {RANKS[r1]:>2}: "
        for r2 in range(12, -1, -1):
            if r1 == r2:
                name = RANKS[r1] * 2
            elif r1 > r2:
                name = RANKS[r1] + RANKS[r2] + 's'
            else:
                name = RANKS[r2] + RANKS[r1] + 'o'
            idx = CLASS_NAME_TO_IDX[name]
            if not has[idx]:
                ch = '--'
            else:
                p = strategy_169[idx, action_idx]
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
    print("   图例: ##≥95%  ::≥50%  ..≥10%  '--'=该 board 下该 class 无合法 combo")


# ===========================================================================
# Main
# ===========================================================================
def main():
    # 静态干燥彩虹板 (无顺子/同花潜力)
    board_spec = "Ks 7h 2d Qc 5s"
    board = parse_board(board_spec)
    P_start = 10.0
    bet_size = 5.0                           # 50% pot
    iterations = 1500

    print(f"=== Phase 2 scaffold: river-only solver ===")
    print(f"  board: {board_spec}")
    print(f"  pot 起始 = {P_start} BB, bet size = {bet_size} BB (50% pot)")
    print(f"  iters = {iterations}, range = both uniform 1326 (board-filtered)\n")

    oop_init = np.ones(1326, dtype=np.float32)
    ip_init = np.ones(1326, dtype=np.float32)

    print("[1/3] precomputing showdown matrix")
    t0 = time.time()
    solver = PostflopSolver(board, P_start, bet_size, oop_init, ip_init)
    print(f"  valid hands: {solver.n}/1326  wall {time.time()-t0:.2f}s")

    print(f"\n[2/3] vector CFR+ solve ({iterations} iters)")
    t0 = time.time()
    solver.solve(iterations)
    print(f"  wall {time.time()-t0:.1f}s")

    print(f"\n[3/3] 策略 (按 169 hand class 平均)")
    nodes = [('',   1, "OOP root:     BET 频率 (b vs x)"),
             ('x',  1, "IP after OOP check: BET 频率"),
             ('b',  1, "IP facing OOP bet:  CALL 频率 (c vs f)"),
             ('xb', 1, "OOP facing IP bet (after check): CALL 频率")]
    for h, a_idx, title in nodes:
        sigma = solver.avg_strategy(h)
        agg, has = aggregate_to_169(sigma, solver.valid_idx)
        print_chart_169(agg, has, a_idx, title)

    # 聚合 %
    s = solver.avg_strategy('')
    oop_bet = float((s[:, 1] * solver.oop_init).sum() / solver.oop_init.sum() * 100)
    s = solver.avg_strategy('x')
    ip_bet = float((s[:, 1] * solver.ip_init).sum() / solver.ip_init.sum() * 100)
    s = solver.avg_strategy('b')
    ip_call = float((s[:, 1] * solver.ip_init).sum() / solver.ip_init.sum() * 100)
    s = solver.avg_strategy('xb')
    oop_call = float((s[:, 1] * solver.oop_init).sum() / solver.oop_init.sum() * 100)

    print(f"\n--- 聚合 ---")
    print(f"  OOP root            BET frequency  = {oop_bet:5.1f}%")
    print(f"  IP after OOP check  BET frequency  = {ip_bet:5.1f}%")
    print(f"  IP facing OOP bet   CALL frequency = {ip_call:5.1f}%")
    print(f"  OOP facing IP bet   CALL frequency = {oop_call:5.1f}%")


if __name__ == '__main__':
    main()
