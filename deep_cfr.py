"""
deep_cfr.py
===========
ROADMAP 阶梯 5: Deep CFR (Brown et al. 2019) on Leduc。

核心改动相对阶梯 3 的 MCCFR：
    regret 不再显式存表，改用神经网络 V_θ(infoset_feat) 拟合。
    每外环 T：
      1) 用当前 V_θ 给所有 infoset 批量算 sigma（regret matching on NN 输出），缓存
      2) MCCFR external-sampling 跑 K 条路径 / 玩家：
           - 在采样玩家自己的 infoset：枚举动作，把【瞬时遗憾向量 + 特征 + 权重 t】扔进 reservoir buffer
           - 在对手 infoset：把当前 sigma 累进【表格】平均策略（简化：Π net 用表代替）
      3) 把 V 网络重新初始化，从 scratch 在 buffer 上回归训练

为什么这一级值得做：
    机器学习的机器（NN、采样、回放）套在 CFR 的目标函数上——
    "用神经网络逼近一个迭代过程里的目标量"。
    与扩散模型 / 迭代求解器同构。Deep CFR 是 CFR 与 ML 边界开始模糊的地方。

跑法：
    python deep_cfr.py
    python deep_cfr.py --compare   # 同 wall-clock 与 tabular CFR+ 对照
"""

import sys
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from games import leduc_root, LeducState
from solver import best_response_value, _sample, train as tabular_train

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass


# =====================================================================
# 特征化 + 动作词表
# =====================================================================
RANK_DIM = 3                # 私牌 one-hot (J/Q/K)
PUB_DIM = 4                 # 公共牌 (J/Q/K/未发)
ACT_TOKENS = ('_', 'c', 'r', 'f')   # '_' = 该位置尚未行动
ACT_DIM = len(ACT_TOKENS)
ROUND_LEN = 4               # 每轮最多 4 个动作 (crrc / crrf 等)
FEAT_DIM = RANK_DIM + PUB_DIM + 2 * ROUND_LEN * ACT_DIM   # = 3 + 4 + 32 = 39

ACTION_VOCAB = ('f', 'c', 'r')
N_OUT_ACTIONS = len(ACTION_VOCAB)
ACT_IDX = {a: i for i, a in enumerate(ACTION_VOCAB)}


def featurize(state, player):
    f = np.zeros(FEAT_DIM, dtype=np.float32)
    if state.private is not None:
        f[state.private[player]] = 1.0
    if state.public is not None:
        f[RANK_DIM + state.public] = 1.0
    else:
        f[RANK_DIM + 3] = 1.0   # 未发位
    base = RANK_DIM + PUB_DIM
    for r_idx, round_str in enumerate((state.round1, state.round2)):
        for i in range(ROUND_LEN):
            pos = base + (r_idx * ROUND_LEN + i) * ACT_DIM
            if i < len(round_str):
                f[pos + ACT_TOKENS.index(round_str[i])] = 1.0
            else:
                f[pos] = 1.0
    return f


# =====================================================================
# 网络
# =====================================================================
class AdvantageNet(nn.Module):
    """小 MLP：输入 infoset 特征，输出 |ACTION_VOCAB|=3 维遗憾值；非法位由 mask 在 loss 里屏蔽。"""
    def __init__(self, feat_dim=FEAT_DIM, n_actions=N_OUT_ACTIONS, hidden=64):
        super().__init__()
        self.fc1 = nn.Linear(feat_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, n_actions)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# =====================================================================
# Reservoir buffer (固定容量、均匀随机驱逐)
# =====================================================================
class ReservoirBuffer:
    __slots__ = ('capacity', 'rng', 'data', 'seen')

    def __init__(self, capacity, rng):
        self.capacity = capacity
        self.rng = rng
        self.data = []
        self.seen = 0

    def add(self, item):
        self.seen += 1
        if len(self.data) < self.capacity:
            self.data.append(item)
        else:
            j = int(self.rng.integers(self.seen))
            if j < self.capacity:
                self.data[j] = item

    def __len__(self):
        return len(self.data)


# =====================================================================
# 平均策略：表格 (简化；真 Deep CFR 用 Π net；Leduc 太小没必要)
# =====================================================================
class StrategyTable:
    def __init__(self):
        self.nodes = {}     # key -> [legal_tuple, np.array of sums]

    def add(self, key, legal, sigma, weight):
        node = self.nodes.get(key)
        if node is None:
            node = [legal, np.zeros(len(legal))]
            self.nodes[key] = node
        node[1] += weight * sigma

    def to_sigma_dict(self):
        out = {}
        for k, (legal, s) in self.nodes.items():
            tot = s.sum()
            out[k] = s / tot if tot > 0 else np.full(len(legal), 1.0 / len(legal))
        return out


# =====================================================================
# 一次性枚举所有 infoset (Leduc 小，可承受；批量 NN 推断的前提)
# =====================================================================
def enumerate_infosets_by_player(root_factory):
    """返回 [dict_for_p0, dict_for_p1]，每个 dict: key -> (feat, legal)。"""
    out = [{}, {}]
    def walk(state):
        if state.is_terminal():
            return
        if state.is_chance():
            for a, _ in state.chance_outcomes():
                walk(state.child(a))
            return
        p = state.current_player()
        key = state.information_state(p)
        if key not in out[p]:
            out[p][key] = (featurize(state, p), state.legal_actions())
        for a in state.legal_actions():
            walk(state.child(a))
    walk(root_factory())
    return out


# =====================================================================
# 批量给所有 infoset 算 sigma 缓存 (NN 一次 forward，避免 traversal 里反复推断)
# =====================================================================
def compute_sigma_cache(V_nets, infoset_meta):
    out = [{}, {}]
    for p in range(2):
        items = list(infoset_meta[p].items())
        feats = np.stack([f for _, (f, _) in items])
        with torch.no_grad():
            r = V_nets[p](torch.from_numpy(feats)).numpy()
        for (key, (_, legal)), r_row in zip(items, r):
            legal_idx = [ACT_IDX[a] for a in legal]
            r_legal = np.maximum(r_row[legal_idx], 0.0)
            s = r_legal.sum()
            out[p][key] = (r_legal / s) if s > 0 else np.full(len(legal), 1.0 / len(legal))
    return out


# =====================================================================
# External-sampling 遍历 (sigma 来自缓存，traversal 里不碰 NN)
# =====================================================================
def traverse(state, sp, t, sigma_cache, infoset_meta, adv_bufs, strat_table, rng):
    if state.is_terminal():
        return state.returns()[sp]
    if state.is_chance():
        outcomes = state.chance_outcomes()
        idx = _sample([p for _, p in outcomes], rng)
        return traverse(state.child(outcomes[idx][0]), sp, t,
                        sigma_cache, infoset_meta, adv_bufs, strat_table, rng)
    player = state.current_player()
    legal = state.legal_actions()
    key = state.information_state(player)
    sigma = sigma_cache[player][key]

    if player == sp:
        utils = np.zeros(len(legal))
        for i, a in enumerate(legal):
            utils[i] = traverse(state.child(a), sp, t,
                                sigma_cache, infoset_meta, adv_bufs, strat_table, rng)
        node_util = float(sigma @ utils)
        regret = utils - node_util
        feat = infoset_meta[player][key][0]
        full_r = np.zeros(N_OUT_ACTIONS, dtype=np.float32)
        mask = np.zeros(N_OUT_ACTIONS, dtype=np.float32)
        for i, a in enumerate(legal):
            full_r[ACT_IDX[a]] = regret[i]
            mask[ACT_IDX[a]] = 1.0
        adv_bufs[sp].add((feat, full_r, mask, float(t)))
        return node_util

    # 对手：累计平均策略，采样 1 个动作
    strat_table.add(key, legal, sigma, float(t))
    idx = _sample(sigma, rng)
    return traverse(state.child(legal[idx]), sp, t,
                    sigma_cache, infoset_meta, adv_bufs, strat_table, rng)


# =====================================================================
# 训练 V 网络 (从 scratch；定步数 SGD)
# =====================================================================
def train_advantage_net(net, buffer, n_steps, batch_size, lr, rng):
    if len(buffer) == 0:
        return
    feats = torch.from_numpy(np.stack([d[0] for d in buffer.data]))
    targets = torch.from_numpy(np.stack([d[1] for d in buffer.data]))
    masks = torch.from_numpy(np.stack([d[2] for d in buffer.data]))
    weights = torch.from_numpy(np.array([d[3] for d in buffer.data], dtype=np.float32))
    N = len(buffer)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(n_steps):
        idx = torch.from_numpy(rng.integers(0, N, size=min(batch_size, N)))
        x = feats[idx]; y = targets[idx]; m = masks[idx]; w = weights[idx]
        pred = net(x)
        err = (pred - y) * m
        loss = (w.unsqueeze(1) * err.pow(2)).sum() / (m.sum() + 1e-8)
        opt.zero_grad()
        loss.backward()
        opt.step()


# =====================================================================
# 主训练循环
# =====================================================================
def deep_cfr(root_fn, n_outer, n_traverse, train_steps, batch_size, lr,
             capacity, snapshots, seed=0, verbose=True, warm_start=False):
    """warm_start=True: 不每外环重新初始化 V (反 Brown 2019 默认,但小博弈数据稀时常更稳)。"""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    infoset_meta = enumerate_infosets_by_player(root_fn)
    if verbose:
        print(f"枚举完毕: P0 {len(infoset_meta[0])} infoset, P1 {len(infoset_meta[1])} infoset, warm_start={warm_start}")

    V_nets = [AdvantageNet() for _ in range(2)]
    adv_bufs = [ReservoirBuffer(capacity, np.random.default_rng(seed + 1 + p)) for p in range(2)]
    strat_table = StrategyTable()

    curve = []          # (outer, wall_s, expl)
    snap_set = set(snapshots)
    t0 = time.time()

    for T in range(1, n_outer + 1):
        sigma_cache = compute_sigma_cache(V_nets, infoset_meta)
        for p in range(2):
            for _ in range(n_traverse):
                traverse(root_fn(), p, T, sigma_cache, infoset_meta,
                         adv_bufs, strat_table, rng)
            if not warm_start:
                V_nets[p] = AdvantageNet()    # 从 scratch (Brown 2019 默认)
            train_advantage_net(V_nets[p], adv_bufs[p],
                                train_steps, batch_size, lr, rng)
        if T in snap_set:
            sigma = strat_table.to_sigma_dict()
            expl = (best_response_value(0, sigma, root_fn) +
                    best_response_value(1, sigma, root_fn)) / 2.0
            wall = time.time() - t0
            curve.append((T, wall, expl))
            if verbose:
                print(f"  outer {T:>3} wall={wall:>6.1f}s expl={expl:.5f} "
                      f"buf=({len(adv_bufs[0])},{len(adv_bufs[1])})")
    return strat_table, curve, V_nets


# =====================================================================
# 简易 profile_value (复用 sigma dict 而非 node_map)
# =====================================================================
def profile_value(sigma, root_factory):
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
    return ev(root_factory())[0]


# =====================================================================
# 主程序
# =====================================================================
def main():
    compare = "--compare" in sys.argv

    # Deep CFR 超参（在 Leduc 上跑完约 2-3 分钟）
    cfg = dict(n_outer=300, n_traverse=200, train_steps=400,
               batch_size=256, lr=1e-3, capacity=100_000,
               snapshots=[10, 30, 60, 100, 150, 200, 250, 300],
               warm_start=True)
    print(f"=== Deep CFR on Leduc ===")
    print(f"超参: {cfg}")

    strat, curve, _ = deep_cfr(leduc_root, **cfg)

    sigma = strat.to_sigma_dict()
    gv = profile_value(sigma, leduc_root)
    print(f"\n最终 P0 博弈价值 = {gv:.4f}  (文献 ≈ -0.085)")
    print(f"最终 exploitability = {curve[-1][2]:.4f}")

    if compare:
        # 同 wall-clock 区间和 tabular full CFR+ 对照
        print("\n=== 与 tabular full CFR+ 同 wall-clock 对照 ===")
        max_wall = curve[-1][1]
        # 跑 tabular 跑到大致同 wall-clock
        # tabular per-iter ≈ 0.042s on Leduc → iter 数 = max_wall / 0.042
        tab_iters = max(50, int(max_wall / 0.05))
        tab_snaps = sorted({int(tab_iters * f) for f in (0.1, 0.3, 0.6, 1.0)})
        _, tab_curve = tabular_train(leduc_root, tab_iters, plus=True,
                                     snapshots=tab_snaps, algo='full')
        print(f"{'wall(s)':>8} | {'Deep CFR expl':>14} | {'full CFR+ expl':>16}")
        print("-" * 50)
        all_walls = sorted({w for _, w, _ in curve} | {w for _, w, _ in tab_curve})
        for w in all_walls:
            ed = next((e for tt, ww, e in curve if abs(ww - w) < 0.01), None)
            et = next((e for tt, ww, e in tab_curve if abs(ww - w) < 0.01), None)
            ed_s = f"{ed:.5f}" if ed is not None else "       -"
            et_s = f"{et:.5f}" if et is not None else "       -"
            print(f"{w:>8.1f} | {ed_s:>14} | {et_s:>16}")


if __name__ == "__main__":
    main()
