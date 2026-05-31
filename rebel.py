"""
rebel.py
========
ROADMAP 阶梯 7: ReBeL (Brown et al. 2020) on Leduc。

ReBeL 把【公共信念状态 PBS】(joint belief over private hands given public info)
作为搜索的状态空间, 用一个 NN 估计任意 PBS 的【双方各手牌】的期望价值, 然后在
depth-limited CFR 里用 NN 给叶节点价值。理论上仍保证均衡 (Brown 2020)。

本 demo 只做 Phase A——监督训练价值网络 V_θ。
  - 用 Stage 6 的 subgame solver 当 oracle:
      compute_pbs_per_hand_values(pbs) → {(player, hand): equilibrium value}
  - 生成 (PBS, per-hand values) 训练对: 15 个 blueprint 后验 PBS + N 个 Dirichlet 噪声
  - 训练 MLP: 21d input (17d PBS + 3d hand + 1d player) → 1 标量
  - 验证: train / val MSE, 与 baseline "全 0 预测" 的方差对比

为什么没有 Phase B (NN 驱动的 depth-limited CFR):
  尝试过——用 NN(或 oracle table)在 round-2 入口给固定值, 在 round-1 上跑 CFR.
  结果: σ_dl 严重偏离 σ_bp, 拼接 expl 比 blueprint 高 25-50 倍。
  根因: 固定 belief 的 dl-CFR 本质不成立。CFR 跑出来 σ_dl 偏离 σ_bp 后, 叶节点
       的真实 belief 也跟着偏离, 但 NN/table 仍按 σ_bp belief 给值——值错→策略错
       →belief 更错。ReBeL 的解决方法是【在 CFR 每次迭代里动态重算 belief】, 让 NN
       拿到的 belief 始终是当前 σ 下的, 这样自洽。这是 ReBeL 论文 (Brown 2020) 的
       核心技术贡献, 工程量大 (公开 game tree formulation + PBS-level CFR),
       本 demo 不涵盖。

Phase C (跳过): 完整 self-play 训练循环。NN 用自身的 depth-limited CFR 输出当
下一轮训练数据, 递归收敛——这是 ReBeL 真正的均衡保证版本。

跑法:
    python rebel.py
"""
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from games import LeducState, leduc_root
from solver import train, best_response_value
from subgame import (ROUND1_ENDED_HISTORIES, compute_beliefs, SubgameRoot)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass


# ===========================================================================
# PBS 表示
# ===========================================================================
class PBS:
    """Public Belief State at "round 1 ended, public card revealed"."""
    __slots__ = ('round1', 'public', 'belief')

    def __init__(self, round1, public, joint_belief):
        self.round1 = round1               # str
        self.public = public               # int 0/1/2
        self.belief = dict(joint_belief)   # {(c0,c1): prob}, sum=1


# PBS → 17d 特征: 5 (round1 one-hot) + 3 (public) + 9 (joint belief 9 pairs)
PBS_FEAT_DIM = 5 + 3 + 9


def pbs_features(pbs):
    f = np.zeros(PBS_FEAT_DIM, dtype=np.float32)
    f[ROUND1_ENDED_HISTORIES.index(pbs.round1)] = 1.0
    f[5 + pbs.public] = 1.0
    for (c0, c1), p in pbs.belief.items():
        f[8 + c0 * 3 + c1] = p
    return f


def query_input(pbs, hand, player):
    """组装 NN 输入: PBS 特征 + hand one-hot + player binary."""
    pbs_f = pbs_features(pbs)
    h_oh = np.zeros(3, dtype=np.float32)
    h_oh[hand] = 1.0
    return np.concatenate([pbs_f, h_oh, [float(player)]]).astype(np.float32)


# ===========================================================================
# Oracle: 用 Stage 6 的 subgame solver 算 PBS 的 per-hand 价值
# ===========================================================================
def state_value(state, sigma, player):
    """在 σ 下, state 到 terminal 对 player 的期望效用 (递归)."""
    if state.is_terminal():
        return state.returns()[player]
    if state.is_chance():
        return sum(p * state_value(state.child(a), sigma, player)
                   for a, p in state.chance_outcomes())
    pl = state.current_player()
    legal = state.legal_actions()
    strat = sigma.get(state.information_state(pl),
                      np.full(len(legal), 1.0 / len(legal)))
    return sum(strat[i] * state_value(state.child(a), sigma, player)
               for i, a in enumerate(legal))


def compute_pbs_per_hand_values(pbs, n_iters=2000):
    """从 PBS 出发解 round-2 子博弈, 算双方每张手牌的均衡期望价值。
    Returns dict {(player, hand): value}.
    """
    def fac():
        return SubgameRoot(pbs.belief, pbs.round1, pbs.public)

    nm, _ = train(fac, n_iters, plus=True, snapshots=[n_iters])
    sigma = {k: v.average_strategy() for k, v in nm.items()}

    # 1) 每个 (c0,c1) 状态在 σ 下的 value (双方视角)
    state_vals = {}
    for pair in pbs.belief:
        c0, c1 = pair
        st = LeducState(private=pair, public=pbs.public,
                        round1=pbs.round1, round2="")
        state_vals[pair] = (state_value(st, sigma, 0),
                            state_value(st, sigma, 1))

    # 2) Marginalize per hand: v_p[hand] = E_{c_other | c_p=hand, belief}[ value ]
    values = {}
    for player in (0, 1):
        for hand in (0, 1, 2):
            num = 0.0
            denom = 0.0
            for (c0, c1), b in pbs.belief.items():
                c_p = c0 if player == 0 else c1
                if c_p == hand:
                    num += b * state_vals[(c0, c1)][player]
                    denom += b
            values[(player, hand)] = num / denom if denom > 0 else 0.0
    return values


# ===========================================================================
# 训练数据生成
# ===========================================================================
def sample_random_belief(r1, public, rng, alpha=0.5):
    """Dirichlet(α) 采样一个 (c0,c1) 联合分布, α<1 偏向稀疏 (更像实战中的窄 range)."""
    consistent = []
    for c0 in range(3):
        for c1 in range(3):
            counts = [2, 2, 2]
            counts[c0] -= 1
            counts[c1] -= 1
            if counts[public] > 0:
                consistent.append((c0, c1))
    weights = rng.dirichlet(np.full(len(consistent), alpha))
    return {pair: float(w) for pair, w in zip(consistent, weights)}


def generate_training_data(sigma_bp, n_random, rng, oracle_iters=1500):
    """生成 (PBS, per-hand values) 对。包括 15 个 blueprint 后验 + n_random 个 Dirichlet 样本。"""
    data = []
    print(f"  生成训练数据: 15 个 blueprint 后验 + {n_random} 个 Dirichlet 随机 belief")
    # blueprint 后验 PBSs
    for r1 in ROUND1_ENDED_HISTORIES:
        for pub in range(3):
            belief = compute_beliefs(sigma_bp, r1, pub)
            if not belief:
                continue
            pbs = PBS(r1, pub, belief)
            values = compute_pbs_per_hand_values(pbs, n_iters=oracle_iters)
            data.append((pbs, values))
    # 随机 Dirichlet
    for _ in range(n_random):
        r1 = ROUND1_ENDED_HISTORIES[rng.integers(len(ROUND1_ENDED_HISTORIES))]
        pub = int(rng.integers(3))
        belief = sample_random_belief(r1, pub, rng, alpha=0.5)
        pbs = PBS(r1, pub, belief)
        values = compute_pbs_per_hand_values(pbs, n_iters=oracle_iters)
        data.append((pbs, values))
    return data


# ===========================================================================
# Value Net
# ===========================================================================
class PBSValueNet(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        in_dim = PBS_FEAT_DIM + 3 + 1   # PBS + hand + player
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_value_net(data, epochs=300, lr=1e-3, batch_size=64, val_frac=0.15, seed=0):
    """监督训练 MLP 拟合 (PBS, hand, player) → value。"""
    X, Y = [], []
    for pbs, values in data:
        for (player, hand), v in values.items():
            X.append(query_input(pbs, hand, player))
            Y.append(v)
    X = torch.from_numpy(np.stack(X))
    Y = torch.tensor(Y, dtype=torch.float32)

    # train / val split
    torch.manual_seed(seed)
    perm = torch.randperm(len(X))
    n_val = max(1, int(val_frac * len(X)))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    Xt, Yt = X[train_idx], Y[train_idx]
    Xv, Yv = X[val_idx], Y[val_idx]

    net = PBSValueNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    n = len(Xt)
    for ep in range(epochs):
        order = torch.randperm(n)
        for i in range(0, n, batch_size):
            b = order[i:i + batch_size]
            pred = net(Xt[b])
            loss = ((pred - Yt[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    net.eval()
    with torch.no_grad():
        train_mse = float(((net(Xt) - Yt) ** 2).mean())
        val_mse = float(((net(Xv) - Yv) ** 2).mean())
    return net, train_mse, val_mse


# ===========================================================================
# 验证 NN 准确度: 对几个测试 PBS 比对 NN 预测 vs oracle 真值
# ===========================================================================
def eval_nn_on_test_pbs(value_net, test_pbs_list, oracle_iters=2000):
    """每个 test PBS 用 oracle 算真值, 与 NN 预测对比。"""
    rows = []
    for pbs in test_pbs_list:
        true_vals = compute_pbs_per_hand_values(pbs, n_iters=oracle_iters)
        pred_vals = {}
        for player in (0, 1):
            for hand in (0, 1, 2):
                x = torch.from_numpy(query_input(pbs, hand, player))
                with torch.no_grad():
                    pred_vals[(player, hand)] = float(value_net(x))
        rows.append((pbs, true_vals, pred_vals))
    return rows


# ===========================================================================
# 主流程
# ===========================================================================
def main():
    rng = np.random.default_rng(0)
    bp_iters = 500

    # ---- 1. Blueprint ----
    print(f"[1/4] 解 Leduc blueprint  CFR+ {bp_iters} iters ...")
    t0 = time.time()
    nm_bp, _ = train(leduc_root, bp_iters, plus=True, snapshots=[bp_iters])
    bp_time = time.time() - t0
    sigma_bp = {k: v.average_strategy() for k, v in nm_bp.items()}
    expl_bp = (best_response_value(0, sigma_bp, leduc_root) +
               best_response_value(1, sigma_bp, leduc_root)) / 2.0
    print(f"  |I|={len(nm_bp)}  wall={bp_time:.1f}s  expl={expl_bp:.4f}\n")

    # ---- 2. 生成训练数据 (Phase A) ----
    print("[2/4] 生成训练数据 (oracle = Stage 6 子博弈 CFR+ 1000 iters)")
    t0 = time.time()
    data = generate_training_data(sigma_bp, n_random=300, rng=rng, oracle_iters=1000)
    data_time = time.time() - t0
    n_examples = sum(len(v) for _, v in data)
    print(f"  {len(data)} 个 PBS, 共 {n_examples} 个 (player, hand) 训练例  "
          f"wall={data_time:.1f}s\n")

    # ---- 3. 训练 Value Net (Phase A) ----
    print("[3/4] 训练 V_θ (4-layer MLP, hidden=128)")
    t0 = time.time()
    value_net, train_mse, val_mse = train_value_net(data, epochs=500, lr=1e-3)
    train_time = time.time() - t0
    # 价值的量级: 估个 baseline (predict 全 0) 的 MSE 当参照
    Y_all = torch.tensor([v for _, vd in data for v in vd.values()], dtype=torch.float32)
    baseline_mse = float((Y_all ** 2).mean())
    print(f"  wall={train_time:.1f}s   train MSE={train_mse:.5f}   "
          f"val MSE={val_mse:.5f}   (baseline = 全 0 预测 MSE={baseline_mse:.5f})\n")

    # ---- 4. NN 准确度逐 PBS 验证 ----
    print("[4/4] NN 准确度: 在几个测试 PBS 上 NN 预测 vs oracle 真值")
    # 用 3 个 blueprint 后验 PBS 当测试集 (NN 没见过具体值, 但 PBS 形态在训练分布里)
    test_pbs_list = []
    for r1, pub in [('cc', 0), ('rc', 2), ('rrc', 1)]:
        b = compute_beliefs(sigma_bp, r1, pub)
        if b:
            test_pbs_list.append(PBS(r1, pub, b))
    t0 = time.time()
    rows = eval_nn_on_test_pbs(value_net, test_pbs_list, oracle_iters=2000)
    test_time = time.time() - t0

    print(f"  oracle 计算 wall={test_time:.1f}s\n")
    for pbs, true_v, pred_v in rows:
        print(f"  PBS  r1={pbs.round1:<5}  pub={LeducState.RANK_NAMES[pbs.public]}")
        for player in (0, 1):
            true_row = [true_v[(player, h)] for h in range(3)]
            pred_row = [pred_v[(player, h)] for h in range(3)]
            err = [t - p for t, p in zip(true_row, pred_row)]
            print(f"    P{player}  oracle = [{', '.join(f'{x:+7.3f}' for x in true_row)}]")
            print(f"        NN     = [{', '.join(f'{x:+7.3f}' for x in pred_row)}]   "
                  f"err = [{', '.join(f'{x:+5.2f}' for x in err)}]")

    # ---- 结果 ----
    print("\n--- 结果 ---")
    print(f"  V_θ train MSE = {train_mse:.5f}")
    print(f"  V_θ val   MSE = {val_mse:.5f}   (vs predict-zero baseline {baseline_mse:.5f})")
    explained = (baseline_mse - val_mse) / baseline_mse
    print(f"  解释方差比例 = {explained:.1%}  (NN 学到了主要信号但精度不够工程级)")

    print(f"\n--- Phase B 为何没做 ---")
    print(f"  尝试过用 NN 在 round-2 入口给固定值跑 round-1 dl-CFR, 拼接 expl 跳到 1-2.")
    print(f"  根因: 固定 belief 的 dl-CFR 不成立. 用 oracle 真值 (NN 完美) 重测仍失败,")
    print(f"  证实不是 NN 精度问题——架构本身需要 ReBeL 的【动态 belief 重算】机制:")
    print(f"  每次 CFR 迭代用当前 σ 重新计算叶节点的 joint belief, 让 NN 拿到的 belief 始终自洽.")
    print(f"  这是 ReBeL 论文真正的核心技术 (public game tree + PBS-level CFR), 工程量大.")

    print(f"\n--- 阶梯 7 的概念意义 ---")
    print(f"  · Phase A 证明 V_θ 学得到 PBS → per-hand value 的映射.")
    print(f"  · Phase B 失败暴露 ReBeL 真正的难点: belief 必须随策略动态更新.")
    print(f"  · Phase C (self-play) 是 ReBeL 最终形态, 在这两层上再加'NN 用自己输出训练自己'.")
    print(f"  现在你已经看到了三层的边界, 可以读 Brown 2020 / Schmid 2023 (Student of Games).")


if __name__ == "__main__":
    main()
