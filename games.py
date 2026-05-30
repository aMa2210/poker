"""
games.py
========
ROADMAP 阶梯 2：抽出通用博弈接口（OpenSpiel 风格简化版），让 CFR 与具体博弈解耦。

State 接口（duck-typed，不强制继承）：
    NUM_PLAYERS: 类属性，本项目恒为 2
    is_terminal() -> bool
    is_chance()   -> bool                       # True 表示当前节点是 chance（发牌等）
    current_player() -> int                     # 0 或 1，仅 decision 节点有意义
    legal_actions() -> tuple                    # 仅 decision 节点；action ID 任意 hashable
    chance_outcomes() -> list[(action, prob)]   # 仅 chance 节点
    information_state(player) -> str            # CFR 信息集 key（玩家"看到"的信息）
    returns() -> list[float]                    # 仅 terminal；两玩家收益，和为 0
    child(action) -> State                      # 后继状态（不可变；新建一个）
    depth() -> int                              # 已采取的动作数（chance 不计）；BR 拓扑排序用

实现：
    KuhnState  —— Kuhn poker，ROADMAP 阶梯 0/1 反复打的玩具
    LeducState —— Leduc Hold'em：6 张牌、两轮下注、有公共牌；阶梯 2/3 的标准 benchmark
"""

# ===========================================================================
# KuhnState
# ===========================================================================
class KuhnState:
    """Kuhn poker：3 张牌 {1=J,2=Q,3=K}，单轮下注；细节见 kuhn_cfr.py 顶部。"""
    NUM_PLAYERS = 2
    LEGAL = ('p', 'b')   # pass, bet  （pass 同时表示 check / fold；bet 同时表示 bet / call）

    __slots__ = ('cards', 'history')

    def __init__(self, cards=None, history=""):
        self.cards = cards        # (c0, c1) ∈ {1,2,3}² 且 c0 ≠ c1；None 表示未发牌
        self.history = history    # 行动串，例如 "pb"

    def is_terminal(self):
        if self.cards is None:
            return False
        h = self.history
        if h.endswith('p') and len(h) >= 2:   # "pp" 摊牌；或 "bp"/"pbp" 弃牌
            return True
        if h.endswith('bb'):                   # 跟注摊牌
            return True
        return False

    def is_chance(self):
        return self.cards is None

    def current_player(self):
        return len(self.history) % 2

    def legal_actions(self):
        return self.LEGAL

    def chance_outcomes(self):
        return [((a, b), 1 / 6) for a in (1, 2, 3) for b in (1, 2, 3) if a != b]

    def information_state(self, player):
        return str(self.cards[player]) + self.history

    def returns(self):
        c = self.cards
        h = self.history
        if h == "pp":
            return [1, -1] if c[0] > c[1] else [-1, 1]
        if h.endswith('p'):                    # 有人下注、对手弃牌
            loser = (len(h) - 1) % 2
            return [-1, 1] if loser == 0 else [1, -1]
        # "bb" 或 "pbb"：跟注摊牌
        return [2, -2] if c[0] > c[1] else [-2, 2]

    def child(self, action):
        if self.cards is None:
            return KuhnState(cards=action, history="")
        return KuhnState(cards=self.cards, history=self.history + action)

    def depth(self):
        return len(self.history)


def kuhn_root():
    return KuhnState()


# ===========================================================================
# LeducState
# ===========================================================================
class LeducState:
    """
    Leduc Hold'em（OpenSpiel 标准小变体）：
      6 张牌（2J 2Q 2K，本实现按 rank 折叠成 9 个发牌结果），各家底注 1。
      两轮下注：第一轮 bet size = 2，第二轮 = 4，每轮最多 2 次 raise。
      第一轮结束后翻一张公共牌；摊牌时与公共牌成对者获胜，否则比 private rank。

    动作编码（OpenSpiel 风格）：'f' = fold, 'c' = check/call, 'r' = bet/raise。
    """
    NUM_PLAYERS = 2
    RANK_NAMES = ('J', 'Q', 'K')
    BET_SIZE = (2, 4)        # 第一轮 / 第二轮
    MAX_RAISES = 2

    __slots__ = ('private', 'public', 'round1', 'round2')

    def __init__(self, private=None, public=None, round1="", round2=""):
        self.private = private    # (r0, r1) 私牌 rank；None 表示未发
        self.public = public      # 公共牌 rank；None 表示未发
        self.round1 = round1      # 第一轮动作串
        self.round2 = round2      # 第二轮动作串

    # ---- 本轮状态判断 ----
    @staticmethod
    def _round_status(rh):
        """'fold' = 有人弃牌；'ended' = 双方过 / 跟注，本轮自然结束；'progress' = 还在下注"""
        if rh.endswith('f'):
            return 'fold'
        if len(rh) >= 2 and rh.endswith('c'):
            return 'ended'
        return 'progress'

    @staticmethod
    def _legal_round_actions(rh):
        raises = rh.count('r')
        if not rh or rh[-1] == 'c':           # 无未跟下注（开局或对手 check）
            acts = ['c']
            if raises < LeducState.MAX_RAISES:
                acts.append('r')
            return tuple(acts)
        # 最后一手是 'r'，有未跟下注
        acts = ['f', 'c']
        if raises < LeducState.MAX_RAISES:
            acts.append('r')
        return tuple(acts)

    @staticmethod
    def _round_committed(rh, bet):
        """返回本轮每家的下注额 [c0, c1]。"""
        c = [0, 0]
        actor = 0
        high = 0
        for a in rh:
            if a == 'c':
                c[actor] = high              # 跟注：补到当前最高
            elif a == 'r':
                c[actor] = high + bet        # 加注：跟齐再加一个 bet
                high = c[actor]
            # 'f' 不动
            actor = 1 - actor
        return c

    def _total_committed(self):
        """两家累计总投入（含底注）。"""
        c = [1, 1]
        if self.private is not None and self.round1:
            r1 = self._round_committed(self.round1, self.BET_SIZE[0])
            c[0] += r1[0]; c[1] += r1[1]
        if self.public is not None and self.round2:
            r2 = self._round_committed(self.round2, self.BET_SIZE[1])
            c[0] += r2[0]; c[1] += r2[1]
        return c

    # ---- 接口实现 ----
    def is_terminal(self):
        if self.private is None:
            return False
        r1s = self._round_status(self.round1)
        if r1s == 'fold':
            return True
        if r1s == 'progress':
            return False
        # 第一轮自然结束
        if self.public is None:
            return False                      # 等待公共牌 chance
        r2s = self._round_status(self.round2)
        return r2s in ('fold', 'ended')

    def is_chance(self):
        if self.private is None:
            return True                       # 发私牌
        if self._round_status(self.round1) == 'ended' and self.public is None:
            return True                       # 翻公共牌
        return False

    def current_player(self):
        # is_chance / is_terminal 已挡掉非 decision 情形
        # 关键：标准 Leduc 规则——P0 在【每一轮】都先手；
        # 所以 round 2 的玩家用 round2 长度算，不能用 round1 长度（否则 round1='crc' 这种奇数长度的局面会让 P1 错误先手）
        if self.public is None:
            return len(self.round1) % 2
        return len(self.round2) % 2

    def legal_actions(self):
        if self.public is None:
            return self._legal_round_actions(self.round1)
        return self._legal_round_actions(self.round2)

    def chance_outcomes(self):
        if self.private is None:
            # 9 个 rank 对，权重按 6 张牌（2 of each）做有序抽样：
            # 同 rank：2*(2-1)=2；不同 rank：2*2=4；总和 30
            outcomes = []
            for r0 in range(3):
                for r1 in range(3):
                    n0 = 2
                    n1 = 2 - (1 if r0 == r1 else 0)
                    outcomes.append(((r0, r1), n0 * n1 / 30.0))
            return outcomes
        # 公共牌：从剩 4 张里抽，按 rank 计数
        counts = [2, 2, 2]
        counts[self.private[0]] -= 1
        counts[self.private[1]] -= 1
        return [(k, counts[k] / 4.0) for k in range(3) if counts[k] > 0]

    def information_state(self, player):
        priv = self.RANK_NAMES[self.private[player]] if self.private is not None else '?'
        pub = self.RANK_NAMES[self.public] if self.public is not None else '?'
        return f"{priv}|{pub}|{self.round1}/{self.round2}"

    def returns(self):
        c = self._total_committed()
        r1s = self._round_status(self.round1)
        if r1s == 'fold':
            loser = (len(self.round1) - 1) % 2
            winner = 1 - loser
        else:
            r2s = self._round_status(self.round2)
            if r2s == 'fold':
                loser = (len(self.round2) - 1) % 2
                winner = 1 - loser
            else:
                # 摊牌
                p0, p1, pub = self.private[0], self.private[1], self.public
                p0_pair = (p0 == pub)
                p1_pair = (p1 == pub)
                if p0_pair and not p1_pair:
                    winner = 0
                elif p1_pair and not p0_pair:
                    winner = 1
                elif p0 > p1:
                    winner = 0
                elif p1 > p0:
                    winner = 1
                else:
                    return [0.0, 0.0]         # 平分底池（同 rank 都不成对）
        # 赢家拿走输家的全部投入
        if winner == 0:
            return [float(c[1]), float(-c[1])]
        return [float(-c[0]), float(c[0])]

    def child(self, action):
        if self.private is None:
            return LeducState(private=action, public=None, round1="", round2="")
        r1s = self._round_status(self.round1)
        if r1s == 'progress':
            return LeducState(private=self.private, public=None,
                              round1=self.round1 + action, round2="")
        # 第一轮已结束（call 或 fold 已经在 is_terminal 拦截了 fold）
        if self.public is None:
            return LeducState(private=self.private, public=action,
                              round1=self.round1, round2="")
        return LeducState(private=self.private, public=self.public,
                          round1=self.round1, round2=self.round2 + action)

    def depth(self):
        return len(self.round1) + len(self.round2)


def leduc_root():
    return LeducState()
