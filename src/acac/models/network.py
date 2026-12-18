"""方策・価値ネットワーク。

構成は docs/rl-design.md の「ネットワーク」。観測は agents/obs_spec の形を collate でテンソルにしたもの。
Critic は学習時だけ使い、特権情報(シミュレータ内部の情報)の形は引数で受け取る。
"""

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.distributions import Beta, Categorical
from torch.nn import functional as F

from ..agents import obs_spec as spec

# 選べない射撃目標の logit。-inf だと softmax や entropy の計算で NaN になる
ILLEGAL_LOGIT = -1e9
# Beta 分布の log prob で、0 と 1 ちょうどの値を避ける幅
BETA_EPS = 1e-6


@dataclass
class ModelConfig:
    """ネットワークの大きさ。

    Attributes:
        d_model: token の次元。
        num_heads: attention のヘッド数。
        ffn_dim: FFN の中間の次元。
        encoder_layers: State Encoder の層数。
        decoder_layers: Query Decoder の層数。
        critic_layers: 特権情報の Encoder の層数。
        yaw_bins: 旋回率の選択肢の数。-1〜+1 を等間隔に分ける(奇数なら 0 を含む)。
        privileged_dims: 特権情報の種類ごとの特徴量の数。空なら Critic を作らない。
        range_mask: 目標が今の速度のまま飛び続けたときの射程(Rmax)の外にいる航跡を、射撃目標に
            選べなくする(観測の ``target_in_range``)。射程の外からの発射は当たりにくく(約6〜8%)、
            それで序盤に弾を撃ち尽くして引き分けになっていた。
        memory_size: 機体ごとの記憶(LSTM の隠れ状態)の次元。0 なら記憶を持たない。観測は1時点だけで、
            レーダの覆域の外に出た敵や、確率的な探知で一時的に見えなくなった敵を覚えていられないため。
        fire_rnorm_max: 自機から見た rNorm(航跡の token の ``rnorm_<自機>``)がこの値以上の航跡を
            撃たない。消した選択肢の確率は「撃たない」にまとめる(logsumexp)。射程の mask のように
            残りの選択肢へ配り直すと、モデルが選ばない別の航跡を撃ってしまうため。rNorm は相手が
            背を向けたときの射程(RTail)で 0、こちらを向いたときの射程(RHead)で 1。None なら使わない。
        memory_action: 前の時刻の自機の行動(旋回率の選択肢・加減速・撃ったか)を、query につなげて
            LSTM の入力にする。
            行動は確率的に選ぶので、どれが選ばれたかは観測からも記憶からも分からない。機体の応答の
            遅れの間は、向きや速度からも命令が分からない。記憶を持つときだけ使える。
    """

    d_model: int = 128
    num_heads: int = 4
    ffn_dim: int = 512
    encoder_layers: int = 3
    decoder_layers: int = 2
    critic_layers: int = 2
    yaw_bins: int = 21
    privileged_dims: dict[str, int] = field(default_factory=dict)
    range_mask: bool = False
    memory_size: int = 0
    memory_action: bool = False
    fire_rnorm_max: float | None = None

    @property
    def action_features(self) -> int:
        """前の時刻の行動の特徴量の数(旋回率の選択肢の one-hot、加減速、撃ったか)。"""
        return self.yaw_bins + 2


@dataclass
class PolicyOutput:
    """ネットワークの出力。

    Attributes:
        yaw: (B, 機体, 旋回率の選択肢)。旋回率の logit。
        accel: (B, 機体, 2)。加減速の Beta 分布の (α, β)。
        target: (B, 機体, 射撃目標)。射撃目標の logit。選べない選択肢は ILLEGAL_LOGIT。
        value: (B,)。陣営の価値。特権情報を渡したときだけ入る。
        state: (B, 2, 機体, memory_size)。次の時刻に渡す記憶(LSTM の h と c)。記憶を持つときだけ入る。
            系列で計算したときは、各系列の最後の時刻の後の記憶。``memory_action`` のときは3行目に
            前の時刻の行動を持ち (B, 3, 機体, memory_size)、1時刻だけ進めたときは行動を選んだ後に
            ``PolicyNetwork.with_action`` で書き込む。
    """

    yaw: torch.Tensor
    accel: torch.Tensor
    target: torch.Tensor
    value: torch.Tensor | None = None
    state: torch.Tensor | None = None


def _leaves(tree, prefix=()):
    if isinstance(tree, dict):
        for key, value in tree.items():
            yield from _leaves(value, (*prefix, key))
    else:
        yield prefix, tree


def to_device(tree, device: torch.device | str = "cpu"):
    """numpy 配列を葉に持つ辞書を、同じ構造のテンソルの辞書にする。

    GPU に送るときは、配列を型ごとに1つにつなげてから送る。小さい配列を1つずつ送ると、
    送る回数ぶんの待ち時間がかかるため(rollout の推論で、送る時間の大半がこれだった)。

    Args:
        tree: numpy 配列を葉に持つ(入れ子の)辞書。
        device: テンソルを置くデバイス。

    Returns:
        同じ構造のテンソルの辞書。
    """
    leaves = list(_leaves(tree))
    device = torch.device(device)
    if device.type == "cpu":
        tensors = {path: torch.from_numpy(np.ascontiguousarray(a)) for path, a in leaves}
    else:
        tensors = {}
        by_dtype: dict[np.dtype, list] = {}
        for path, array in leaves:
            by_dtype.setdefault(array.dtype, []).append((path, array))
        for group in by_dtype.values():
            flat = np.concatenate([a.reshape(-1) for _, a in group])
            sent = torch.from_numpy(flat).to(device)
            offset = 0
            for path, array in group:
                tensors[path] = sent[offset : offset + array.size].view(array.shape)
                offset += array.size

    def build(node, prefix=()):
        if isinstance(node, dict):
            return {k: build(v, (*prefix, k)) for k, v in node.items()}
        return tensors[prefix]

    return build(tree)


def collate(observations: list[dict], device: torch.device | str = "cpu") -> dict:
    """観測のリストを、バッチの次元を付けたテンソルの辞書にする。

    Args:
        observations: TokenAgent.makeObs が返した観測のリスト。
        device: テンソルを置くデバイス。

    Returns:
        観測と同じ構造で、各配列を (B, ...) のテンソルにしたもの。
    """

    stack = np.stack
    extra = {}
    if "forced" in observations[0]:
        extra["forced"] = stack([o["forced"] for o in observations])
    return to_device(
        {
            **extra,
            "tokens": {
                name: stack([o["tokens"][name] for o in observations]) for name in spec.TOKEN_SPECS
            },
            "masks": {
                name: stack([o["masks"][name] for o in observations]) for name in spec.TOKEN_SPECS
            },
            "legal_target": stack([o["legal_target"] for o in observations]),
            "fighter_valid": stack([o["fighter_valid"] for o in observations]),
            # target_in_range を持たない観測(この項目を足す前の BC の教師データなど)は全部射程内
            "target_in_range": stack(
                [o.get("target_in_range", np.ones_like(o["legal_target"])) for o in observations]
            ),
        },
        device,
    )


_RNORM_FEATURES = [spec.TOKEN_SPECS["track"].index(f"rnorm_{i}") for i in range(spec.NUM_FIGHTERS)]


def _fold_far_targets(
    target: torch.Tensor, legal: torch.Tensor, tracks: torch.Tensor, rnorm_max: float
) -> torch.Tensor:
    """rNorm が rnorm_max 以上の射撃目標の確率を、「撃たない」(列0)にまとめる。

    Args:
        target: (B, 機体, 射撃目標) の logit。選べない選択肢は ILLEGAL_LOGIT 済み。
        legal: target と同じ形の、選べる選択肢の mask。
        tracks: (B, 航跡, 特徴量) の航跡の token。
        rnorm_max: これ以上の rNorm の航跡を撃たない。

    Returns:
        遠い航跡の logit を ILLEGAL_LOGIT にし、その確率を列0に足した logit。
    """
    rnorm = tracks[..., _RNORM_FEATURES].transpose(1, 2)  # (B, 機体, 航跡)
    far = legal[..., 1:] & (rnorm >= rnorm_max)
    illegal = torch.full_like(target[..., 1:], ILLEGAL_LOGIT)
    folded = torch.logsumexp(
        torch.cat([target[..., :1], torch.where(far, target[..., 1:], illegal)], dim=-1),
        dim=-1,
        keepdim=True,
    )
    return torch.cat([folded, torch.where(far, illegal, target[..., 1:])], dim=-1)


class TokenEmbedding(nn.Module):
    """token の種類ごとに線形層で埋め込み、種類の埋め込みを足して1列に並べる。

    枠ごとの位置の埋め込みは付けない(枠の並び順に意味を持たせないため)。

    Args:
        dims: token の種類ごとの特徴量の数。この順に並べる。
        d_model: 埋め込みの次元。
    """

    def __init__(self, dims: dict[str, int], d_model: int):
        super().__init__()
        self.names = list(dims)
        self.linears = nn.ModuleDict({name: nn.Linear(dim, d_model) for name, dim in dims.items()})
        self.types = nn.ParameterDict(
            {name: nn.Parameter(torch.randn(d_model) * 0.02) for name in dims}
        )

    def forward(self, tokens: dict, masks: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """埋め込む。

        Args:
            tokens: 種類ごとの (B, 枠, 特徴量)。
            masks: 種類ごとの (B, 枠) の bool。

        Returns:
            (B, 枠の合計, d_model) の埋め込みと、(B, 枠の合計) の有効な枠の mask。
        """
        embedded = [self.linears[n](tokens[n].float()) + self.types[n] for n in self.names]
        return torch.cat(embedded, dim=1), torch.cat([masks[n] for n in self.names], dim=1)


def _encoder(config: ModelConfig, layers: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        config.d_model,
        config.num_heads,
        config.ffn_dim,
        dropout=0.0,
        batch_first=True,
        norm_first=True,
    )
    # norm_first のときは nested tensor の高速化が使えない(使うと警告が出る)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class DecoderLayer(nn.Module):
    """Query Decoder の1層。query どうしの self-attention、memory への cross-attention、FFN。

    Args:
        config: ネットワークの大きさ。
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        d = config.d_model
        self.norm_self = nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, config.num_heads, batch_first=True)
        self.norm_cross = nn.LayerNorm(d)
        self.cross_attn = nn.MultiheadAttention(d, config.num_heads, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, config.ffn_dim), nn.GELU(), nn.Linear(config.ffn_dim, d)
        )

    def forward(self, query, query_pad, memory, memory_pad):
        """1層分進める。

        Args:
            query: (B, 機体, d_model)。
            query_pad: (B, 機体) の bool。True の query は他の query から参照されない。
            memory: (B, 枠, d_model)。
            memory_pad: (B, 枠) の bool。True の枠は参照されない。

        Returns:
            (B, 機体, d_model)。
        """
        x = self.norm_self(query)
        query = query + self.self_attn(x, x, x, key_padding_mask=query_pad, need_weights=False)[0]
        x = self.norm_cross(query)
        query = (
            query
            + self.cross_attn(x, memory, memory, key_padding_mask=memory_pad, need_weights=False)[0]
        )
        return query + self.ffn(self.norm_ffn(query))


def _mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


def _masked_mean(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    weight = valid.unsqueeze(-1).to(x.dtype)
    return (x * weight).sum(1) / weight.sum(1).clamp(min=1.0)


class PolicyNetwork(nn.Module):
    """方策・価値ネットワーク。

    Args:
        config: ネットワークの大きさ。
    """

    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config = config or ModelConfig()
        d = config.d_model
        self.embedding = TokenEmbedding({s.name: s.dim for s in spec.TOKENS}, d)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.encoder = _encoder(config, config.encoder_layers)
        self.encoder_norm = nn.LayerNorm(d)

        # [CLS] の後ろに obs_spec.TOKENS の順で並ぶので、own と track の位置を求めておく
        offsets, start = {}, 1
        for s in spec.TOKENS:
            offsets[s.name] = slice(start, start + s.max_count)
            start += s.max_count
        self.own_slice, self.track_slice = offsets["own"], offsets["track"]

        self.query_proj = nn.Linear(d, d)
        self.memory_cell = None
        # 前の時刻の行動を、query につなげて LSTM の入力にする(記憶を持つときだけ)
        self.remembers_action = config.memory_size > 0 and config.memory_action
        if self.remembers_action and config.memory_size < config.action_features:
            raise ValueError("前の行動を入れるには memory_size が行動の特徴量の数以上であること")
        if config.memory_size > 0:
            # 機体ごとの query を LSTM に通し、出力を query に足す。足す線形層を0で初期化するので、
            # 記憶を持たないネットワークの重みを読み込んだ直後は、記憶がないときと出力が一致する
            inputs = d + (config.action_features if self.remembers_action else 0)
            self.memory_cell = nn.LSTMCell(inputs, config.memory_size)
            self.memory_out = nn.Linear(config.memory_size, d)
            nn.init.zeros_(self.memory_out.weight)
            nn.init.zeros_(self.memory_out.bias)
        self.decoder = nn.ModuleList(DecoderLayer(config) for _ in range(config.decoder_layers))
        self.decoder_norm = nn.LayerNorm(d)

        # 旋回率は選択肢、加減速は Beta 分布。旋回率の教師(BenchMark)は「まっすぐ」と「左右いっぱい」
        # に集中していて、山が1つの Beta 分布では表せなかった(docs/rl-design.md の BC)
        self.yaw_head = _mlp(d, d, config.yaw_bins)
        self.accel_head = _mlp(d, d, 2)
        self.no_fire_head = _mlp(d, d, 1)
        self.pointer_query = nn.Linear(d, d)
        self.pointer_key = nn.Linear(d, d)

        self.privileged_embedding = None
        if config.privileged_dims:
            self.privileged_embedding = TokenEmbedding(config.privileged_dims, d)
            self.privileged_encoder = _encoder(config, config.critic_layers)
            self.privileged_norm = nn.LayerNorm(d)
            self.value_head = _mlp(3 * d, d, 1)

    def initial_state(self, batch: int, device=None) -> torch.Tensor | None:
        """試合の始めの記憶(ゼロ)。

        Args:
            batch: バッチの大きさ。
            device: テンソルを置くデバイス。

        Returns:
            (batch, 2, 機体, memory_size) のゼロ(前の行動を持つときは (batch, 3, …))。記憶を
            持たないときは None。
        """
        if self.memory_cell is None:
            return None
        rows = 3 if self.remembers_action else 2
        return torch.zeros(batch, rows, spec.NUM_FIGHTERS, self.config.memory_size, device=device)

    def action_features(self, action: dict[str, torch.Tensor]) -> torch.Tensor:
        """行動を、LSTM に入れる特徴量にする。

        射撃目標の番号は入れない。航跡の枠の並びは時刻ごとに変わり、番号の意味が保てないため。

        Args:
            action: ``sample`` が返した形の行動(``yaw``、``motion``、``target``)。

        Returns:
            (…, 機体, action_features)。
        """
        yaw = F.one_hot(action["yaw"].long(), self.config.yaw_bins).float()
        accel = action["motion"][..., 1:2].float()
        fired = (action["target"] != 0).float().unsqueeze(-1)
        return torch.cat([yaw, accel, fired], dim=-1)

    def with_action(self, state: torch.Tensor, action: dict[str, torch.Tensor]) -> torch.Tensor:
        """次の時刻に渡す記憶に、選んだ行動を書き込む。

        Args:
            state: ``forward`` が返した記憶 (B, 3, 機体, memory_size)。
            action: その出力から ``sample`` で選んだ行動。

        Returns:
            3行目の先頭に行動の特徴量を入れた記憶。前の行動を持たないネットワークでは state のまま。
        """
        if not self.remembers_action:
            return state
        state = state.clone()
        features = self.action_features(action).to(state.dtype)
        state[:, 2] = 0.0
        state[:, 2, :, : features.shape[-1]] = features
        return state

    def _remember(
        self,
        query: torch.Tensor,
        state: torch.Tensor | None,
        sequence_length: int | None,
        actions: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """query を LSTM に通して記憶を更新し、記憶の出力を足した query を返す。

        Args:
            query: (N, 機体, d_model)。系列のときは N = 系列の数 × sequence_length で、各系列の
                時刻が連続して並ぶ。
            state: (系列の数, 2, 機体, memory_size)。None ならゼロ。前の行動を持つときは3行目が
                系列の最初の時刻の前の行動。
            sequence_length: 系列の長さ。None なら1時刻だけ進める。
            actions: 系列の各時刻で選んだ行動(query と同じ並び)。前の行動を持つネットワークで
                系列を流すとき、2時刻目からの前の行動に使う。

        Returns:
            記憶を足した query と、最後の時刻の後の記憶。
        """
        steps = sequence_length or 1
        count, fighters, d = query.shape[0] // steps, query.shape[1], query.shape[2]
        if state is None:
            state = self.initial_state(count, query.device)
        h = state[:, 0].reshape(count * fighters, -1).to(query.dtype)
        c = state[:, 1].reshape(count * fighters, -1).to(query.dtype)
        sequence = query.view(count, steps, fighters, d)
        inputs = sequence
        last_action = None
        if self.remembers_action:
            width = self.config.action_features
            previous = state[:, 2, :, :width].to(query.dtype).unsqueeze(1)
            if steps > 1:
                if actions is None:
                    raise ValueError("前の行動を持つネットワークで系列を流すには actions が要る")
                taken = self.action_features(actions).to(query.dtype)
                taken = taken.view(count, steps, fighters, width)
                previous = torch.cat([previous, taken[:, :-1]], dim=1)
                last_action = taken[:, -1]
            inputs = torch.cat([sequence, previous], dim=-1)
        outputs = []
        for t in range(steps):
            h, c = self.memory_cell(inputs[:, t].reshape(count * fighters, -1), (h, c))
            outputs.append(h.view(count, fighters, -1))
        hidden = torch.stack(outputs, dim=1).reshape(count * steps, fighters, -1)
        rows = [h.view(count, fighters, -1), c.view(count, fighters, -1)]
        if self.remembers_action:
            # 1時刻だけ進めたときは、行動を選んだ後に with_action で書き込む
            row = torch.zeros_like(rows[0])
            if last_action is not None:
                row[..., : last_action.shape[-1]] = last_action
            rows.append(row)
        return query + self.memory_out(hidden), torch.stack(rows, dim=1)

    def forward(
        self,
        obs: dict,
        privileged: dict | None = None,
        detach_value_input: bool = False,
        state: torch.Tensor | None = None,
        sequence_length: int | None = None,
        actions: dict[str, torch.Tensor] | None = None,
    ) -> PolicyOutput:
        """観測から行動の分布のパラメータと価値を出す。

        Args:
            obs: collate した観測。
            privileged: 特権情報。``tokens`` と ``masks`` を持ち、それぞれ種類ごとの
                (B, 枠, 特徴量) と (B, 枠)。None なら価値を出さない。
            detach_value_input: True なら、価値の計算に使う State Encoder の出力を切り離す。
                価値の損失の勾配が Actor と共有の Encoder に流れなくなる(価値のウォームアップ用)。
            state: 前の時刻の記憶 (系列の数, 2, 機体, memory_size)。None ならゼロ(試合の始め)。
                記憶を持たないネットワークでは無視する。
            sequence_length: 観測を系列として扱うときの長さ。観測は系列ごとに時刻順に並べ、
                B = 系列の数 × sequence_length にする。None なら各観測を1時刻として扱う。
            actions: 観測と同じ並びの、各時刻で選んだ行動。前の行動を持つネットワークで系列を
                流すときに要る(``_remember``)。

        Returns:
            行動の分布のパラメータと価値。

        Raises:
            ValueError: Critic を作っていないのに特権情報を渡した場合。
        """
        x, valid = self.embedding(obs["tokens"], obs["masks"])
        batch = x.shape[0]
        x = torch.cat([self.cls.expand(batch, -1, -1), x], dim=1)
        valid = torch.cat([valid.new_ones(batch, 1), valid], dim=1)
        memory = self.encoder_norm(self.encoder(x, src_key_padding_mask=~valid))

        fighter_valid = obs["fighter_valid"]
        # 全機が撃墜されていると key が空になり NaN になるので、そのときは mask しない
        query_pad = ~fighter_valid & fighter_valid.any(dim=1, keepdim=True)
        query = self.query_proj(memory[:, self.own_slice])
        new_state = None
        if self.memory_cell is not None:
            query, new_state = self._remember(query, state, sequence_length, actions)
        for layer in self.decoder:
            query = layer(query, query_pad, memory, ~valid)
        query = self.decoder_norm(query)

        # 混合精度でも、mask(-1e9 は float16 の範囲外)と分布の計算は float32 で行う
        yaw = self.yaw_head(query).float()
        accel = nn.functional.softplus(self.accel_head(query).float()) + 1.0

        keys = self.pointer_key(memory[:, self.track_slice])
        pointer = torch.einsum("bfd,btd->bft", self.pointer_query(query), keys)
        pointer = pointer / math.sqrt(self.config.d_model)
        target = torch.cat([self.no_fire_head(query), pointer], dim=-1).float()
        legal = obs["legal_target"]
        if self.config.range_mask and "target_in_range" in obs:
            # 列0(撃たない)は target_in_range でも真なので、選べる選択肢は必ず残る
            legal = legal & obs["target_in_range"]
        target = torch.where(legal, target, torch.full_like(target, ILLEGAL_LOGIT))
        if self.config.fire_rnorm_max is not None:
            target = _fold_far_targets(
                target, legal, obs["tokens"]["track"], self.config.fire_rnorm_max
            )

        value = None
        if privileged is not None:
            if self.privileged_embedding is None:
                raise ValueError("privileged_dims を指定していないので Critic がない")
            p, p_valid = self.privileged_embedding(privileged["tokens"], privileged["masks"])
            p = self.privileged_norm(self.privileged_encoder(p, src_key_padding_mask=~p_valid))
            shared = memory.detach() if detach_value_input else memory
            features = torch.cat(
                [shared[:, 0], _masked_mean(shared, valid), _masked_mean(p, p_valid)], dim=-1
            )
            value = self.value_head(features).squeeze(-1).float()
        return PolicyOutput(yaw=yaw, accel=accel, target=target, value=value, state=new_state)


def value_parameters(model: PolicyNetwork) -> list[nn.Parameter]:
    """Critic だけが使うパラメータ(特権情報の Encoder と価値の head)。

    Args:
        model: Critic を持つネットワーク。

    Returns:
        パラメータのリスト。

    Raises:
        ValueError: Critic を作っていない場合。
    """
    if model.privileged_embedding is None:
        raise ValueError("privileged_dims を指定していないので Critic がない")
    modules = [
        model.privileged_embedding,
        model.privileged_encoder,
        model.privileged_norm,
        model.value_head,
    ]
    return [p for m in modules for p in m.parameters()]


def yaw_values(bins: int, device=None) -> torch.Tensor:
    """旋回率の選択肢の値(-1〜+1 を等間隔)。

    Args:
        bins: 選択肢の数。
        device: テンソルを置くデバイス。

    Returns:
        (bins,) の値。
    """
    # linspace だと真ん中がちょうど 0 にならない(まっすぐ飛ぶ指令がずれる)ので、整数から作る
    steps = torch.arange(bins, device=device, dtype=torch.float32)
    return (2.0 * steps - (bins - 1)) / (bins - 1)


def yaw_index(yaw: torch.Tensor, bins: int) -> torch.Tensor:
    """-1〜+1 の旋回率を、最も近い選択肢の番号にする。

    Args:
        yaw: 旋回率。範囲外はクリップする。
        bins: 選択肢の数。

    Returns:
        yaw と同じ形の番号。
    """
    unit = (yaw.clamp(-1.0, 1.0) + 1.0) / 2.0
    return torch.round(unit * (bins - 1)).long()


def _categorical(logits: torch.Tensor) -> Categorical:
    # 入力の検査(既定で有効)は、推論1回ごとに無視できない時間がかかる。logits は常に有限
    return Categorical(logits=logits, validate_args=False)


def _accel_distribution(out: PolicyOutput) -> Beta:
    return Beta(out.accel[..., 0], out.accel[..., 1], validate_args=False)


def sample(out: PolicyOutput, deterministic: bool = False) -> dict[str, torch.Tensor]:
    """行動を選ぶ。

    Args:
        out: ネットワークの出力。
        deterministic: True なら、旋回率と射撃目標は最大の logit、加減速は分布の平均を選ぶ。

    Returns:
        ``motion`` (B, 機体, 2) の -1〜+1 の [旋回率, 加減速]、``yaw`` (B, 機体) の旋回率の選択肢の
        番号、``target`` (B, 機体) の射撃目標。
    """
    accel_dist = _accel_distribution(out)
    if deterministic:
        yaw = out.yaw.argmax(dim=-1)
        unit = accel_dist.mean
        target = out.target.argmax(dim=-1)
    else:
        yaw = _categorical(out.yaw).sample()
        unit = accel_dist.sample()
        target = _categorical(out.target).sample()
    yaw_value = yaw_values(out.yaw.shape[-1], out.yaw.device)[yaw]
    motion = torch.stack([yaw_value, unit * 2.0 - 1.0], dim=-1)
    return {"motion": motion, "yaw": yaw, "target": target}


def apply_forced(
    action: dict[str, torch.Tensor], forced: torch.Tensor | None, num_yaw: int
) -> dict[str, torch.Tensor]:
    """ルールが向きと加減速を決めた機体の行動を、実際に実行される値に置き換える。

    Args:
        action: sample が返した行動。
        forced: (B, 機体, 3) の [ルールが決めたか, yaw, accel]。None なら置き換えない。
        num_yaw: 旋回率の選択肢の数。

    Returns:
        置き換えた行動。``yaw`` はルールの値に最も近い選択肢の番号。
    """
    if forced is None:
        return action
    flag = forced[..., 0] > 0.5
    motion = torch.where(
        flag[..., None], forced[..., 1:3].to(action["motion"].dtype), action["motion"]
    )
    values = yaw_values(num_yaw, forced.device)
    nearest = (forced[..., 1, None] - values).abs().argmin(dim=-1)
    return {**action, "motion": motion, "yaw": torch.where(flag, nearest, action["yaw"])}


def _motion_valid(fighter_valid: torch.Tensor, forced: torch.Tensor | None) -> torch.Tensor:
    # 向きと加減速をルールが決めた機体は、モデルが選んでいないので確率と entropy に入れない
    return fighter_valid if forced is None else fighter_valid & (forced[..., 0] <= 0.5)


def log_prob(
    out: PolicyOutput,
    action: dict[str, torch.Tensor],
    fighter_valid: torch.Tensor,
    forced: torch.Tensor | None = None,
) -> torch.Tensor:
    """行動の log prob を、生存している機体の分だけ足す。

    旋回率は選択肢の番号(``yaw``)で、加減速は 0〜1 の Beta 分布の値として計算する(-1〜+1 への
    写像の定数項は省く。PPO の確率の比では打ち消し合う)。

    Args:
        out: ネットワークの出力。
        action: sample が返した形の行動(``motion`` の加減速と ``yaw``、``target`` を使う)。
        fighter_valid: (B, 機体) の bool。観測の時点で生存していた機体。
        forced: 観測の ``forced``。ルールが決めた機体は、射撃目標の分だけを足す。

    Returns:
        (B,) の log prob。
    """
    unit = ((action["motion"][..., 1] + 1.0) / 2.0).clamp(BETA_EPS, 1.0 - BETA_EPS)
    per_fighter = _accel_distribution(out).log_prob(unit)
    per_fighter = per_fighter + _categorical(out.yaw).log_prob(action["yaw"])
    per_fighter = per_fighter * _motion_valid(fighter_valid, forced).to(per_fighter.dtype)
    target = _categorical(out.target).log_prob(action["target"])
    return (per_fighter + target * fighter_valid.to(target.dtype)).sum(-1)


def entropy(
    out: PolicyOutput, fighter_valid: torch.Tensor, forced: torch.Tensor | None = None
) -> torch.Tensor:
    """行動の分布の entropy を、生存している機体の分だけ足す。

    Args:
        out: ネットワークの出力。
        fighter_valid: (B, 機体) の bool。

    Returns:
        (B,) の entropy。
    """
    per_fighter = _accel_distribution(out).entropy()
    per_fighter = per_fighter + _categorical(out.yaw).entropy()
    per_fighter = per_fighter * _motion_valid(fighter_valid, forced).to(per_fighter.dtype)
    target = _categorical(out.target).entropy()
    return (per_fighter + target * fighter_valid.to(target.dtype)).sum(-1)
