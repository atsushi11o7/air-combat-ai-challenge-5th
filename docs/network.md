# ネットワークの構造

`src/acac/models/network.py` の方策・価値ネットワークの構造。設計の方針は `docs/rl-design.md` の「ネットワーク」、観測の中身は同じ資料の「観測」を参照。

Kaggriculture の方策・価値ネットワーク([構成図](https://github.com/atsushi11o7/kaggriculture/blob/main/docs/writeup_images/policy_network_architecture_portrait_ja.svg))を、このコンペに当てはめたもの。

## 全体

B はバッチの大きさ。次元(128)と層の数は `ModelConfig` の既定値。

```mermaid
flowchart TB
    obs["観測<br>token 52個(7種類)+ mask"]

    subgraph actor["Actor(提出物に入る部分)"]
        emb["種類ごとの線形層 + 種類の埋め込み<br>→ (B, 52, 128)"]
        cls["[CLS]<br>学習するベクトル"]
        enc["State Encoder<br>Pre-LN Transformer ×3<br>無効な枠は key から外す"]
        mem["memory<br>(B, 53, 128)"]
        q["query 4個<br>自機 token の出力 → 線形層"]
        lstm["記憶 LSTM(機体ごと)<br>入力: query + 前の行動(つなげる)<br>記憶 (h, c) を次の時刻へ持ち越す"]
        act["行動をサンプリング"]
        dec["Query Decoder ×2"]
        yaw["旋回率 head<br>21択の logit<br>(B, 4, 21)"]
        accel["加減速 head<br>Beta の (α, β)<br>(B, 4, 2)"]
        nofire["撃たない head<br>logit 1個"]
        pointer["ポインタ<br>query と航跡 token の内積 5個"]
        target["射撃目標 6択<br>legal_target で mask<br>(B, 4, 6)"]
    end

    subgraph critic["Critic(学習時だけ)"]
        priv["特権情報<br>全10機・全誘導弾・両陣営のペナルティ"]
        penc["特権情報の Encoder ×2"]
        value["価値 head<br>陣営の価値1つ (B,)"]
    end

    obs --> emb --> enc
    cls --> enc
    enc --> mem
    mem -- "own の枠" --> q --> lstm --> dec
    mem -- "cross-attention" --> dec
    dec --> yaw
    dec --> accel
    dec --> nofire --> target
    dec --> pointer --> target
    yaw --> act
    accel --> act
    target --> act
    act -. "選んだ行動を次の時刻へ" .-> lstm
    mem -- "track の枠" --> pointer
    mem -- "[CLS] と平均" --> value
    priv --> penc -- "平均" --> value
```

| 部分 | Kaggriculture | このコンペ |
|---|---|---|
| 観測 token | 214個 + 学習する [CLS] | [CLS] + 52個(global 1、own 4、own_escort 1、track 5、missile 12、mws 8、irst 20) |
| 共有の State Encoder | Pre-LN Transformer ×4(128次元、4ヘッド、FFN 512) | Pre-LN Transformer ×3(128次元、4ヘッド、FFN 512) |
| 並列 Actor | query token 35個 → Query Decoder ×3 → 種類ごとの head | query token 4個(戦闘機1機に1つ)→ Query Decoder ×2 → 4機で共有の head |
| 非対称 Critic | [CLS] + memory の平均 + 内部の状態の Encoder(2層)+ マクロ特徴の MLP → 価値 | [CLS] + memory の平均 + 特権情報の Encoder(2層)→ 陣営の価値1つ。提出物には入れない |
| 実行時の逐次処理 | 植え付けの競合、在庫の更新などを逐次に解決 | 置かない(取り合う資源がない) |

## 入力の埋め込み

- token の種類ごとに線形層で128次元にし、種類の埋め込みを足す
- 枠ごとの位置の埋め込みは付けない。機体の並びはランダムで、IRST の並び順も使わないため。このため、IRST などの枠を並べ替えても出力は変わらない
- 先頭に学習するベクトル [CLS] を置く。観測の全体をまとめる役で、Critic が使う

## State Encoder

- Pre-LN の Transformer Encoder を3層(4ヘッド、FFN 512、dropout なし)。最後に LayerNorm
- 無効な枠(航跡がない、誘導弾が飛んでいないなど)は attention の key から外す。[CLS] と常に有効な枠(global、own、own_escort)があるので、key が空にはならない
- 出力を memory と呼ぶ。(B, 53, 128) で、並びは [CLS] の後に `obs_spec.TOKENS` の順

## Query Decoder

query は、各機の自機 token の memory を線形層に通したもの(4機で4個)。Decoder の各層は次の形(Pre-LN)。

```mermaid
flowchart TB
    qin["query (B, 4, 128)"]
    sa["LayerNorm → query どうしの self-attention<br>撃墜された機体の query は key から外す"]
    ca["LayerNorm → memory への cross-attention<br>無効な枠は key から外す"]
    ffn["LayerNorm → FFN(128 → 512 → 128、GELU)"]
    qout["query (B, 4, 128)"]
    qin --> sa -- "+ 残差" --> ca -- "+ 残差" --> ffn -- "+ 残差" --> qout
```

- self-attention で、機体どうしの役割の違い(誰がどの敵を狙うかなど)を調整する
- 全機が撃墜されると self-attention の key が空になり NaN になるので、そのときだけ mask を外す(出力は log prob で除くので使われない)
- 2層の後に LayerNorm

## 記憶(LSTM、任意)

機体ごとの query を Query Decoder に渡す前に LSTM に通す。観測は1時点だけなので、レーダの覆域(機首から±90度)の外に出た敵や、確率的な探知で一時的に見えなくなった敵を覚えていられないため。Encoder の出力の memory(上の図の (B, 53, 128))とは別物。

- 有無は `ModelConfig.memory_size` で決まる。0(既定)なら LSTM を持たず、記憶を入れる前のネットワークと同じ。BC と、記憶を入れる前の PPO のチェックポイントは0。PPO の学習では `memory.size`(`training/conf/ppo.yaml`、既定 128)で次元を指定して足す。再開では `last.pt` の構造のまま続ける
- 記憶を持つときは、旋回率・加減速・撃たない・射撃目標のどの head も、LSTM を通した query から出す。どの判断も、それまでの観測を踏まえたものになる。ただし航跡 token と Encoder は1時点の観測だけを見る(記憶を持つのは自機の query だけ)

```mermaid
flowchart LR
    prevh["t-1 の記憶 (h, c)"]
    preva["t-1 に選んだ行動 (23)"]
    q["query (128)"]
    cat["つなげる (151)"]
    lstm["LSTMCell<br>4機で共有、機体ごとに記憶"]
    out["線形層(0で初期化)"]
    add(("+"))
    dec["Query Decoder → 各 head"]
    sample["行動をサンプリング"]
    nexth["t+1 へ: 記憶 (h, c)"]
    nexta["t+1 へ: 選んだ行動"]
    preva --> cat
    q --> cat --> lstm
    prevh --> lstm
    lstm --> out --> add
    q --> add --> dec --> sample
    lstm -.-> nexth
    sample -.-> nexta
```

- 記憶は (B, 2, 4, memory_size) の h と c(前の行動を持つときは3行目に前の行動を入れて (B, 3, 4, memory_size))。試合の始めはゼロ
- 前の行動(`memory.action`、既定 true): 前の時刻に選んだ旋回率の選択肢の one-hot(21)・加減速(1)・撃ったか(1)を、query につなげて LSTM の入力にする。行動は確率的に選ぶので、どれが選ばれたかは観測からは分からないため。記憶の3行目に持ち回る(`PolicyNetwork.with_action`)
  - 射撃目標の番号は入れない(航跡の枠の並びは時刻ごとに変わり、番号の意味が保てない)
  - 学習の系列では、系列の頭は収集のときの記憶の3行目、2時刻目からはバッチの1つ前の行動を使う(`forward` の `actions`)。収集とずれると PPO の確率の比が狂う
- 記憶の出力を query に足す線形層を0で初期化する。記憶を持たないチェックポイントを読み込んだ直後は、記憶がないときと出力が一致する(`training.ppo.train.load_initial_model` の `memory_size`)
- Critic は記憶を使わない(特権情報で状態がほぼ分かるため)
- 推論では、`NeuralPolicy` と学習の `Learner` が `(枠, 試合)` ごとに記憶を持ち回る。枠はワーカーと Agent(学習では陣営)。同じ枠に別の試合の観測が来たら記憶ゼロからやり直す。提出物の `NeuralStandalonePolicy` は Agent の名前ごとに持ち、`reset`(試合の始め)で消す
- 学習では、軌跡を `sequence_length` ステップずつの系列に区切り、前に `burn_in` ステップを足して流す(`training.ppo.buffer.make_sequences`)。burn-in は記憶を作り直すためのもので、損失には入れない。ただし勾配は止めないので、後ろの系列の損失から記憶を通って burn-in の区間まで流れる(記憶が前の情報を持ち越すことを、最大 `burn_in + sequence_length` ステップ遡って学べる)。系列の頭の記憶は収集のときのものを使う(収集では系列の頭になるステップの記憶だけを残す)
- 記憶の入出力を CUDA Graphs に載せていないので、記憶を持つネットワークの収集では CUDA Graphs を使わない

## head(出力)

head の重みは4機で共有する。初期配置で各機を置く順番は陣営ごとにランダムなので、「1番機」などに固有の役割はない。共有なら4機分の経験を1つの head で学べる。

| 出力 | 作り方 | 形 |
|---|---|---|
| 旋回率 | MLP で -1〜+1 を 0.1 刻みにした21択の logit を出す(`yaw_bins`) | `yaw` (B, 4, 21) |
| 加減速 | MLP で (α, β) を出す。softplus + 1 で1以上にする(分布の山を1つにする) | `accel` (B, 4, 2) |
| 射撃目標 | 「撃たない」の logit(MLP)と、ポインタ5つを並べた6択。`legal_target` で選べない選択肢は -1e9。`range_mask` が有効なら、`target_in_range` が偽の選択肢も -1e9。`fire_rnorm_max` を指定すると、自機から見た rNorm がその値以上の航跡の確率を「撃たない」にまとめる(logsumexp) | `target` (B, 4, 6) |
| 価値 | 下の Critic | `value` (B,)。特権情報を渡したときだけ |

- ポインタは、query と航跡 token の memory をそれぞれ線形層に通し、内積を √128 で割ったもの。航跡の枠を並べ替えると、logit も同じ順に並べ替わる
- 選べない選択肢を無限大ではなく -1e9 にするのは、NaN にならないため
- head の出力は float32 にしてから mask と分布の計算をする。混合精度で学習しても、-1e9 が float16 の範囲(約 ±65504)を超えて壊れないため

## 行動の選び方と log prob

| 関数 | 内容 |
|---|---|
| `sample(out)` | 旋回率と射撃目標は logit から抽選する。加減速は Beta 分布から 0〜1 を抽選し、-1〜+1 に写す。旋回率は選択肢の番号(`yaw`)と指令の値(`motion` の1列目)の両方を返す |
| `sample(out, deterministic=True)` | 旋回率と射撃目標は最大の logit、加減速は Beta 分布の平均 |
| `log_prob(out, action, fighter_valid, forced)` | 旋回率(番号)・加減速・射撃目標を独立として足す。撃墜された機体の分は除く。`forced` でルールが決めた機体は、射撃目標の分だけを足す |
| `entropy(out, fighter_valid, forced)` | 同じく、生存している機体の分だけ足す |
| `apply_forced(action, forced, num_yaw)` | ルールが決めた機体の行動を、実行される値に置き換える。旋回率の番号は、ルールの値に最も近い選択肢にする |

- 加減速の log prob は 0〜1 の Beta 分布の値として計算する。-1〜+1 への写像による定数項は、PPO の確率の比で打ち消し合うので省く
- 連続分布の entropy は負にもなる
- 提出物は `deterministic=True` にした。同じ重みで、抽選より anchor 戦の平均得点が 0.537 から 0.588 に上がった(各300試合。[rl-design.md](rl-design.md) の「結果」)

## Critic(学習時だけ)

- 特権情報を種類ごとに埋め込み、2層の Encoder に通す。Agent の外側で内部の情報を使うことは認められている(運営回答 2026-11-04)
  - 両陣営の全10機(戦闘機と護衛対象機)の生存、位置、針路、速度、残弾
  - 飛行中の全誘導弾(敵の弾を含む)
  - 両陣営の場外ペナルティの累計、経過時間
- 価値 head は、memory の [CLS]、memory の有効な枠の平均、特権情報の平均をつなげた 384次元を MLP に通す
- 特権情報の種類と次元は `ModelConfig.privileged_dims` で受け取る。`models/` が学習のコードに依存しないため。中身は PPO の学習ループ(`training/privileged.py`)で決める
- Critic の勾配を共有の Encoder に流すかは、PPO の学習で決める

## 大きさと速度

| 項目 | 値 |
|---|---|
| Actor(提出物に入る部分) | 約122万パラメータ |
| Critic の特権情報の部分 | 約45万パラメータ |
| CPU 1スレッドの推論(1ステップ、全枠が埋まった観測) | 約1.6ms |

- 次元と層の数は `ModelConfig` の引数。BC の学習曲線を見て調整する(学習データでも損失が下がりきらないなら大きく、検証データだけ悪化するなら小さく)
- 提出物の Policy は `policies/neural.py` の `NeuralPolicy`。観測をテンソルにする `collate` は学習側と共通
