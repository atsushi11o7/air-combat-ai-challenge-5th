# 強化学習の設計

PPO で行動判断モデルを学習するための設計をまとめたもの。決まったことと未決のことを分けて書く。情報の基準日は2026年11月24日。

提出物の要件は [submission.md](submission.md)、Agent の書き方は [agent-implementation.md](agent-implementation.md) を参照。

## 方針

- 学習の枠組みは HandyRL を使わず、PPO を torch で自前に実装する
  - HandyRL は Actor が非同期に集めたデータを Learner が使う構成で、PPO の「同じ方策で集めたデータを数回まとめて学習する」流れと合わない([handyrl.md](handyrl.md))
  - 対戦相手の管理、報酬、判断周期などを自由に変えられるようにする
- シミュレータは配布物(C++)をそのまま使う。Jax などで書き換えない
  - 勝敗を左右するセンサ(確率的なレーダ探知・誤差、航跡の統合)、人間介入モデル、誘導弾、BenchMark の判断まで移植が必要で、本物との差を方策に突かれるリスクがあるため
- 学習と提出で、同じ Agent・Policy・Model のコードを使う。推論の経路が学習時と提出時でずれないようにするため
- 模倣学習(BC)で初期化してから PPO で改善する。教師はルールベース(`policies/rule_based.py`)と BenchMark

## 計算資源の使い分け

| 処理 | 実行場所 |
|---|---|
| シミュレーション | CPU の複数プロセス(ワーカー)。torch を読み込まない |
| rollout 中の推論 | 学習側のプロセスの GPU。全環境の観測をまとめて推論する |
| BC・PPO の更新 | GPU(RTX 5070 Ti) |
| 提出物の推論 | CPU(評価環境)。1ステップの陣営全体の判断が3秒以内 |

## ディレクトリ構成

```text
src/acac/
├── agents/                 ← 同梱: 観測・行動の変換
│   ├── formation_agent.py     ルールベース用
│   └── token_agent.py         RL 用(token と mask)
├── policies/               ← 同梱: モデルの読み込み・行動の選択
│   ├── rule_based.py
│   └── neural.py
├── models/                 ← 同梱: ネットワーク。テンソルだけを扱う
│   └── network.py
├── training/               ← 同梱しない
│   ├── paths.py               配布物や data/interim/ のパス
│   ├── env/                   players.py, matchmaking.py, score.py, worker.py, vec_env.py
│   ├── privileged.py          Critic と報酬に使う内部の情報
│   ├── rewards.py
│   ├── league.py              対戦相手の管理(PPO・評価・BC の教師データ作りで共有)
│   ├── checkpoint.py
│   ├── bc/
│   ├── ppo/
│   └── conf/                  hydra の設定
├── evaluation/             ← 同梱しない
│   └── arena.py               並列対戦と集計
└── tools/build_submission.py
```

- `models/` は最初 `network.py` 1つにまとめ、大きくなったら encoder / actor / critic に分ける。固定するのはファイルの分け方ではなく、Model の入出力(token と mask のテンソル → 行動の logits と価値)
- 学習・評価の出力(チェックポイント、hydra の出力、対戦結果)は `data/interim/` の下に置く

### 依存の向き

```text
training ───┐
            ├──→ agents / policies / models
evaluation ─┘
```

- 同梱する側(agents / policies / models)から、training / evaluation を import しない。提出物に学習用のコードと依存ライブラリが必要になるため
- 組み立てスクリプトで次を検査する
  - 同梱するコードの相対 import が、同梱する範囲の中を指している
  - 組み立てた提出物を、インストール済みの `acac` が見えない別プロセスで import し、4つの関数を呼べる(スモークテスト)。学習用の環境ができたら、数ステップ対戦して Policy が行動を返せることまで確かめる

## 学習用の環境

### メモリ

`import ASRCAISim1` は、core plugin の自動読み込みで `MatchMaker` プラグインを読み込み、そこから ray と torch が入って約700MB を使う(実測)。
学習用のワーカーでは自動読み込みを止め、シミュレーションに必要なプラグインだけを読み込む。

```python
os.environ["ASRCAISim1_disable_automatic_import_of_core_plugins"] = "1"
import ASRCAISim1
import BasicAgentUtility, BasicAirToAirCombatModels01, r8_contest_models
```

この形で、BenchMark との試合を回したときのワーカーの最大 RSS は約160MB だった(試作で実測)。

### 初期配置の抽選

評価と同じ初期配置にするため、抽選は配布物のマッチメーカー(`src/fight.py` の `R8ContestMatchMakerForEvaluation`)で行う。

- 抽選は学習側のプロセスで行う(マッチメーカーは ray を読み込むが、学習側はもともと torch を読み込むため)
- 抽選結果(対戦カード。JSON にできる dict)をワーカーに渡し、ワーカーは `requestReconfigure` で環境に設定する(`src/fight.py` の `managerConfigReplacer` / `factoryConfigReplacer` と同じ処理)
- `Fight` は対戦カードを最初に1回しか作らない(`validate.py` の N 試合が同じ配置になる理由)。学習では試合ごとに `makeNextMatch` を呼ぶ

### 構成

| ファイル | 役割 |
|---|---|
| `env/players.py` | 対戦に出せる player(Agent クラス、modelConfig、S/M 方式、Policy)の一覧。ルールベース、BenchMark の `Fixed` / `Random` |
| `env/matchmaking.py` | 対戦カードを作る。配置は配布物のマッチメーカーで抽選し、Agent の割り当ては `src/fight.py` と同じ形で作る |
| `env/score.py` | 試合の得点(`src/fight.py` と同じ式) |
| `env/worker.py` | 1つの環境で試合を進める。Policy を学習側で動かす陣営(remote)の観測だけを返し、それ以外の陣営はワーカーの中の Policy で動かす |
| `env/vec_env.py` | ワーカーを子プロセス(`spawn`)で動かす。結果は届いたワーカーから順に受け取る |

- remote の陣営に観測がない間(全機が落ちた後など)は、ワーカーの中で試合を進める。remote がない試合(評価)は、reset だけで1試合が終わる
- 落ちたワーカーは作り直し、その試合を失敗として返す。呼び出し側は試合を捨てるか、同じカードでやり直す
- 評価は `python -m acac.evaluation.arena <player> <相手> -n 試合数 -w 並列数`。結果は `data/interim/arena/` に保存する

### 速度

`tracemalloc` なしで、ルールベース同士の試合を並列に回した実測値(1試合 = 1800秒分、判断周期1秒、torch・ray を読み込む構成で測定)。

| 並列数 | 全体の速度(シミュレーション秒/秒) | 1試合の実時間 |
|---|---|---|
| 1 | 85 | 21秒 |
| 4 | 218 | 35秒 |
| 8 | 333 | 46秒 |
| 12 | 408 | 57秒 |

- 時間の大半はシミュレータ本体(C++)で、1秒分進めるのに約12ms。Policy の時間は1試合で約0.3秒
- BenchMark が相手のときは、1試合あたり約3割遅い
- 12並列で1日あたり約3,500万秒分。判断周期を延ばしても、シミュレーションの時間は変わらない(tick が1秒のため)
- 並列数を増やしたときの伸びが鈍い原因は未確認
- 並列実行中にワーカーが1つだけ原因不明で落ちたことがある(再現せず)

### 得点

試合の得点は Ruler の observables に含まれない。`src/fight.py` は命中のイベントと残弾から自前で計算している。学習用の環境でも同じ式で計算する(`env/score.py`)。命中のイベントハンドラは reset のたびに登録し直す(reset で消えるので重複しない。実測)。

## 観測

Entity を token にして Transformer で符号化する。座標はすべて陣営座標系で正規化する。

| token | 個数 | 中身 |
|---|---|---|
| global | 1 | 残り時間、陣営の残弾の合計など |
| 自機 | 4 | 生存、位置、速度、方位、残弾、射撃可否、MWS の要約 |
| 自陣の護衛対象機 | 1 | 位置、速度 |
| 敵の航跡 | 最大5 | 位置、速度、護衛対象機らしさ、自機4機それぞれとの rNorm |
| 飛行中の自弾 | 可変 | 発射からの時間、誘導の状態、目標 |
| MWS の方位 | 可変 | 検出した自機、方位 |
| IRST の方位 | 可変 | 検出した自機、方位 |

- 数が変わるものは padding と mask で扱う。mask は加算ではなく `where` で入れ、attention の後の集約や loss でも改めて mask する。要素が0個の場合を個別に扱う
- 位置の embedding を付けない self-attention は並べ替えに対して等変なので、IRST 航跡の並び順で目標を識別しない作りになる(並び順の利用はルールで禁止)
- 観測は対戦ログに保存され、容量に上限がある([agent-implementation.md](agent-implementation.md))。token の数と特徴量の数は抑える

## 行動

自機ごとに、次の3つを独立した離散分布として出す。

| 項目 | 内容 |
|---|---|
| 旋回 | 現在の方位に対する相対角度を数段階に分けたもの |
| 速度 | 数段階に分けたもの |
| 射撃目標 | 「撃たない」または敵の航跡 token のどれか。自機 token と航跡 token の内積で選ぶ(ポインタ) |

- 合法 mask: 撃てないとき(`launchable` が偽)、航跡がないときは射撃目標を選べないようにする
- 機体どうしで資源を取り合う依存はないので、行動を逐次に解決する Executor は置かない。同じ目標を複数機で撃つかどうかは学習に任せる

## ネットワーク

- 符号化部: pre-LayerNorm の Transformer。2〜4層、128次元
- Actor: 自機4機の出力 token に、それぞれ head を付ける(head は機体間で共有)
- Critic(非対称): Actor と符号化部を共有し、学習時だけ使える内部の情報(敵の全機体、飛行中の全誘導弾など)を別の符号化部で加える。提出物には Actor だけを入れる
  - 学習時に Agent の外側で内部の情報を使うことは認められている(運営回答 2026-11-04)
- 規模の目安: 0.5〜2M パラメータ。提出時に CPU で3秒以内に収まるかで上限が決まる

## 学習

### BC

- ルールベースと BenchMark の対戦から教師データを作る
- BenchMark の指令(進行方向、速度、射撃)を、こちらの離散行動に変換する必要がある
- 教師の行動が無効で別の行動に置き換わった場合は、その行動を教師として学習しない(Kaggriculture で、無効な行動を PASS として学習させ、PASS を過剰に選ぶようになった経験から)

### PPO

- 報酬は試合の得点(競技の得点式)を中心にし、γ を1に近づける。途中の報酬(撃墜、被撃墜など)を入れるかは試して決める
- 対戦相手は次を混ぜる。固定の相手だけだと、その相手への勝ち方に特化しやすい
  - 学習中の自分、固定の anchor、過去のチェックポイント
  - BenchMark(`config.json` の `Fixed` と、パラメータをランダムにした `Random`)
  - ルールベース
- best への昇格: 一定の更新ごとに評価し、「現在の best に勝ち越す」と「anchor に勝つ」の両方を満たしたものだけを昇格させる

## 評価

`evaluation/arena.py` で、配置を変えた試合を並列に回し、次を集計する。PPO の昇格判定、ルールベースとの比較、提出前の確認で共通に使う。

- 平均得点、勝ち・負け・引き分けの数
- 命中率、撃墜数、被撃墜数
- 終わり方(護衛対象機の撃墜、時間切れ、場外のペナルティ)

## 未決のこと

- 判断周期(1秒か、3〜5秒か)
- 旋回・速度の段階の数
- 途中の報酬を入れるか
- 序盤(航跡が見えるまでの約140秒)を飛ばす方法。シミュレータの状態を保存・復元できるかは未確認
- 並列数を増やしたときに速度の伸びが鈍い原因
