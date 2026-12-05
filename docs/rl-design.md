# 強化学習の設計

PPO で行動判断モデルを学習するための設計をまとめたもの。決まったことと未決のことを分けて書く。情報の基準日は2026年12月5日。

提出物の要件は [submission.md](submission.md)、Agent の書き方は [agent-implementation.md](agent-implementation.md) を参照。

## 方針

- 学習の枠組みは HandyRL を使わず、PPO を torch で自前に実装する
  - HandyRL は Actor が非同期に集めたデータを Learner が使う構成で、PPO の「同じ方策で集めたデータを数回まとめて学習する」流れと合わない([handyrl.md](handyrl.md))
  - 対戦相手の管理、報酬、判断周期などを自由に変えられるようにする
- シミュレータは配布物(C++)をそのまま使う。Jax などで書き換えない
  - 勝敗を左右するセンサ(確率的なレーダ探知・誤差、航跡の統合)、人間介入モデル、誘導弾、BenchMark の判断まで移植が必要で、本物との差を方策に突かれるリスクがあるため
- 学習と提出で、同じ Agent・Policy・Model のコードを使う。推論の経路が学習時と提出時でずれないようにするため
- 模倣学習(BC)で初期化してから PPO で改善する。教師は BenchMark。BC の後は自己対戦の PPO を回す
  - 手元の8試合で、ルールベース(`policies/rule_based.py`)は BenchMark と平均得点ではほぼ互角(0.52)だったが、1試合あたりの撃墜 1.6機に対して被撃墜 3.5機で、空対空戦闘は BenchMark が上。互角に見えるのは BenchMark が護衛対象機を狙わず、引き分けが多いため
- 判断はできるだけモデルに任せる。こちらで決める固定値(行動の段階、射程の閾値など)は置かない
- こちらが操作するのは戦闘機4機だけ。護衛対象機は操作できず、決められた軌道を自動で周回し、誘導弾を検知したときだけ自動で回避する。4機で、自陣の護衛対象機を守ることと、相手の護衛対象機を先に落とすことを両立させる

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
│   ├── token_agent.py         RL 用(token と mask、旋回率・加減速・射撃目標)
│   └── field.py               戦域の外に出ないための補正
├── policies/               ← 同梱: モデルの読み込み・行動の選択
│   ├── rule_based.py
│   └── neural.py
├── models/                 ← 同梱: ネットワーク。テンソルだけを扱う
│   └── network.py
├── training/               ← 同梱しない
│   ├── paths.py               配布物や data/interim/ のパス
│   ├── env/                   players.py, matchmaking.py, score.py, worker.py, vec_env.py
│   ├── teachers.py            模倣学習の教師データ(BenchMark の行動を、機体の動きから旋回率・加減速に換算する)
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

- `models/` は最初 `network.py` 1つにまとめ、大きくなったら encoder / actor / critic に分ける。固定するのはファイルの分け方ではなく、Model の入出力(token と mask のテンソル → 行動の分布のパラメータと価値)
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

`agents/token_agent.py` の `TokenAgent`(`FormationAgent` を継承)が、entity ごとの token にする。座標はすべて陣営座標系で、方位は cos と sin にする。

| token | 最大数 | 中身 |
|---|---|---|
| `global` | 1 | 経過時間、生存機数、陣営の残弾、航跡の数 |
| `own`(自機) | 4 | 生存、位置、針路、速度、残弾、射撃可否、飛行中の自弾の数、MWS の検出数 |
| `ownEscort`(自陣の護衛対象機) | 1 | 生存、位置、針路、速度。`/shared/fighter/<陣営>/<陣営>E` から読む |
| `enemyEscort` | 1 | 敵の護衛対象機と推定した航跡を最後に見た位置と、その経過時間 |
| `track`(敵の航跡) | 5 | 位置、針路、速度、護衛対象機らしさ、自機4機それぞれとの rNorm(3で切る) |
| `missile`(飛行中の自弾) | 12 | 位置、針路、速度、発射からの時間、誘導の状態、撃った自機、目標の航跡(truth で照合。今の航跡にない場合は「見失い」) |
| `mws` | 8 | 方位(陣営座標系と、検出した自機の針路からの相対)、検出した自機 |
| `irst` | 20 | 方位(同上)、方位変化率、検出した自機 |

- token は種類ごとに (最大数, 特徴量) の配列と mask の組。ネットワークは種類ごとに別の線形層で埋め込む
- Agent に置く定数は、入力の単位をそろえる正規化の尺度(位置は100km、速度は300m/s で割るなど。ニューラルネットの入力を1前後にそろえるため)と、token の最大数(テンソルの形を固定するため)だけにする
- 射撃目標の合法 mask(`legal.target`)も観測に入れる
- 数が変わるものは padding と mask で扱う。mask は加算ではなく `where` で入れ、attention の後の集約や loss でも改めて mask する
- 位置の embedding を付けない self-attention は並べ替えに対して等変なので、IRST 航跡の並び順で目標を識別しない作りになる(並び順の利用はルールで禁止)
- 観測は対戦ログに保存され、容量に上限がある([agent-implementation.md](agent-implementation.md))。token の数と特徴量の数は抑える
- ルールベースを教師にするために入れた `FormationAgent` の観測(`rule`)は、教師を BenchMark にしたので外す

## 行動

判断周期は1秒。飛行制御を `direct` モードにし、自機ごとに次の3つを出す。

| 項目 | 形式 | 分布 |
|---|---|---|
| 旋回率(`yaw`) | -1〜+1 の連続値。+1 がその速度での最大の右旋回 | Beta 分布(0〜1 を -1〜+1 に写す) |
| 加減速(`accel`) | -1〜+1 の連続値。+1 が最大加速、-1 が最大減速 | 同上 |
| 射撃目標 | 「撃たない」または航跡 token のどれか | カテゴリ分布。自機と航跡の内積で選ぶ(ポインタ) |

- 旋回率・加減速は、機体性能の上下限で正規化した値で指示する。実際に出せる旋回率や加速度は速度によって変わり、シミュレータが計算する(実測値は [agent-implementation.md](agent-implementation.md) の「速度と加減速」)。モデルは性能の表を覚えなくても有効な指令を出せる
  - 目標速度(`dstV`)や目標方向(`dstDir`)で指示しても、シミュレータの中で加速度・旋回率に換算され、性能の上下限でクリップされる。加速度・旋回率で直接指示する方が、行動とその結果が1対1で対応する
- 段階に分けず連続値にするのは、こちらで決めた固定値で判断の幅を狭めないため。弱点は、左右どちらに避けるかで迷う場面で、分布の山が1つだと中間の直進に寄りやすいこと
- 射撃目標の合法 mask は、シミュレータの条件だけで決める。撃てないとき(`launchable` が偽)と、航跡がないときは選べない。射程による制限は置かない(撃つかどうかはモデルに任せる)
- 戦域の外に向かう旋回は、Agent が止める(`agents/field.py` の `keep_in_field`。ルールベースと共通)。境界の手前で外に向かっているときは、内側へ曲がる旋回率に置き換える。modelConfig の `keepInField` で切れる
- 機体どうしで資源を取り合う依存はないので、行動を逐次に解決する Executor は置かない。同じ目標を複数機で撃つかどうかは学習に任せる

## ネットワーク

`models/network.py`。Kaggriculture の方策・価値ネットワーク([構成図](https://github.com/atsushi11o7/kaggriculture/blob/main/docs/writeup_images/policy_network_architecture_portrait_ja.svg))を、このコンペに当てはめる。

| 部分 | Kaggriculture | このコンペ |
|---|---|---|
| 観測 token | 214個 + 学習する [CLS] | 上の表の token + 学習する [CLS] |
| 共有の State Encoder | Pre-LN Transformer ×4(128次元、4ヘッド、FFN 512) | 同じ形 |
| 並列 Actor | query token 35個(unit 25 + market 10)→ Query Decoder ×3(query どうしの self-attention、memory への cross-attention、FFN)→ 種類ごとの head | query token 4個(戦闘機1機に1つ)→ Query Decoder → 戦闘機の head |
| 非対称 Critic | [CLS] + memory の平均 + 内部の状態の Encoder(2層)+ マクロ特徴の MLP → 価値 | [CLS] + memory の平均 + 内部の状態(敵の全機体、飛行中の全誘導弾など)の Encoder → 価値。提出物には入れない |
| 実行時の逐次処理 | 植え付けの競合、在庫の更新などを逐次に解決 | 置かない(取り合う資源がない) |

- head(出力)の重みは4機で共有する。Kaggriculture で unit head の重みを25の unit slot で共有したのと同じ形
  - 初期配置で各機を置く順番は陣営ごとにランダムなので、「1番機」などに固有の役割はない。機体ごとに別の重みにしても得るものがなく、共有なら4機分の経験を1つの head で学べる
  - 機体ごとの役割の違い(誰がどの敵を狙うかなど)は、Query Decoder の query どうしの attention で調整する
  - query は、その機体の自機 token の出力から作る
- 射撃目標は「撃たない」の logit と、query と航跡 token の内積(ポインタ)
- 学習時に Agent の外側で内部の情報を使うことは認められている(運営回答 2026-11-04)
- 規模の目安: 0.5〜2M パラメータ。提出時に CPU で3秒以内に収まるかで上限が決まる(自機 token に head を付けた簡易版の約67万パラメータで、CPU 1スレッド約1.2ms/ステップ)
- 提出物の Policy は `policies/neural.py` の `NeuralPolicy`。観測をテンソルにする `collate` は学習側と共通

## 学習

### BC

- BenchMark の試合から教師データを作る
- 行動のラベル: BenchMark は目標の方向・速度で指示するので、機体の実際の動き(次の1秒で何度曲がり、どれだけ加速したか)を、その速度での最大旋回率・最大加速度で割って、旋回率・加減速に換算する。学習時の処理なので、内部の情報を使ってよい
- 観測: BenchMark が飛ばしている間も、TokenAgent と同じ観測を記録する必要がある。BenchMark の Agent クラス(C++ の `BasicAACRuleBasedAgent01`、S方式)を Python で継承して観測を作る方法を検討する(できるかは未確認)
- 教師の行動が無効で別の行動に置き換わった場合は、その行動を教師として学習しない(Kaggriculture で、無効な行動を PASS として学習させ、PASS を過剰に選ぶようになった経験から)

### PPO

- 報酬は試合の得点(競技の得点式)を中心にし、γ を1に近づける。途中の報酬(撃墜、被撃墜など)を入れるかは試して決める
- 対戦相手は自己対戦が中心(学習中の自分と、過去のチェックポイント)
- 自己対戦だけでは「自分にだけ勝てる戦い方」に偏ることがあるので、BenchMark(`Fixed` と、パラメータをランダムにした `Random`)との対戦で定期的に評価する
- best への昇格: 一定の更新ごとに評価し、「現在の best に勝ち越す」と「BenchMark に勝つ」の両方を満たしたものだけを昇格させる

## 評価

`evaluation/arena.py` で、配置を変えた試合を並列に回し、次を集計する。PPO の昇格判定、BenchMark との比較、提出前の確認で共通に使う。

- 平均得点、勝ち・負け・引き分けの数
- 命中率、撃墜数、被撃墜数
- 終わり方(護衛対象機の撃墜、時間切れ、場外のペナルティ)

## 作業計画

| 順 | 作業 | 状態 |
|---|---|---|
| 0 | 学習用の環境(試合の並列実行、対戦カード、得点)、評価(arena) | 済み |
| 1 | 観測と行動(`TokenAgent`): token、旋回率・加減速・射撃目標 | 実装済み・未コミット。不要な定数(ルールベースの換算係数、射程の閾値)と `rule` の観測を外す |
| 2 | ネットワーク: State Encoder、Query Decoder、Actor、非対称 Critic | 自機 token に head を付けた簡易版がある(未コミット)。上の構成で作り直す |
| 3 | BC の教師データ: BenchMark の試合から観測と行動のラベルを集める | 未着手 |
| 4 | BC の学習 | 未着手 |
| 5 | PPO の学習ループ: rollout(推論をまとめる)、報酬、GAE、更新、対戦相手の管理、チェックポイント | 未着手 |
| 6 | 提出物の組み立て: 重みの同梱、スモークテストの拡張 | 未着手 |

## 未決のこと

- 途中の報酬を入れるか
- rollout 中の推論をまとめる方法(ワーカーの結果を1件ずつ推論すると、ランダムな重みの試行で実時間の約4割が推論だった)
- BenchMark が飛ばしている間に TokenAgent の観測を記録する方法
- 序盤(航跡が見えるまでの約140秒)を飛ばす方法。シミュレータの状態を保存・復元できるかは未確認
- 並列数を増やしたときに速度の伸びが鈍い原因
