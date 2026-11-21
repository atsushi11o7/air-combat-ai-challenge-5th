# HandyRL による強化学習

配布物に同梱されている、HandyRL を使った強化学習サンプルの仕組みをまとめたもの。
シミュレータ全体の構成は [simulator-architecture.md](simulator-architecture.md)、エージェントの書き方は [agent-implementation.md](agent-implementation.md) を参照。

配布物のコードと説明資料(「HandyRL(の改変版)を用いた強化学習サンプル」、`simulator/doc/src/tutorial/r8_contest_handyrl_sample.dox`)を読んでまとめた。対象は v1.1.0 配布版(v1.2.0 でサンプルは変更されていない)、情報の基準日は2026年11月21日。
**学習は実際には回していない。**

## 位置づけ

シミュレータ本体は Gym 形式の環境(`GymManager`)を提供していて、特定の学習フレームワークに依存しない。
HandyRL はその外側にかぶせて使う学習フレームワークの1つで、第5回向けに学習まで通しで用意されているのは HandyRL だけ。

| フレームワーク | 配布物にあるもの |
|---|---|
| HandyRL | 学習スクリプト一式(`simulator/sample/scripts/R8Contest/HandyRLSample/`)、ユース部門用の設定、提出用ポリシー(`StandaloneHandyRLPolicy`)、提出形式のサンプル、セミナー教材(`data/raw/tutorial/`) |
| Ray RLlib | 連携プラグイン(`rayUtility`)とネットワークのサンプル(`R8ContestTorchNNSampleForRay.py`)のみ。第5回向けの学習スクリプトはない |
| その他 | なし。`GymManager` を直接使えば可能だが、学習ループと提出用ポリシーは自分で作る |

```mermaid
flowchart LR
    subgraph handyrl["HandyRL(改変版)"]
        train["学習ループ<br/>Learner / Worker"]
        env["Environment<br/>handyrl/envs/ASRC/ASRCAISim1.py"]
    end
    gym["GymManager<br/>(gymnasium.Env)"]
    sim["SimulationManager<br/>(C++ エンジン)"]
    train <--> env
    env -- "reset / step" --> gym
    gym --> sim
```

`Environment` クラスが内部で `GymManager` を作り、HandyRL が求める形(`players()`、`turns()`、`legal_actions()`、`observation(player)` 等)に変換している。

## 本家 HandyRL との違い

同梱されているのは、[HandyRL](https://github.com/DeNA/HandyRL)(DeNA、MIT ライセンス)を本シミュレータ用に改変したもの。pip のパッケージではなく、ソースがサンプルのディレクトリに入っている。
説明資料に書かれている主な改変:

- Discrete 以外の行動空間に対応
- MatchMaker による対戦相手の動的な選択(Self-Play)に対応
- 模倣学習に対応
- Ape-X 型の ε-greedy 探索に対応
- Tensorboard 形式のログ出力に対応
- リプレイバッファを分離し、優先度付き経験再生を使用可能に
- **並列化を Ray に変更**(Worker、リプレイバッファ、Batcher が Ray のアクター)
- 学習率と eval_rate を固定可能に

## ファイル構成

`simulator/sample/scripts/R8Contest/HandyRLSample/` 以下。

| パス | 内容 |
|---|---|
| `main.py` | 入口。Ray を初期化し、yaml を読んで `handyrl.train.train_main` を呼ぶ |
| `R8_contest_youth_sample_{S,M}.yaml` | ユース部門の学習設定。S は1体で1機、M は1体で4機を操作 |
| `configs/` | シミュレータの設定(シナリオ、Agent の割り当て、報酬)。yaml の `env_args.env_config.config` から参照される |
| `handyrl/train.py` | Learner(損失計算と重み更新)と学習全体の管理 |
| `handyrl/worker.py`, `generation.py` | Worker(エピソードを生成する) |
| `handyrl/ReplayBuffer.py`, `batcher.py` | リプレイバッファとバッチ作成 |
| `handyrl/losses.py` | 学習の目標値の計算(MC / TD / UPGO / V-trace) |
| `handyrl/envs/ASRC/ASRCAISim1.py` | シミュレータを HandyRL の環境に変換する `Environment` |

ネットワークのサンプル(`R8ContestTorchNNSampleForHandyRL`)と Agent のサンプル(`R8ContestAgentSample01` / `R8ContestPyAgentSample01`)は、別の `simulator/sample/modules/r8_contest_sample/` にある。

## 学習の流れ

```mermaid
flowchart LR
    mm["MatchMaker<br/>対戦相手と初期配置を決める"]
    w["Worker ×N(Ray アクター)<br/>シミュレータでエピソードを生成"]
    rb["リプレイバッファ<br/>(優先度付き)"]
    b["Batcher<br/>バッチを作る"]
    l["Learner(GPU)<br/>損失計算・重み更新"]

    mm -- 対戦の割り当て --> w
    w -- エピソード --> rb
    rb --> b
    b --> l
    l -- 最新の重み --> w
    l -- 過去の重みを保存 --> mm
```

- 各 Worker はシミュレータを1つ動かす。ユース部門S方式のサンプルでは `train_args.Learner.worker.num_parallel` が12、`train_args.Learner.worker_options.num_cpus` が1.0。後者は Ray のCPUリソース割り当てであり、物理コアへの固定やスレッド数の制限ではない
- Self-Play: Learner の過去の重みを一定間隔で保存し(`populate`)、MatchMaker が対戦相手として選ぶ。初期行動判断モデル(`Initial`)とも対戦する。`Initial` は BenchMark と同じ `BasicAACRuleBasedAgent01` クラスで、サンプルの設定ではパラメータをランダム化したモデル(`R8BaseRandomInitial`)を使っている
- 学習済みの重みは `save_dir`(サンプルは `./results/Youth/Single`)の下の `policies/checkpoints/` に `.pth` で保存される

## 学習アルゴリズム

方策勾配法の Actor-Critic。yaml の `train_args.Learner` で次のように選ぶ。

| 項目 | 設定 | サンプルの値 |
|---|---|---|
| 方策の目標値 | `policy_target`: `UPGO` / `VTRACE` / `TD` / `MC` | `UPGO` |
| 価値の目標値 | `value_target`: `VTRACE` / `TD` / `MC` | `TD` |
| 割引率・λ | `gamma` / `lambda` | 0.997 / 0.7 |
| 方策のずれの補正 | 重要度比を1でクリップ(V-trace と同じ) | 固定 |
| 探索 | `exploration_config`(Ape-X 型 ε-greedy)、エントロピー正則化 | 有効 |
| RNN | `model_config.use_lstm`(LSTM)、`burn_in_steps` | 有効 |
| 模倣学習 | `policy_to_imitate`(教師役のポリシーを指定) | 無効 |

行動空間は `HandyRLUtility.distribution` が対応する `Discrete` / `MultiDiscrete` / `MultiBinary` / `Box` / `Tuple` / `Dict` が使える。

## 提出物にする流れ

```mermaid
flowchart LR
    pth["学習済みの重み .pth"]
    sub["提出物のディレクトリ"]
    pol["StandaloneHandyRLPolicy<br/>(HandyRLUtility)"]
    nn["ネットワークのクラス<br/>+ model_config.yaml"]

    pth --> sub
    nn --> sub
    sub -- "getUserPolicy() で生成" --> pol
```

- `getUserPolicy()` で `StandaloneHandyRLPolicy(ネットワークのクラス, model_config, 重みのパス, 行動分布の取得関数, isDeterministic)` を返す。最初の `step()` でネットワークを作って重みを読み込み、以降は Observation から Action を計算する
- `getUserAgentClass()` は、通常は学習時と同じ Agent クラスを返す。別の実装を使う場合も、観測・行動の形と意味を学習時に揃える必要がある。ネットワークの構造に関わる `model_config` も、保存した重みと一致させる
- 例: `simulator/sample/scripts/R8Contest/MinimumEvaluation/HandyRLSample01S/`、`data/raw/tutorial/RLAgent/`
- 評価環境は CPU 実行で、ポリシーの `step()` は陣営全体で3秒以内に終わる必要がある

## この環境で動かすときの注意

- **`r8_contest_sample` パッケージは入っていない**。配布 whl に含まれず、C++ のビルドが必要なため。
  サンプルの `main.py` と `HandyRLSample01S` は `r8_contest_sample` を import するので、このままでは動かない。評価環境にも入っていない(運営回答「評価環境にないものは投稿物に同梱する」)
  - セミナー教材の `data/raw/tutorial/setup_workspace.py` は、ネットワークのファイル(torch と `HandyRLUtility` にしか依存しない)を純 Python 版としてコピーし、`main.py` の import を書き換えて回避している
  - ただし C++ 版の Agent(`R8ContestAgentSample01`)は、ビルドしないと使えない
- `main.py` は相対パス(`./configs/`、`./results/`)を使うので、サンプルのディレクトリで実行する前提になっている。
  そのまま実行すると `data/raw/` の中に結果が書き込まれる。`setup_workspace.py` も `data/raw/tutorial/workspace/` に書き込む
- Ray は `2.46.0` が入っている。新しい Ray では `main.py` の `from ray._private.ray_constants import NODE_DEFAULT_IP` が失敗する(Discord で参加者が報告、運営が 2.46.0 で動作確認済みと回答)
- サンプルには不具合の報告がある(Discord)。運営は「評価サーバーに影響しないサンプルのため修正は保留」としているものがある
  - 観測の残り時間が、既定の設定では最初の1200秒間ずっと上限値に張り付く(`R8ContestAgentSample01.cpp` の `remaining_time_clipping`)
- **行動の選び方と、学習用に記録する確率がずれている**(参加者の報告 11/4。コードでも確認)。
  `handyrl/generation.py` は、ε-greedy 探索や決定的な行動選択(`deterministic`)を反映して `dist.sample()` で行動を選ぶが、`selected_prob` にはそれを反映しないモデルの方策の対数確率(`dist.log_prob(action_)`)を記録している。
  学習時の重要度比はこの値を元に計算するため、モデルがほとんど選ばない行動を探索で選んだときに補正が正しく働かない。
  報告者は、長時間学習すると特定のロジットが増え続けて学習が崩れ、実際の行動選択に対応する確率を記録するよう直すと安定したとしている。HandyRL のサンプルで長時間学習する場合は修正が必要
