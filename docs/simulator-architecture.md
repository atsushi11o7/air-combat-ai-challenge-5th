# シミュレータの構成と仕組み

配布シミュレータ(`ASRCAISim1` v1.2.0 配布版)が、どう環境に入り、どういう部品でできていて、外から何を入れると何が返ってくるかをまとめたもの。
エージェントの書き方は [agent-implementation.md](agent-implementation.md)、ルールは [competition-overview.md](competition-overview.md) を参照。

配布資料とインストール済みパッケージのコードを読み、一部は実際に動かして確認した。対象は v1.2.0 配布版、情報の基準日は2026年11月21日。

## 全体像

```mermaid
flowchart LR
    subgraph dist["配布物 data/raw/simulator_dist/"]
        whl["dist/linux/*.whl<br/>ビルド済みパッケージ"]
        src["simulator/<br/>ソース・説明資料・学習サンプル"]
        common["common/*.json<br/>対戦設定"]
        eval["validate.py / src/fight.py<br/>対戦の実行"]
    end
    venv["/opt/venv<br/>インストール済みパッケージ"]
    agent["自作エージェント<br/>__init__.py, args.json"]

    whl -- "uv sync" --> venv
    eval -- import --> venv
    eval -- 読む --> common
    eval -- import --> agent
    agent -- import --> venv
```

- シミュレータの中核は C++ で書かれていて、whl の中にコンパイル済みの `.so` が入っている。Python からはその上の Python バインディングを使う
- `simulator/` には whl の元のソース、説明資料、学習サンプルがある。通常の対戦ではインストール済みのパッケージを使い、エンジンのソースを直接参照しない。学習サンプルには実行前に対応が必要な依存関係があり、既定の相対出力先も `data/raw/` 配下になる。詳細は [HandyRL による強化学習](handyrl.md#この環境で動かすときの注意) を参照

## インストールの仕組み

配布物の README の手順は `cd dist/linux; pip install -r requirements.txt` だが、このリポジトリでは同じ whl を `pyproject.toml` の `[tool.uv.sources]` で指定し、開発コンテナのビルド時に `uv sync` で `/opt/venv` に入れている。
入るものは同じ(配布物の `requirements.txt` にある `ray[default,tune,rllib]==2.46.0` も通常の依存として入れている)。

以下の配布パッケージは、表の名前で import できる(`import ASRCAISim1`、`import r8_contest_models` 等)。一般に、依存定義のパッケージ名と import 名は一致するとは限らない。

| パッケージ | 種類 | 中身 |
|---|---|---|
| `ASRCAISim1` | 本体 | シミュレーションエンジン(`core/libCore.so`)、Gym 環境(`GymManager`)、座標系・航跡などの基本クラス、`StandalonePolicy` |
| `BasicAirToAirCombatModels01` | user plugin | 戦闘機・誘導弾・レーダ等の基本的な空戦モデル、BenchMark の Agent(`BasicAACRuleBasedAgent01`) |
| `BasicAgentUtility` | user plugin | Agent 向けの便利関数(射程計算 `calcRHead` 等、陣営座標系 `TeamOrigin`) |
| `r8_contest_models` | user plugin | 第5回専用のモデル(ユース部門の `PlanarFighter`、護衛対象機、`R8ContestRuler`、初期配置を作る MatchMaker、射程テーブル) |
| `MatchMaker` | core plugin | 対戦の組み合わせと初期条件の管理 |
| `Supervised` | core plugin | 模倣学習の補助 |
| `HandyRLUtility` / `rayUtility` | core plugin | 強化学習フレームワーク(HandyRL / Ray)との連携 |
| `torch_truncnorm` | core plugin | 強化学習で使う切断正規分布 |

## プラグイン

本体(`ASRCAISim1`)は空戦の機体やルールを持たないエンジンで、機体・センサ・ルール等のモデルは**プラグイン**として別パッケージで追加する構成になっている。

```mermaid
flowchart TB
    core["ASRCAISim1(本体)<br/>エンジン・Factory・GymManager"]
    subgraph corep["core plugin(本体の機能拡張)"]
        mm[MatchMaker]
        sv[Supervised]
        rl["HandyRLUtility / rayUtility / torch_truncnorm"]
    end
    subgraph userp["user plugin(モデルの追加)"]
        basic[BasicAirToAirCombatModels01]
        util[BasicAgentUtility]
        r8[r8_contest_models]
    end
    core -- "import 時に自動で読み込む" --> corep
    userp -- "クラスとモデルを Factory に登録" --> core
    r8 -- 依存 --> basic
    r8 -- 依存 --> util
```

- プラグインは独立したパッケージで、Python のエントリポイント(`ASRCAISim1.core_plugins` / `ASRCAISim1.user_plugins` / `ASRCAISim1.cpp_user_plugins`)で本体から見つけられる
- **core plugin** は `import ASRCAISim1` と同時に自動で import される。`ASRCAISim1.plugins.MatchMaker` のように本体経由でも参照できる(`src/fight.py` はこの形で使っている)
- **user plugin** は明示的に import する。ただし設定ファイルでモデル名を `"r8_contest_models.R8ContestYouthFighter"` のように `プラグイン名.名前` で書くと、使うときに自動で import される
- 各 user plugin は、C++ のクラス(`.so`)と、パラメータを決めたモデル定義(`config/factory/*.json`)を持つ。import されると、その両方が Factory に登録される

## シミュレーションの構成要素

### クラスとモデル

- **クラス**: プログラムとして実装されたもの(例: `PlanarFighter`)
- **モデル**: クラスにパラメータを紐付けたもの。設定ファイルからはモデル名で指定する

例えばユース部門では、戦闘機 `R8ContestYouthFighter` と護衛対象機 `R8ContestYouthEscorted` は、どちらも同じ `PlanarFighter` クラスのパラメータ違いのモデル。
モデル定義は `r8_contest_models/config/factory/asset.json` 等にある。登場物は **Factory** がモデル名から生成する。

### 登場物の種類

登場物はすべて `Entity` の派生クラスで、役割で次のように分かれる。

| 種類 | 役割 | ユース部門での例 |
|---|---|---|
| PhysicalAsset | 物理的実体を持つもの。位置・速度・姿勢を持つ | 戦闘機(`PlanarFighter`)、誘導弾(`PlanarMissile`)、レーダ(`AircraftRadarV2`)、IRST(`IRSTV2`)、MWS |
| Controller | 物理的実体を持たず、PhysicalAsset を制御するもの | 飛行制御(`PlanarFlightController`)、武装制御(`WeaponController`)、射撃の人間介入モデル(`R8ContestHumanIntervention`) |
| Agent | 外部のポリシーと Observation / Action をやりとりし、機体を操作するもの | **自作エージェント**、BenchMark、護衛対象機を周回させる内部 Agent |
| Ruler | 終了判定と得点計算(1エピソードに1つ) | `R8ContestRuler` |
| Reward | 強化学習の報酬計算(複数可) | 学習時に自分で設定する |
| Viewer | 可視化(1エピソードに1つ) | `R8ContestGodView` |

Asset(PhysicalAsset / Controller / Agent)は、他者が見てよい自分の情報を **observables**、自分への指令を **commands** として持ち、互いにこの2つを通じて作用する。
Agent は、親機体の observables から状態を読み、commands で指令を渡す。飛行制御モードの切り替えや発射可否の確認には、親機体のアクセサが提供する `setFlightControllerMode()`、`isLaunchableAt()` などの公開APIを使う。

1機の戦闘機まわりの関係:

```mermaid
flowchart TB
    agent["Agent(自作)"]
    fighter["戦闘機 PlanarFighter"]
    hi["人間介入モデル HumanIntervention"]
    fc["飛行制御 PlanarFlightController"]
    wc["武装制御 WeaponController"]
    sensors["レーダ / IRST / MWS"]
    msl["誘導弾 ×6"]

    fighter -- "observables(自機の状態、航跡、残弾など)" --> agent
    agent -- "commands(運動・射撃)" --> hi
    hi -- "運動の指令" --> fc
    hi -- "射撃の指令(3秒後に承認)" --> wc
    fc -- 運動 --> fighter
    wc -- 発射 --> msl
    sensors -- 探知結果 --> fighter
```

人間介入モデル・飛行制御・武装制御・センサ・誘導弾は、いずれも戦闘機の「子」として戦闘機と一緒に生成される(`simulator/src/Fighter.cpp`)。

## 外から見た入出力(Gym 環境)

**gymnasium の環境として使える**。`ASRCAISim1.GymManager.GymManager` が `gymnasium.Env` を継承していて、内部のシミュレーションエンジン(`SimulationManager`)を包んでいる。
`src/fight.py` もこれを生成して `reset()` / `step()` を回している。

ただし一般的な Gym 環境と次の点が違う。

- **マルチエージェント**: observation・action・reward 等はすべて、Agent ごとのキーを持つ dict。キーは `エージェント名:モデル名:ポリシー名`(例: `Blue_1_1:Agent_1:Policy_1`)
- **Observation と Action の形は Agent が決める**: 環境側に固定の形はなく、各 Agent の `observation_space()` / `action_space()` がそのまま環境の空間になる
- **1回の `step()` で進む時間は一定ではない**: 次にいずれかの Agent が行動判断する時刻まで進む。例えば、外部に行動を要求する全 Agent の判断周期が3秒で揃っていれば、通常は1 step で3 tick(3秒)進む。判断周期が混在する場合や途中で終了する場合は、3秒より短くなることがある

| 呼び出し | 入力 | 出力 |
|---|---|---|
| `GymManager(context)` | `{"config": [設定ファイルのリスト], "worker_index": 0, "vector_index": 0}` | 環境 |
| `reset()` | なし | `(observations, infos)` |
| `step(actions)` | `{Agentのキー: action}` | `(observations, rewards, terminateds, truncateds, infos)`。`terminateds["__all__"]` または `truncateds["__all__"]` が True で終了 |
| `observation_space` / `action_space` | — | `gym.spaces.Dict`(Agent ごと) |

実際に BenchMark 同士の対戦設定で `reset()` と `step()` を呼んで確認した。
BenchMark の Observation と Action はどちらも `Discrete(1)`(中身のないダミー)だった。BenchMark は判断をすべて Agent の中で行い、ポリシーは何もしない(`DummyPolicy` は `None` を返す)。

### 1回の step の中で起きること

```mermaid
sequenceDiagram
    participant P as ポリシー(環境の外)
    participant E as GymManager
    participant A as Agent
    participant S as 機体・センサ等

    E->>S: reset: 生成と初期化、perceive
    S-->>A: observables
    A->>E: makeObs → Observation
    E-->>P: observations
    loop エピソードが終わるまで
        P->>E: step(actions)
        E->>A: deploy(action)
        loop 次の行動判断時刻まで(n tick)
            A->>S: control: commands を書く
            S->>S: control / behave(運動・射撃)/ perceive(探知)
            S-->>A: observables 更新
        end
        A->>E: makeObs → Observation
        E-->>P: observations, rewards, terminateds, truncateds, infos
    end
```

- 各 Asset の perceive / control / behave は、それぞれの周期で実行時刻が来たときだけ動く
- 得点の増減(撃墜など)はイベントとして発生し、Ruler が処理する

### Agent とポリシーの分担

```mermaid
flowchart LR
    obs[observables] -- makeObs --> o[Observation]
    o -- "Policy.step()" --> a[Action]
    a -- deploy --> cmd[commands]
    subgraph inside["シミュレータの中(Agent)"]
        obs
        cmd
    end
    subgraph outside["シミュレータの外(ポリシー)"]
        o
        a
    end
```

- **Agent**(シミュレータの中): observables を Observation に変換し、Action を commands に変換する
- **ポリシー**(シミュレータの外): Observation から Action を決める。ニューラルネットワークやルールなど何でもよい。提出物では `StandalonePolicy` を継承し、`step(observation, reward, done, info, agentFullName, observation_space, action_space)` で Action を返す
- 判断をどちらに置くかは自由。BenchMark はすべて Agent 側、強化学習ではニューラルネットワークをポリシー側に置く
- 評価時の3秒制限は、1ステップ分の陣営全体の `Policy.step()` 呼び出しの合計にかかる。計測範囲や超過時の処理は [エージェント実装ガイド](agent-implementation.md#評価コードの細かい挙動srcfightpy) を参照

### 用途ごとの使い方

| 用途 | 使い方 |
|---|---|
| 対戦テスト・評価 | `validate.py` → `src/fight.py` の `Fight` が `GymManager` を作り、両陣営のポリシーで `step()` を回す |
| 強化学習 | `GymManager` を学習フレームワークの環境として使う。第5回向けに学習まで用意されているのは HandyRL(改変版)だけ。詳細は [handyrl.md](handyrl.md) |
| 単一エージェント化 | `ASRCAISim1.GymManager.SinglizedEnv`: 1体以外の Agent を内部のポリシーで処理し、単一エージェント環境として扱う |
| 簡易評価 | `ASRCAISim1.GymManager.SimpleEvaluator`: 全 Agent をポリシーで内部処理する |

## 設定ファイル

`GymManager` に渡す設定は、ファイルパスまたは JSON(dict)のリストで、先頭から順に merge patch でマージされる。大きく2つの部分からなる。

| キー | 内容 | ユース部門の例 |
|---|---|---|
| `Manager` | 時間刻み、Ruler、登場させる Asset と Agent の割り当て(`AssetConfigDispatcher` / `AgentConfigDispatcher`)、Viewer、乱数シード | `common/R8_contest_youth_mission_config.json` |
| `Factory` | モデルの定義と上書き(どのクラスにどのパラメータを使うか) | `common/R8_contest_youth_asset_placeholder.json`、各プラグインの `config/factory/*.json` |

`src/fight.py` は `common/` の2ファイルに、エージェントの登録と初期配置(MatchMaker が生成)を上書きして環境を作っている。

## 配布資料との対応

以下のパスは `data/raw/simulator_dist/` を基準とする。
説明資料は Doxygen で、HTML 版のトップは `data/raw/simulator_dist/docs/html/core/index.html`、原文は `simulator/doc/src/` にある。

| 内容 | 配布資料 |
|---|---|
| 配布物の構成、環境構築、提出方法 | `README.md` |
| ソースからのビルド | 「環境構築方法」(`simulator/doc/src/installation/`) |
| エンジンの仕組み(登場物の種類、処理の流れ、座標系、航跡、Factory) | 「シミュレーションに関する説明」(`simulator/doc/src/simulation/`) |
| 学習のための機能(独自 Agent・Reward・Ruler、模倣学習、MatchMaker) | 「行動判断モデルの学習のための機能」(`simulator/doc/src/training/`) |
| 基本的な空戦モデル | 「基本的な空対空戦闘場面のシミュレーション」 |
| プラグインの仕組みと一覧 | 「プラグインについて」(`simulator/doc/src/plugins/`) |
| 第5回のルール、observables / commands、サンプル | 「第5回空戦AIチャレンジ向けチュートリアル」(`simulator/doc/src/tutorial/`) |

## 配布物の地図

`data/raw/simulator_dist/` 以下の主なもの。

| パス | 内容 |
|---|---|
| `validate.py` | ローカル対戦の入口。`src/validator.py` → `src/fight.py` を呼ぶ |
| `src/fight.py` | 評価用の対戦ロジック本体(エージェント読み込み、初期配置、タイムアウト、スコア計算) |
| `common/R8_contest_youth_*.json` | ユース部門の対戦設定(機体構成、陣営、Ruler の指定) |
| `Agents/BenchMark/` | ベンチマーク(初期行動判断モデル)。`Agents/MyAgent/` は同じもののコピー |
| `make_agent.ipynb` | Agent クラスの網羅的な書き方(中央集権方式の例、各メソッドの説明) |
| `docs/html/core/index.html` | Doxygen の説明資料。原文は `simulator/doc/src/` の `.dox` |
| `simulator/user_plugins/r8_contest_models/` | ユース部門の機体モデル(`PlanarFighter` 等)の C++ ソース |
| `simulator/sample/modules/r8_contest_sample/` | 強化学習 Agent サンプル `R8ContestAgentSample01`(C++)/ `R8ContestPyAgentSample01`(Python) |
| `simulator/sample/scripts/R8Contest/HandyRLSample/` | HandyRL による学習サンプル。ユース部門用は `R8_contest_youth_sample_{S,M}.yaml` |
| `simulator/sample/scripts/R8Contest/MinimumEvaluation/` | 学習済みサンプルを提出形式にしたもの(`HandyRLSample01S/M`, `RuleBased`) |

セミナー教材はリポジトリルート基準で次の場所にある。

| パス | 内容 |
|---|---|
| `data/raw/tutorial/SimpleAgent/` | 学習なしの最小エージェント。**最初に読むならこれ**(コメントが丁寧) |
| `data/raw/tutorial/RLAgent/` | 強化学習用エージェント一式 |

モデルの既定設定(機体性能、センサ、Ruler)はインストール済みパッケージ側にある:
`/opt/venv/lib/python3.10/site-packages/r8_contest_models/config/factory/{asset,agent,ruler}.json`
