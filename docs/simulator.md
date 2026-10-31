# シミュレータ実装ガイド(ユース部門)

配布シミュレータ(`ASRCAISim1` v1.1.0 配布版)でエージェントを実装するための要点をまとめたもの。
ルール(何を競うか)は [competition-overview.md](competition-overview.md) を参照。

配布物の資料とコードを読み、一部は実際にシミュレーションを動かして確認した(2026-10-31)。
**配布資料の記述と実装が異なる箇所があり、その場合は実装と実測に基づいて書いている**(「配布資料と実装の差異」の節を参照)。

大会公式 Discord(2026-11-01 時点。チャンネル本文と、`10_運営への質問・意見` のスレッド内の返信)の情報も反映した。
運営の発表・回答と参加者の報告・推定は区別して書いている。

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
| `data/raw/tutorial/SimpleAgent/` | 学習なしの最小エージェント。**最初に読むならこれ**(コメントが丁寧) |
| `data/raw/tutorial/RLAgent/` | 強化学習用エージェント一式 |

モデルの既定設定(機体性能、センサ、Ruler)はインストール済みパッケージ側にある:
`/opt/venv/lib/python3.10/site-packages/r8_contest_models/config/factory/{asset,agent,ruler}.json`

## 対戦の流れ

1. `validate.py` が `--myagent-module-path` の `/` を `.` に置き換えたモジュール名で `importlib.import_module` する。
   `args.json` は**カレントディレクトリからの相対パス**で開く
2. `getUserAgentClass(args)` の戻り値を `Agent_<id>` として Factory に登録し、`getUserAgentModelConfig(args)` を modelConfig にする
3. `isUserAgentSingleAsset(args)` が `True` なら 4 機それぞれに Agent インスタンスを作る(S方式)。
   `False` なら 1 インスタンスに 4 機を `port` `"0"`〜`"3"` で割り当てる(M方式)
4. 初期配置は MatchMaker がランダムに生成する。護衛対象機は内部 Agent(`CapsuleCoursePatrolAgent`)が操縦し、ユーザは操作できない
5. 毎ステップ、各 Agent の `makeObs` の出力が `getUserPolicy(args)` で得た `StandalonePolicy.step()` に渡され、その戻り値が action として `deploy` に渡る
6. 終了後、`fight.py` が勝者とスコアを計算する

### 評価コードの細かい挙動(`src/fight.py`)

- 評価サーバーは `validate.py` と同じ `Fight` クラスで動く(運営回答 10/16)
- **タイムアウト(既定3秒)は、1ステップ分の陣営全体の `Policy.step()` 呼び出しの合計にかかる**。
  超えると、その陣営の全機の action が行動空間からランダムサンプリングされ、対戦は続く(エラーにはならない。運営回答 10/9、10/16)。
  計測対象は `Policy.step()` だけで、Agent の `makeObs` / `deploy` / `control` は含まない
- `Policy.step()` で例外が出ると無効試合(双方0点)になり、対戦が打ち切られる(運営回答 10/9「エラーで対戦が止まったら無効試合」)。
  Agent 側(`makeObs` 等、`env.step()` の内部)の例外は `fight.py` では捕捉されない
- 結果の `step_count` は `env.step()` の回数で、秒数ではない。Agent の行動判断周期(`interval.step`)が3秒なら、1ステップは3秒(参加者の確認 10/17)
- 射撃弾数は「初期弾数 − 残弾数」で、撃墜された機体が撃った分も含む。命中数は `Hit` イベントで数える
- メモリ上限(7.5GB)は `tracemalloc` で測っており、Python 側の割り当てだけが対象
- `makeObs` の戻り値は対戦ログに保存される。`numpy.ndarray` は list に変換されるが、JSON 化できない型を混ぜるとログが残らない
- 投稿サイトでダウンロードできる対戦ログは、1試合・エージェントごとの logs のメモリ占有量が約86MBを超えると、observations・actions・infos が保存されない。
  メモリ上のサイズは JSON の約1.5〜2倍になることがある(運営回答 10/19)
- **`validate.py` の `--num-validation N` は、N 試合とも同じ初期配置になる**。`src/validator.py` が `Fight` の生成直後に1回だけ `set_match()`(初期配置と護衛対象機の周回方向の抽選)を呼び、以降は `run()` を繰り返すだけのため。
  実測でも、1回の実行内の2試合は設定(`details[i].config`)が同一で、実行し直すと別の配置になった。
  勝敗はセンサ誤差などで試合ごとに変わりうるが、配置のばらつきを見るには `--num-validation 1` を複数回実行する必要がある。
  Discord で参加者がこの挙動を質問(9/10)しており、運営が 9/15 に「評価サーバーの検証を再現していて意図的です」と投稿しているが、ログ上はどの質問への返信か確認できない

### シミュレーション設定(ユース部門)

| 項目 | 値 | 出典 |
|---|---|---|
| tick | 1秒(`baseTimeStep: 1.0`) | `common/R8_contest_youth_mission_config.json` |
| 制限時間 | 1800秒(`maxTime`) | `ruler.json` |
| 戦域 | `dLine` = `dOut` = 150km。`regardDefenseLineAsPenaltyLine: true` なので東西方向も ±150km を超えると場外 | `ruler.json` |
| Agent の行動判断周期 | modelConfig の `interval.step` で指定(BenchMark は1秒、SimpleAgent は3秒)。評価でも提出物の値がそのまま使われ、1秒でも規約上問題ない(運営回答 10/16) | 各 `config.json` |

## エージェントの実装

### 提出モジュールの4関数

```python
def getUserAgentClass(args): ...        # Agent クラスを返す
def getUserAgentModelConfig(args): ...  # modelConfig(dict)を返す。通常は config.json を読む
def isUserAgentSingleAsset(args): ...   # True: 1機1Agent(S方式) / False: 編隊で1Agent(M方式)
def getUserPolicy(args): ...            # StandalonePolicy のインスタンスを返す
```

`args` には `args.json` の内容に `userModelID` を足したものが渡る。

### Agent クラス

S方式は `SingleAssetAgent`(担当機を `self.parent` で参照)、M方式は `Agent`(`self.parents` の dict で参照)を継承する。

| メソッド | 呼ばれる時 | 役割 |
|---|---|---|
| `initialize()` | 生成時に1回 | modelConfig の読み込み。**`super().initialize()` を必ず呼ぶ** |
| `validate()` | シミュレーション開始時に1回 | Ruler 等に依存する初期化(戦域寸法、陣営座標系) |
| `observation_space()` / `action_space()` | 随時 | gymnasium の Space を返す |
| `makeObs()` | 毎 step | observables → Policy に渡す Observation |
| `deploy(action)` | 毎 step | action を解釈して目標(方向、速度、射撃)を決める |
| `control()` | 毎 tick(1秒) | 機体への commands を書く |
| `perceive()` / `behave()` | 毎 tick | 任意 |

**commands は `control()` で毎 tick 書くこと。** 基底クラスの `Agent::control()` は毎 tick commands を空にリセットするため、
`deploy()` でだけ書くと次の tick で消える。また射撃フラグは1回出したら下ろす(立てたままだと毎 tick 射撃要求になる)。

### 座標系

- 基準座標系は NED(North-East-Down)、地表が z=0。高度10,000m は z=-10000
- observables 中の `MotionState` / `Track3D` / `Track2D` は、**必ず `.transformTo(self.getLocalCRS())` で変換してから使う**。
  変換せずに位置や方向を取り出すと別の座標系の値になる(実測で数十km・数十度ずれた)
- 機体に渡す方向ベクトルは、`MotionState(parent.observables["motion"]).dirAtoP(dstDir, pos, self.getLocalCRS())` で機体側の座標系に戻す
- `BasicAgentUtility.util.TeamOrigin` で陣営座標系(自陣営の進行方向が +x、防衛ライン中央が原点)に変換すると、Red/Blue を同じロジックで書ける
  - `relPtoB` / `relBtoP` は回転のみ、`absPtoB` / `absBtoP` は平行移動込み
- Ruler の情報は `self.manager.getRuler()().observables()` から取る(`dOut`, `dLine`, `eastSider` 等)

### observables(機体から受け取る情報)

`self.parent.observables`(nljson)。`at_p("/a/b")` で JSON pointer 形式の取得、`contains_p()` で存在確認、末尾に `()` で Python の値に変換する。
全項目は `simulator/doc/src/tutorial/r8_contest_agent_observables_and_commands.dox`。よく使うもの:

| キー | 内容 |
|---|---|
| `/isAlive` | 生存中か。撃墜後の observables は `{"isAlive": false}` だけになる |
| `/motion` | 自機の `MotionState` |
| `/sensor/track` | **編隊で共有・統合された彼機の `Track3D` リスト**(レーダ由来)。通常はこれを使う |
| `/sensor/radar/track` | 自機レーダの `Track3D` リスト |
| `/sensor/irst/track` | 自機 IRST の `Track2D` リスト(方位のみ) |
| `/sensor/mws/track` | 自分を狙う誘導弾の `Track2D` リスト(方位のみ) |
| `/weapon/remMsls` | 残弾数 |
| `/weapon/launchable` | 射撃可能か(残弾あり、かつ人間介入モデルの記憶枠が空いている) |
| `/weapon/missiles` | 自機の誘導弾ごとの `isAlive` / `hasLaunched` / `launchedT` / `mode`(`guided` / `self` / `memory`)/ `target` |
| `/shared/fighter/<機体名>` | 味方機の observables。撃墜された味方の誘導弾情報もここから取れる |

### commands(機体に渡す指令)

```python
self.commands[parent.getFullName()] = {
    "motion": {...},
    "weapon": {"launch": bool, "target": track3d.to_json()},
}
```

飛行制御モードは既定で `fromDirAndVel`。`parent.setFlightControllerMode("direct")` で切り替えられる。
ユース部門の `PlanarFlightController` の実際の解釈(`simulator/user_plugins/r8_contest_models/src/PlanarFighter.cpp`):

- `fromDirAndVel`
  - 方向: `dstDir`(3次元ベクトル。**z成分は捨てられ水平面に射影される**)または `dstTurnRate`(旋回率 [rad/s]、右が正)のどちらか一方
  - 速度: `dstV` / `dstAccel` / `dstThrust` / `dstThrottle` のどれか一方。`dstV` は「1秒で到達する加速度」に換算され、性能上限でクリップされる
  - `dstAlt` やピッチ指示は効かない(高度は常に10,000m)
- `direct`
  - `yaw`: -1〜+1(正規化した旋回率。負が左)。`roll` / `pitch` は無視される
  - `throttle`: **0〜1**、または `accel`: **-1〜+1** のどちらか一方(資料では説明文が入れ替わっている。「配布資料と実装の差異」を参照)
  - v1.0.2 では `yaw` が常に0として返され旋回できなかった(Discord で参加者が報告)。v1.1.0 の変更内容に「direct モードにおけるパラメータ不具合を修正」とあり、コード上も計算した `yaw` を返している(`PlanarFighter.cpp` L113)

#### 左右の旋回性能の差

**左旋回の旋回率の上限が右旋回より小さい**。`calcMotion` などで旋回率を `[min(pitchMin, yawMin), max(pitchMax, yawMax)]` にクリップしており(`PlanarFighter.cpp` L20-23、L157-159)、ピッチ側の上限(引き起こし側)が右旋回にだけ加わるため。

- 運営は 2026-10-27 に「現行版のまま利用することは違反ではない」「次回のシミュレータ更新で、左旋回を右旋回と同じ上限にする。この差に依存したモデルは挙動が変わる可能性がある」と発表している
- 参加者の実測(v1.0.2、Discord 9/2): 速度350〜400m/s で右12.4°/s・左5.0°/s。約205m/s 未満では逆に左のほうが速い。この数値は自分では測っていない

### 射撃

- 射撃は `"weapon": {"launch": True, "target": Track3D}` を出す。出した瞬間に撃てるわけではなく、人間介入モデルが記憶し、**3秒後に承認されて発射**される
  - 記憶できる射撃指示は1組だけ。記憶中に出した射撃指示は無視される
  - 承認時に、その時点で撃てるか(`isLaunchableAt`)を再判定する
- `parent.isLaunchableAt(track)` が見ているのは「残弾あり」「記憶枠が空いている」「目標が有効」だけ。
  **ユース部門の設定では射程の判定はない**(`launchRangeLimit: -1`)。射程外でも撃ててしまい、外れれば命中率スコアが下がる
- 射程の目安は `BasicAgentUtility.util` の関数で計算できる(引数は `parent`, 自機 `MotionState`, 目標 `Track3D`, `shooter_head_on`)
  - `calcRHead` / `calcRTail`: 目標が直ちにこちらを向いた / 背を向けた場合の自機の射程
  - `calcRNorm`: 現在距離を RTail=0、RHead=1 で正規化した値
  - `calcRHeadE` / `calcRTailE` / `calcRNormE`: 相手からこちらへの射程
- 誘導弾は `PlanarMissile`(`EkkerMissile` の運動を水平面に拘束したもの)。射程は `R8ContestYouthMissileRangeTable.npz` のテーブルで計算される

### センサの実際の挙動(実測)

BenchMark 同士の対戦中に、観測値と真値を比較した結果。

| センサ | 探知範囲 | 得られる情報 | 誤差 |
|---|---|---|---|
| レーダ | 戦闘機に対して約80km、護衛対象機に対して約160km(RCS が16倍のため) | 3次元の位置・速度(`Track3D`) | 位置で100〜700m程度、高度方向にも数百mぶれる |
| IRST | 距離無制限(開始直後の約200kmで5機すべてを探知) | **方位と方位変化率のみ**(`Track2D`)。距離は分からない | 方位で0.2〜0.6度程度 |
| MWS | 自分を捕捉したシーカを持つ誘導弾 | 方位のみ(`Track2D`) | 設定上は誤差0 |

- MWS は、シーカが自機を追尾している誘導弾しか検知しない(`isEsmIsh: true`)。目標を見失った弾(`memory` モード)や僚機を狙った弾は、自機に当たる場合でも検知されない。
  誘導弾はレーダにも IRST にも映らない。参加者が 10/6 に改善を要望し、運営は「発生確率がかなり低そうなため一旦保留」と回答している(10/9)

- `/sensor/track`(編隊で共有された航跡)は、味方のどれかのレーダが捉えている彼機だけが入る。
  IRST の方位は統合されないので、味方機の分は `/shared/fighter/<機体名>/sensor/irst/track` から自分で集める
- 遠距離の彼機の位置を知るには、複数機の IRST 方位を組み合わせる(三角測量)などの工夫が要る。
  ただし**航跡リストの並び順を使って味方機の航跡と照合することは禁止**されている(「運営の暫定ルール」を参照)
- 運営の対応状況(Discord)
  - レーダが真値でなく確率的な探知・誤差ありになっている件(参加者の質問 8/31、10/12)について、運営は「ドキュメントの方を実装に合わせて修正することが決定」「配布物 v1.1.0 の Docker 環境＝投稿サーバー環境」と回答している(10/13)。つまり実装の挙動が正
  - IRST に位置が含まれない件は、参加者が 9/7 に報告している。運営の回答は見当たらない
  - v1.1.0 で「IRST航跡UUIDの維持、味方機間の航跡マージ、撃墜機の運動情報共有、レーダ観測速度計算等の不具合を修正」と発表されている
  - v1.1.0 で護衛対象機の RCS・IR 放射強度・最大速度のランダム化は廃止され、基準値固定になった(護衛対象機が約160kmで探知される実測と整合する)

## 運営の暫定ルール(2026-10-27)

運営が Discord で v1.1.0 の不具合に対する暫定ルールを発表している。1・2 の違反は失格となる可能性がある。いずれも次回のシミュレータ更新で修正予定。

1. **観測できない情報の取得(両部門)**: 判断に使ってよいのは、自機・味方機の観測データ(センサの航跡、データリンクの情報を含む)と、時刻・ルールなどの公開情報だけ。
   これ以外の方法で相手の機体・ミサイル・エージェントの情報を得ることや、シミュレータ内部のオブジェクトを参照・変更することは禁止
   - 例: `self.manager.getAssets()` などで相手の機体オブジェクトを参照すること(参加者の質問 10/23 に、運営はこの暫定ルールを参照するよう回答)
   - `/sensor/track` の各要素の `truth`(航跡が指す機体の UUID。`simulator/include/Track.h` L40)は「自機の observables として提供される正規の観測データ」なので、同一目標の追跡・対応付けに使ってよい(運営回答 10/28)
2. **IRST 航跡の並び順(両部門)**: 並び順には意味を持たせない仕様。並び順を使って目標を識別したり、味方機の航跡と照合したりすることは禁止。
   学習の結果としてモデルが並び順の影響を受けている場合は違反としない
3. **左右の旋回性能の差(ユース部門)**: 前述のとおり、現行版のまま利用することは違反ではない

運営の判断基準は「自機のセンサや味方との通信で得られる情報か」。

## 既存のサンプル

| サンプル | 方式 | 内容 |
|---|---|---|
| `Agents/BenchMark`(`BasicAACRuleBasedAgent01`) | S方式・ルールベース | 評価時の初期対戦相手。**護衛対象機の護衛も撃墜も考慮せず、見えた敵と空対空戦闘をするだけ**。パラメータは `config.json`(射撃タイミング `kShoot`、同時射撃数 `nMslSimul`、離脱 `kBreak` など)。仕様は `r8_contest_initial_rulebased_agent.dox` |
| `tutorial/SimpleAgent` | S方式・ルールベース | 最寄りの敵に向かい、`fireRangeKm` 以内なら撃ち、MWS が鳴ったら背を向ける。action は `turn` / `speed` / `target` の Discrete |
| `R8ContestPyAgentSample01` | S/M両対応・強化学習向け | 観測(味方、敵、誘導弾、射程、画像など)と行動(旋回、加減速、射撃対象、射撃閾値)を modelConfig のフラグで組み替えられる。仕様は `r8_contest_agent_sample.dox` |
| `HandyRLSample` | 学習スクリプト | `python main.py R8_contest_youth_sample_S.yaml` 等で学習。手順は `r8_contest_handyrl_sample.dox` |

## 配布資料と実装の差異

配布資料(`r8_contest_scenario.dox` 等)の記述と、v1.1.0 の設定・コード・実測が一致しない点。運営は「配布物 v1.1.0 の Docker 環境＝投稿サーバー環境」と回答している(10/13)ので、実装に合わせて書く。

| 項目 | 資料の記述 | 実装 |
|---|---|---|
| ユース部門のレーダ | 基準探知距離600km、真値を遅滞・欠損なく観測 | 設定は `Lref` 80km(`R8ContestYouthAircraftRadar`)。実測でも約80kmで、位置に誤差がある。運営はドキュメントを実装に合わせて直すと回答(10/13) |
| ユース部門の IRST | 「真の二次元位置」を観測 | `Track2D` は方位のみで距離はない。方位にも誤差がある |
| `direct` モードの `throttle` / `accel` | `throttle` に「加減速による速度指示([-1,+1])」、`accel` に「スロットルによる速度指示([0,+1])」と、説明文が入れ替わっている(`r8_contest_agent_observables_and_commands.dox` L137-138) | `throttle` が 0〜1、`accel` が -1〜+1。範囲外の値はクリップされる |

## ローカル実行の注意点

- `validate.py` は `data/raw/simulator_dist` に移動して実行する。`--myagent-module-path` は相対パスのみ(絶対パスは import に失敗する)
- `--result-dir` を指定しないと、配布物の中に `results/` が作られる(AGENTS.md の対戦テストのコマンドを使う)
- `--num-validation N` の N 試合は同じ初期配置になる(「評価コードの細かい挙動」を参照)
- 配布 whl はバージョン番号据え置きで中身が更新されることがある。差し替えたら `uv sync --reinstall`
- 1試合はローカルで約30秒(BenchMark 同士、可視化なし)
