# エージェント実装ガイド(ユース部門)

配布シミュレータ(`ASRCAISim1` v1.2.0 配布版)でエージェントを実装するための要点をまとめたもの。
ルール(何を競うか)は [competition-overview.md](competition-overview.md)、シミュレータの構成と仕組みは [simulator-architecture.md](simulator-architecture.md) を参照。

配布物の資料とコードを読み、一部は実際にシミュレーションを動かして確認した。対象は v1.2.0 配布版、情報の基準日は2026年12月5日。
**配布資料の記述と実装が異なる箇所があり、その場合は実装と実測に基づいて書いている**(「配布資料と実装の差異」の節を参照)。

大会公式 Discord の運営発表・回答と、参加者の報告も反映した。
運営の発表・回答と参加者の報告・推定は区別して書いている。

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

- 評価サーバーは `validate.py` と同じ `Fight` クラスで動く(運営回答)
- **タイムアウト(既定3秒)は、1ステップ分の陣営全体の `Policy.step()` 呼び出しの合計にかかる**。
  超えると、その陣営の全機の action が行動空間からランダムサンプリングされ、対戦は続く(エラーにはならない。運営回答)。
  計測対象は `Policy.step()` だけで、Agent の `makeObs` / `deploy` / `control` は含まない
- `Policy.step()` で例外が出ると無効試合(双方0点)になり、対戦が打ち切られる(運営回答「エラーで対戦が止まったら無効試合」)。
  Agent 側(`makeObs` 等、`env.step()` の内部)の例外は `fight.py` では捕捉されない
- 結果の `step_count` は `env.step()` の回数で、秒数ではない。1ステップで進む時間は、各 Agent の判断周期や終了時刻に依存する。外部に行動を要求する全 Agent の判断周期が3秒で揃っている場合、通常は1ステップで3秒進む
- 射撃弾数は「初期弾数 − 残弾数」で、撃墜された機体が撃った分も含む。命中数は `Hit` イベントで数える
- メモリ上限(7.5GB)は `tracemalloc` で測っており、Python 側の割り当てだけが対象
- `makeObs` の戻り値は対戦ログに保存される。`numpy.ndarray` は list に変換されるが、JSON 化できない型を混ぜるとログが残らない
- 投稿サイトでダウンロードできる対戦ログは、1試合・エージェントごとの logs のメモリ占有量が約86MBを超えると、observations・actions・infos が保存されない。
  メモリ上のサイズは JSON の約1.5〜2倍になることがある(運営回答)
  上限の判定は**自陣営の logs だけ**で行う。出力サイズではなく実行中のメモリ使用量で測るため、zlib 圧縮や base64 化をしても上限に触れればログは残らない可能性がある(運営回答 11/13)
- `makeObs` が numpy 配列ではなく文字列(を含む dict)を返しても、規約・評価環境の上で問題ない(運営回答 11/13)
- 投稿サイトのログに入るのは自分の陣営の記録だけで、内容は `makeObs` の出力。ログは1戦闘ごとに直近の結果で上書きされるため、画面の戦績(2戦闘単位)と残っているログの試合は一致しないことがある(運営回答 11/13)
- 参加者の報告(オープン部門)では、logs の大きさの97〜98%を observations が占めていた。`fight.py` の `update_logs` が numpy 配列を Python の list に変換するため、数値1個あたり約32バイトになる
- **`validate.py` の `--num-validation N` は、N 試合とも同じ初期配置になる**。`src/validator.py` が `Fight` の生成直後に1回だけ `set_match()`(初期配置と護衛対象機の周回方向の抽選)を呼び、以降は `run()` を繰り返すだけのため。
  実測でも、1回の実行内の2試合は設定(`details[i].config`)が同一で、実行し直すと別の配置になった。
  勝敗はセンサ誤差などで試合ごとに変わりうるが、配置のばらつきを見るには `--num-validation 1` を複数回実行する必要がある。

### シミュレーション設定(ユース部門)

| 項目 | 値 | 出典 |
|---|---|---|
| tick | 1秒(`baseTimeStep: 1.0`) | `common/R8_contest_youth_mission_config.json` |
| 制限時間 | 1800秒(`maxTime`) | `ruler.json` |
| 戦域 | `dLine` = `dOut` = 150km。`regardDefenseLineAsPenaltyLine: true` なので東西方向も ±150km を超えると場外 | `ruler.json` |
| Agent の行動判断周期 | modelConfig の `interval.step` で指定(BenchMark は1秒、SimpleAgent は3秒)。評価でも提出物の値がそのまま使われ、1秒でも規約上問題ない(運営回答) | 各 `config.json` |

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
- Ruler の情報は `self.manager.getRuler().observables()` から取る(`dOut`, `dLine`, `eastSider` 等)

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
    - `dstTurnRate` は旋回率の上限でクリップされる(1 rad/s を指示して、300m/s で 9.5°/s。実測)
    - オープン部門の `R8ContestMassPointFighter.cpp` は `dstTurnRate` を読んだ直後に例外を投げるため使えない(Discord で参加者が報告、ソースで確認)。ユース部門の `PlanarFighter.cpp` にこの問題はない
  - 速度: `dstV` / `dstAccel` / `dstThrust` / `dstThrottle` のどれか一方。`dstV` は「1秒で到達する加速度」に換算され、性能上限でクリップされる。最高速度より大きい `dstV`(例: 2000)を指示すれば最大加速になる
  - `dstAlt` やピッチ指示は効かない(高度は常に10,000m)
- `direct`(v1.2.0 で動作を実測で確認)
  - `yaw`: -1〜+1(その速度での最大旋回率で正規化した旋回率。負が左)。`yaw=0.5` で最大の半分の旋回率になる。範囲外の値(3)は ±1 にクリップされる。`roll` / `pitch` は無視される
  - `accel`: **-1〜+1**(最大減速〜最大加速)、または `throttle`: **0〜1** のどちらか一方(資料では説明文が入れ替わっている。「配布資料と実装の差異」を参照)。`accel=±1` は `dstV` で最高速度・0 を指示したときと同じ加減速になる。範囲外の値(3)は +1 にクリップされる。`throttle=0` では最低速度まで減速する
  - v1.0.2 では `yaw` が常に0として返され旋回できなかった(Discord で参加者が報告)。v1.1.0 で修正されている

#### 速度と加減速

v1.2.0 で実測した値(高度10,000m):

| 項目 | 値 |
|---|---|
| 最高速度 | 約550m/s(550〜553m/s で頭打ち) |
| 最低速度 | 約121m/s(これより遅くならない) |
| 加速 | 約270→550m/s に約150秒。速いほど加速が鈍る(270m/s 付近で約3.5m/s²、500m/s 付近で約1m/s²) |
| 減速 | 約550→121m/s に約100秒。最初の10秒で約150m/s 落ちる |

#### 左右の旋回性能

v1.2.0 で、旋回率の上限は全モードで左右共通になった(ピッチ・ヨー角速度の上下限4つの絶対値の最大値。配布物 README の更新情報)。
v1.1.0 までは、通常の速度域で右旋回の上限が左旋回より大きかった(最大で約2.5倍)。

v1.2.0 で `fromDirAndVel` の `dstDir` で真横を指示して実測した旋回率(高度10,000m):

| 速度 | 右旋回 | 左旋回 |
|---|---|---|
| 200m/s | 4.87°/s | 4.87°/s |
| 300m/s | 9.50°/s | 9.50°/s |
| 380m/s | 12.50°/s | 12.50°/s |

`direct` モードの `yaw=±1` で、加減速しながら測った最大旋回率(速度帯ごとの平均。左右とも同じ):

| 速度 | 100〜150 | 150〜200 | 200〜250 | 250〜300 | 300〜350 | 350〜400 | 400〜450 | 450〜500 | 500〜550 |
|---|---|---|---|---|---|---|---|---|---|
| 旋回率 [°/s] | 5.8 | 4.9 | 6.0 | 8.5 | 10.5 | 12.3 | 11.9 | 10.6 | 9.6 |

最も速く曲がれるのは約380〜400m/s で、最高速度ではかえって旋回が鈍る。

### 射撃

- 射撃は `"weapon": {"launch": True, "target": Track3D}` を出す。出した瞬間に撃てるわけではなく、人間介入モデルが記憶し、**3秒後に承認され、その時点で発射可能なら発射**される
  - 記憶できる射撃指示は1組だけ。記憶中に出した射撃指示は無視される
  - 承認時には `isLaunchableAt` で発射可否を再判定する
- `parent.isLaunchableAt(track)` が見ているのは「残弾あり」「記憶枠が空いている」「目標が有効」だけ。
  **ユース部門の設定では射程の判定はない**(`launchRangeLimit: -1`)。射程外でも撃ててしまい、外れれば命中率スコアが下がる
- 射程の目安は `BasicAgentUtility.util` の関数で計算できる(引数は `parent`, 自機 `MotionState`, 目標 `Track3D`, `shooter_head_on`)
  - `calcRHead` / `calcRTail`: 目標が直ちにこちらを向いた / 背を向けた場合の自機の射程
  - `calcRNorm`: 現在距離を RTail=0、RHead=1 で正規化した値
  - `calcRHeadE` / `calcRTailE` / `calcRNormE`: 相手からこちらへの射程
- 誘導弾は `PlanarMissile`(`EkkerMissile` の運動を水平面に拘束したもの)。射程は `R8ContestYouthMissileRangeTable.npz` のテーブルで計算される

### センサの設定と観測例

BenchMark 同士の対戦中に、観測値と真値を比較した際の観測例(v1.1.0 で測定。v1.2.0 の更新履歴では、センサの変更は IRST の航跡の並び順だけ)。誤差の数値は、その対戦で見られた値の目安であり、統計的な分布や上限を示すものではない。
レーダの探知は確率的で、下記の距離を境に必ず探知・非探知が切り替わるわけではない。

| センサ | 探知範囲 | 得られる情報 | 誤差 |
|---|---|---|---|
| レーダ | 確率的。探知率が5割になる距離は、戦闘機で約85km、護衛対象機で約165km(下の表) | 3次元の位置・速度(`Track3D`) | 位置で100〜700m程度、高度方向にも数百mぶれる |
| IRST | 距離無制限(開始直後の約200kmで5機すべてを探知) | **方位と方位変化率のみ**(`Track2D`)。距離は分からない | 方位で0.2〜0.6度程度 |
| MWS | 自分を捕捉したシーカを持つ誘導弾 | 方位のみ(`Track2D`) | 設定上は誤差0 |

自機のレーダ(`/sensor/radar/track`)が覆域(正面から ±90度)内の彼機を捉えた割合(v1.2.0、ルールベース対 BenchMark の2試合で、毎秒すべての自機と彼機の組を集計):

| 距離 | 60〜70km | 70〜80km | 80〜90km | 90〜100km | 100〜110km | 130〜140km | 150〜160km | 160〜170km | 180〜190km | 200〜210km |
|---|---|---|---|---|---|---|---|---|---|---|
| 戦闘機 | 0.97 | 0.79 | 0.44 | 0.12 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 護衛対象機 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.94 | 0.71 | 0.51 | 0.20 | 0.03 |

- 探知した最大距離は、戦闘機で約114km、護衛対象機で約221km。近くても探知できないことがある(戦闘機で約49km の例)
- 覆域の外(正面から90度超)では一度も探知しなかった
- 別の参加者が作った対戦キットの説明書には「戦闘機が約100km、護衛対象機が約200km」とあり、探知の最大距離として整合する

- MWS は、シーカが自機を追尾している誘導弾しか検知しない(`isEsmIsh: true`)。目標を見失った弾(`memory` モード)や僚機を狙った弾は、自機に当たる場合でも検知されない。
  誘導弾はレーダにも IRST にも映らない。参加者が改善を要望し、運営は「発生確率がかなり低そうなため一旦保留」と回答している

- `/sensor/track`(編隊で共有された航跡)は、味方のどれかのレーダが捉えている彼機だけが入る。
  IRST の方位は統合されないので、味方機の分は `/shared/fighter/<機体名>/sensor/irst/track` から自分で集める
- 遠距離の彼機の位置を知るには、複数機の IRST 方位を組み合わせる(三角測量)などの工夫が要る。
  v1.2.0 で IRST の航跡リストは匿名 UUID の順に並び替えられ、並び順は探知ごとにランダムになった。並び順で味方機の航跡と照合することはできず、ルールでも禁止されている(「観測情報の利用に関するルール」を参照)
- 運営の対応状況(Discord)
  - レーダが真値でなく確率的な探知・誤差ありになっている件(参加者の質問)について、運営は「ドキュメントの方を実装に合わせて修正することが決定」「配布物 v1.1.0 の Docker 環境＝投稿サーバー環境」と回答している。つまり実装の挙動が正。v1.2.0 の配布資料でも、この記述はまだ直っていない
  - IRST に位置が含まれない件は、参加者が報告している。運営の回答は見当たらない
  - v1.1.0 で「IRST航跡UUIDの維持、味方機間の航跡マージ、撃墜機の運動情報共有、レーダ観測速度計算等の不具合を修正」と発表されている
  - v1.1.0 で護衛対象機の RCS・IR 放射強度・最大速度のランダム化は廃止され、基準値固定になった(護衛対象機が約160kmで探知される実測と整合する)

## 観測情報の利用に関するルール

運営が Discord で v1.1.0 の不具合に対する暫定ルールを発表し(2026-10-27)、v1.2.0 で該当する不具合を修正した(2026-11-04)。

1. **観測できない情報の取得(両部門)**: 判断に使ってよいのは、自機・味方機の観測データ(センサの航跡、データリンクの情報を含む)と、時刻・ルールなどの公開情報だけ。
   これ以外の方法で相手の機体・ミサイル・エージェントの情報を得ることや、シミュレータ内部のオブジェクトを参照・変更することは禁止。違反は失格となる可能性がある
   - 例: `self.manager.getAssets()` などで相手の機体オブジェクトを参照すること
   - v1.2.0 で「Agent から、センサによらず本来観測できない相手側の情報を取得できる場合があった。該当する経路からの取得を禁止した」とされている。どの経路かは公表されていない
   - `/sensor/track` の各要素の `truth`(航跡が指す機体の UUID。`simulator/include/Track.h` L40)は「自機の observables として提供される正規の観測データ」なので、同一目標の追跡・対応付けに使ってよい(運営回答)
2. **IRST 航跡の並び順(両部門)**: 並び順には意味を持たせない仕様。並び順を使って目標を識別したり、味方機の航跡と照合したりすることは禁止。
   学習の結果としてモデルが並び順の影響を受けている場合は違反としない。v1.2.0 で並び順はランダムになった
3. **左右の旋回性能の差(ユース部門)**: 暫定ルールでは「現行版のまま利用することは違反ではない」とされていた。v1.2.0 で修正済み

運営の判断基準は「自機のセンサや味方との通信で得られる情報か」。

**学習時の扱い**: 提出するエージェントが自機の観測だけで行動を決めるなら、学習時に Agent の外側でシミュレータ内部の情報を使うことは問題ない(運営回答 2026-11-04)。具体的には次の3つ。

- 報酬(Reward クラス)の計算に、内部の情報(各機の位置・生存・誘導弾の状態など)を使う。配布サンプルの報酬(`R8ContestPyRewardSample01/02`)も `self.manager.getAssets()` を使っている
- 学習中に Callback などで内部の情報を記録し(例: 撃った誘導弾が最終的に命中したか)、教師あり学習のラベルに使う
- 学習時だけ使う価値関数(Critic)の入力に、内部の情報を入れる

## 既存のサンプル

| サンプル | 方式 | 内容 |
|---|---|---|
| `Agents/BenchMark`(`BasicAACRuleBasedAgent01`) | S方式・ルールベース | 評価時の初期対戦相手。**護衛対象機の護衛も撃墜も考慮せず、見えた敵と空対空戦闘をするだけ**。パラメータは `config.json`(射撃タイミング `kShoot`、同時射撃数 `nMslSimul`、離脱 `kBreak` など)。仕様は `r8_contest_initial_rulebased_agent.dox` |
| `tutorial/SimpleAgent` | S方式・ルールベース | 最寄りの敵に向かい、`fireRangeKm` 以内なら撃ち、MWS が鳴ったら背を向ける。action は `turn` / `speed` / `target` の Discrete |
| `R8ContestPyAgentSample01` | S/M両対応・強化学習向け | 観測(味方、敵、誘導弾、射程、画像など)と行動(旋回、加減速、射撃対象、射撃閾値)を modelConfig のフラグで組み替えられる。仕様は `r8_contest_agent_sample.dox` |
| `HandyRLSample` | 学習スクリプト | `python main.py R8_contest_youth_sample_S.yaml` 等で学習。手順は `r8_contest_handyrl_sample.dox` |

## 配布資料と実装の差異

配布資料(`r8_contest_scenario.dox` 等)の記述と、v1.2.0 の設定・コード・実測が一致しない点。運営は「配布物 v1.1.0 の Docker 環境＝投稿サーバー環境」と回答しており、v1.2.0 でも「投稿サーバーも配布データと同環境に更新済み」と告知しているので、実装に合わせて書く。

| 項目 | 資料の記述 | 実装 |
|---|---|---|
| ユース部門のレーダ | 基準探知距離600km、真値を遅滞・欠損なく観測 | 設定は `Lref` 80km(`R8ContestYouthAircraftRadar`)。実測では探知は確率的で、戦闘機を約85kmで5割、最大で約114kmまで探知する。位置に誤差がある。運営はドキュメントを実装に合わせて直すと回答 |
| ユース部門の IRST | 「真の二次元位置」を観測 | `Track2D` は方位のみで距離はない。方位にも誤差がある |
| `direct` モードの `throttle` / `accel` | `throttle` に「加減速による速度指示([-1,+1])」、`accel` に「スロットルによる速度指示([0,+1])」と、説明文が入れ替わっている(`r8_contest_agent_observables_and_commands.dox` L137-138) | `throttle` が 0〜1、`accel` が -1〜+1。範囲外の値はクリップされる |

## ローカル実行の注意点

- `validate.py` は `data/raw/simulator_dist` に移動して実行する。`--myagent-module-path` は相対パスのみ(絶対パスは import に失敗する)
- `--result-dir` を指定しないと、配布物の中に `results/` が作られる(AGENTS.md の対戦テストのコマンドを使う)
- `--num-validation N` の N 試合は同じ初期配置になる(「評価コードの細かい挙動」を参照)
- 配布 whl はバージョン番号据え置きで中身が更新されることがある。差し替えたら `uv sync --reinstall`
- BenchMark 同士・可視化なしでは、ローカルで1試合約30秒の実行例がある。CPUや並列実行数などの測定条件は記録していないため、性能比較の基準には使わない
