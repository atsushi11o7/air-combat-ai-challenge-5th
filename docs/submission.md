# 提出物の要件と組み立て方

提出物が満たすべき条件と、このリポジトリで提出物を作る手順をまとめたもの。
要件は配布物の `README.md`(「行動判断を行うプログラムの実装方法」「投稿時の注意点」)、`src/fight.py`・`src/validator.py`、`dockerfiles/` と運営回答に基づく。要件の情報の基準日は2026年11月21日、組み立て方はコンペ終了時(2026年12月18日)の状態。

ルールの全体は [competition-overview.md](competition-overview.md)、Agent の書き方は [agent-implementation.md](agent-implementation.md) を参照。

## 要件

### ファイル構成

```text
<提出物>/
├── __init__.py   必須: 対戦プログラムが最初に import する
├── args.json     必須: 名前は固定。内容は4つの関数の引数になる
└── ...           任意: 設定、実装、学習済みモデルなど、実行に必要なものすべて
```

- zip は、展開直下に `__init__.py` が来る形でも、提出物のディレクトリごと圧縮した形でもよい(運営回答)
- 上限は **zip(圧縮後)で1GB**(運営回答)
- C++ の独自クラスを使う場合は、x86 の Ubuntu で動くようにビルドしておく(配布 README)

### `__init__.py` の関数

| 関数 | 戻り値 |
|---|---|
| `getUserAgentClass(args)` | Agent クラス |
| `getUserAgentModelConfig(args)` | Agent の modelConfig(dict)。通常は `config.json` を読んで返す |
| `isUserAgentSingleAsset(args)` | `True`: 1機に1 Agent(S方式) / `False`: 4機を1 Agent(M方式) |
| `getUserPolicy(args)` | `StandalonePolicy` のインスタンス |

- 4つとも `src/fight.py` が `hasattr` で存在を確認し、なければ失敗する
- `args` は `args.json` の内容に `userModelID` を足した dict
- 配布サンプルにある `getBlueInitialState` は呼ばれない(配布 README)

### 読み込まれ方

- `validate.py` は `--myagent-module-path` の `/` を `.` に置き換えたモジュール名で import する。そのため、パスは**実行時のカレントディレクトリからの相対パス**で指定する
- `args.json` は対戦プログラムがカレントディレクトリ基準で開く。提出物の中から自分のファイルを開くときは、`__file__` を基準にする
- 提出物の中のモジュールどうしは**相対 import** で読む(提出物の置かれる場所やパッケージ名は環境によって変わる)

### 実行環境

- x86 の Ubuntu、CPU 実行、**インターネット接続なし**
- 配布物の `docker compose up` で構築される環境と同じ(運営回答)。Python 3.10(Miniconda)に、主に次のものが入っている(`dockerfiles/Dockerfile.cpu`)
  - `torch==2.7.0`(CPU 版)、`tensorflow==2.13.0`、`pandas==2.1.4`、`scikit-learn==1.6.1`、`lightgbm==4.5.0`、`timeout-decorator==0.5.0`、`opencv-python-headless==4.11.0.86`
  - シミュレータ本体と配布プラグインの whl、`ray[default,tune,rllib]==2.46.0`(`dist/linux/requirements.txt`)
- この環境にないライブラリは提出物に同梱する。純 Python のライブラリを同梱して相対 import で使うのは問題ない(運営回答)。開発環境の `rl` グループ(`hydra-core` など)はない

### 実行時の制限

| 項目 | 内容 |
|---|---|
| 行動判断の時間 | 1ステップの**陣営全体の `Policy.step()` の合計**が3秒以内。超えると、その陣営の全機の行動が行動空間からランダムに選ばれ、対戦は続く。Agent の `makeObs` / `deploy` / `control` は計測の対象外 |
| 例外 | `Policy.step()` の例外は無効試合(双方0点)。Agent 側の例外は `fight.py` では捕捉されない |
| メモリ | 7.5GB。`tracemalloc` で測るので、対象は Python 側の割り当てだけ |
| 1回の対戦の時間 | 2時間。2戦闘と、両陣営の計算・シミュレーションの時間をすべて含む(運営回答) |
| 投稿時の検証 | BenchMark との3戦の合計が約2.5時間(9000秒)以内。超えると検証失敗(運営回答) |
| 判断周期 | modelConfig の `interval.step` の値がそのまま使われる。1秒でもよい(運営回答) |

エラーなどで無効になった投稿は、1日6件の投稿数に数えない(運営回答)。

### 判断に使ってよい情報

自機・味方機の観測データと、時刻・ルールなどの公開情報だけ。`self.manager.getAssets()` などでシミュレータ内部のオブジェクトを参照すること、IRST 航跡の並び順で目標を識別することは禁止(違反は失格の可能性あり)。詳細は [agent-implementation.md](agent-implementation.md) の「観測情報の利用に関するルール」。

### 対戦ログ

`makeObs` の戻り値はログに保存される。JSON にできない型を混ぜるとログが残らない。容量の上限などは [agent-implementation.md](agent-implementation.md) の「評価コードの細かい挙動」を参照。

## このリポジトリでの組み立て方

実装は `src/acac/` に置き、提出物の入口と設定は `submission/<名前>/` に置く。組み立てスクリプトが両者を1つのディレクトリにまとめて zip にする。

| 提出物 | 内容 |
|---|---|
| `submission/bc/` | ニューラルネットの Policy(`policies/standalone.py` の `NeuralStandalonePolicy`)。TokenAgent を M方式で使い、判断は1秒ごと。`args.json` の `deterministic` で、行動をサンプルで選ぶか(`false`)最大確率で選ぶか(`true`)を切り替える |
| `submission/ppo_open/` | `bc` と同じ Policy に、開始直後のルール(`config.json` の `opening_*`)を足したもの。最終提出に使った。`args.json` は `deterministic: true` と `fire_rnorm_max: 0.3`。場外のルールは `config.json` に `boundary_penalty` と `boundary_margin` を足すと有効になる(最終提出では使っていない) |

- `args.json` で上書きできるのは、重みの形を変えない `fire_rnorm_max` だけ(`__init__.py` の `getUserPolicy`)
- 開始直後のルールの値は、学習の player(`training/env/players.py` の `token_open`)と同じにする。違うと、学習していない動きになる

テスト提出したルールベースは削除した(コミット `7b40149` に残る)。

```text
submission/<名前>/                 data/interim/submissions/<名前>/
├── __init__.py   ─┐                ├── __init__.py
├── args.json      ├─ コピー ──→    ├── args.json
└── config.json   ─┘                ├── config.json
                                    ├── acac/          ← src/acac/ の推論に使う部分
src/acac/ ─────── 一部をコピー ──→  ├── model.pt       ← --model のチェックポイントから
                                    └── model.json        ネットワークの設定と重みだけ取り出す
```

### 手順

```bash
# 組み立て(data/interim/submissions/<名前>/ と <名前>.zip ができる)
python -m acac.tools.build_submission <名前> [--model <チェックポイント>]

# 組み立てたもので BenchMark と対戦する(/workspace から実行)
python data/raw/simulator_dist/validate.py --youth 1 \
  --myagent-module-path data/interim/submissions/<名前> \
  --opponent-module-path data/raw/simulator_dist/Agents/BenchMark \
  --common-dir data/raw/simulator_dist/common \
  --num-validation 1 --result-dir data/interim/results/<名前>
```

### 組み立てスクリプトがすること

- `src/acac/` のうち、`BUNDLED_PATHS`(`__init__.py`、`agents/`、`policies/`、`models/`)だけを同梱する。学習用のコードを提出物に入れないため
- `--model` を指定すると、チェックポイントからネットワークの設定(`model_config`)と重み(`state_dict`)だけを取り出して `model.pt` に保存する。オプティマイザの状態などは入れない。どのチェックポイント・エポックから作ったか、組み立てたときのコミットを `model.json` に残す。入口の `__init__.py` は `model.pt` を `__file__` 基準で読む
- 次を検査し、満たさなければ失敗する
  - `__init__.py` と `args.json` があり、`__init__.py` に4つの関数が定義されている
  - 同梱したコードに `import acac` / `from acac ...` の絶対 import がない
  - 相対 import が、提出物の外や同梱していないモジュール(`training/` など)を指していない
  - スモークテスト: 別プロセスで、インストール済みの `acac` を import できなくしたうえで提出物を import し、4つの関数を呼べる(`getUserPolicy` が `StandalonePolicy` を返す)
  - zip が1GB以下

### 注意点

- 開発環境には `acac` がインストールされているので、絶対 import はローカルでは動いてしまい、評価環境でだけ失敗する。入口からは `from .acac...`、パッケージ内も相対 import で書く
- `submission/<名前>/__init__.py` は組み立て後のディレクトリでしか import できない(`acac/` が隣にないため)
- 学習済みの重みは gitignore の対象なので、組み立て時に `--model` で同梱する。`model.json` のコミットと提出物の中身を一致させるため、コードの変更はコミットしてから組み立てる

## 投稿前の確認

- [ ] 組み立てスクリプトが検査を通った
- [ ] 組み立てたディレクトリで BenchMark との対戦がエラーなく終わる(`validation_results.json` の `status` が `success`)
- [ ] 1ステップの判断時間に余裕がある(3秒は陣営全体の合計)
- [ ] 評価環境にないライブラリを import していない
- [ ] 内部の情報を参照していない
- [ ] 投稿先がユース部門のタスク(`task_key`: `5564d022dac44dd498c97aa82efab260`)になっている
