# AGENTS.md

## プロジェクト概要

**第5回空戦AIチャレンジ(ユース部門)** 用リポジトリ。主催は防衛装備庁 航空装備研究所(ATLA)、投稿先は SIGNATE。
4機の戦闘機で自陣営の護衛対象機を守りつつ相手の護衛対象機の撃墜を目指す、空戦シミュレータ(`ASRCAISim1`)上の行動判断モデルを開発し、他参加者との対戦レーティングを競う。

- **参加部門: ユース部門**。実装・検証・学習はすべてユース部門の設定(`--youth 1`、`common/R8_contest_youth_*.json`)で行う
- コンペページ(ユース部門): https://user.competition.signate.jp/ja/competition/detail/?competition=42024ceef5064aa6a7f463aac3f26fc2&task=5564d022dac44dd498c97aa82efab260&tab=task
  - `competition_key`: `42024ceef5064aa6a7f463aac3f26fc2`
  - `task_key`(ユース部門): `5564d022dac44dd498c97aa82efab260`。SIGNATE CLI の提出先はこれ(`signate submit --task_key ...`)。オープン部門のタスクに提出しない
- 締切: 2026-12-18 23:59
- 提出上限: 1日6件
- 配布シミュレータ: `data/raw/simulator_dist/`(v1.2.0)
- ルール・スコア・機体性能の概要は `docs/competition-overview.md`、シミュレータの構成と仕組み(パッケージ、プラグイン、Gym 環境としての入出力)は `docs/simulator-architecture.md`、エージェントの実装方法(Agent API、observables / commands、座標系、射撃、センサの実測値)は `docs/agent-implementation.md`、HandyRL による強化学習の仕組みは `docs/handyrl.md`、提出物の要件と組み立て方は `docs/submission.md`、強化学習の設計(構成、学習用の環境、観測・行動・ネットワーク)は `docs/rl-design.md`、ネットワークの構造は `docs/network.md`。空戦とシミュレータの用語は `docs/glossary.md`。オープン部門とはルールが異なるので混同しない

## 評価環境の制約(提出物が満たすべき条件)

- x86 Ubuntu・CPU実行・**インターネット接続なし**
- 1回の行動判断は3秒以内(超えると行動空間からランダムサンプリング)、メモリ上限7.5GB
- 評価環境は配布物の `docker compose up` で構築される環境と同じ(`torch==2.7.0`, `pandas`, `scikit-learn`, `lightgbm` 等。`data/raw/simulator_dist/README.md` 参照)。そこにないものは提出物に同梱する(純 Python のライブラリの同梱は可)。`rl` グループ(`hydra-core` 等)は提出物から import しない
- 提出物は `__init__.py`(`getUserAgentClass` / `getUserAgentModelConfig` / `isUserAgentSingleAsset` / `getUserPolicy`)と `args.json`、学習済みモデル等を含むディレクトリの zip。上限は zip(圧縮後)で1GB
- 投稿時の検証(BenchMark との3戦)は合計約2.5時間(9000秒)以内に終わる必要がある。超えると検証失敗
- **判断に使ってよいのは自機・味方機の観測データと、時刻・ルールなどの公開情報だけ**。`self.manager.getAssets()` 等でシミュレータ内部のオブジェクトを参照すること、IRST 航跡の並び順で目標を識別・照合することは禁止(運営の暫定ルール 2026-10-27、違反は失格の可能性あり)。学習時に Agent の外側(報酬、教師ラベル、学習時だけの Critic)で内部の情報を使うのは可(運営回答 2026-11-04)。詳細は `docs/agent-implementation.md` の「観測情報の利用に関するルール」

## セットアップ・コマンド

- Python は 3.10 固定。環境構築手順は `README.md`
- 依存追加: `uv add`(RL用は `uv add --group rl`)。`pip install` は使わない
- 依存を変更したら `uv lock` を実行し、`uv.lock` をコミットする
- Lint: `ruff check --fix .` / Format: `ruff format .`
- 対戦テスト(**必ず `--youth 1`**。`--myagent-module-path` はカレントディレクトリからの相対パスで指定、絶対パス不可):

  ```bash
  cd data/raw/simulator_dist
  python validate.py --youth 1 --myagent-module-path Agents/MyAgent --num-validation 1 \
    --result-dir ../../interim/results
  ```

  `data/raw/` を汚さないよう `--result-dir` は必ず `data/interim/` 配下を指定する(既定値 `./results` だと配布物の中に書き込まれる)。
  `--num-validation N` の N 試合は同じ初期配置になるので、配置を変えて複数試合を見るときは `--num-validation 1` の実行を繰り返す(結果ディレクトリは実行ごとに分ける)。
  結果は `data/interim/results/{myagent-id}/validation_results.json`。動画は `--replay 1` で保存し、`xvfb-run python replay.py --youth --movie-dir ../../interim/results` で作成

## コードスタイル

- Lint/format は **ruff**(`line-length=100`, `target-version=py310`, ルール: `E,F,I,B,UP`、`E501`は無視)
- コミット前に `ruff check --fix .` と `ruff format .` を通す
- マジックナンバーや非自明な仕様(シミュレータのエッジケース等)のみコメントを残す
- Docstring は Google 形式(`Args:` / `Returns:` / `Raises:` / `Attributes:`)。本文は日本語

## Git運用

- **base branch**: `main`
- **ブランチ命名規則**: `feature/<topic>`
- **コミットメッセージ**: タイトル1行のみ・英語の命令形・〜72文字・本文なし・`Co-Authored-By` フッターなし。例: `Add rule-based agent baseline`, `Fix missile launch timing`
- 1コミット = 1論理変更。`git add -A` ではなく対象ファイルを明示的に stage する
- `feature/<topic>` を切って作業し、PR経由でレビュー後 `main` へマージする。`main` への直接コミットはしない

## Pull Request

- 本文の言語: 日本語
- 本文の構成: 「変更内容」「背景・目的」

## Issue

- 本文の言語: 日本語
- 本文の構成: 種類に応じて使い分ける
  - バグ報告: 概要 / 再現手順 / 期待する挙動 / 実際の挙動
  - 機能要望: 概要 / 背景・目的 / 提案内容
  - タスク: 概要 / 背景・目的 / やること / 完了条件

## ディレクトリ方針

- `data/` … データ一式(`data/README.md` 以外はgitignore対象)。Cookiecutter Data Science の `data/` 構成に倣う
  - `data/raw/` … SIGNATE配布物そのまま(`simulator_dist/`, `tutorial/`, `sample_submit/`)。手を加えない
  - `data/interim/` … 途中の生成物(対戦ログ、リプレイ等)
  - `data/processed/` … 学習用に整形したデータセット
- `docs/` … コンペに関する資料
- `submission/` … 提出物の入口と設定(`__init__.py`, `args.json` 等)。実装は `src/acac/` に置き、`python -m acac.tools.build_submission <名前>` で `data/interim/submissions/` に組み立てる。学習済み重みや提出用zipはgitignore対象
- `.devcontainer/` … 開発環境定義
- `src/acac/` … 実装一式(エージェント、学習・評価コード)。src レイアウトのパッケージとして編集可能な形でインストールされ、`import acac` で使う。提出物に同梱するため、パッケージ内は相対 import で書く

## 秘密情報の扱い

- `.env` は秘密情報。明示的な許可がない限り閲覧・編集しない。トークンやAPIキーの値はユーザー自身が設定する
- 新しい環境変数を足すときは `.env.example` を更新する
- `GH_TOKEN` や SIGNATE の認証情報(`~/.signate/`)はログや出力に出さない
