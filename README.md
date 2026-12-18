# air-combat-ai-challenge-5th

第5回空戦AIチャレンジ(ユース部門)に参加するためのリポジトリ。コンペは2026年12月18日に終了した。最終提出の内容と、試したことの結果は [docs/rl-design.md](docs/rl-design.md) の「結果」にまとめた。
4機の戦闘機で自陣営の護衛対象機を守りつつ相手の護衛対象機の撃墜を目指す行動判断モデルを開発し、SIGNATE 上で他の参加者と対戦する。

- コンペページ(ユース部門): https://user.competition.signate.jp/ja/competition/detail/?competition=42024ceef5064aa6a7f463aac3f26fc2&task=5564d022dac44dd498c97aa82efab260&tab=task
- ルールの概要: [docs/competition-overview.md](docs/competition-overview.md)
- シミュレータの構成と仕組み: [docs/simulator-architecture.md](docs/simulator-architecture.md)
- エージェントの実装方法: [docs/agent-implementation.md](docs/agent-implementation.md)
- HandyRL による強化学習: [docs/handyrl.md](docs/handyrl.md)
- 提出物の要件と組み立て方: [docs/submission.md](docs/submission.md)
- 強化学習の設計と結果: [docs/rl-design.md](docs/rl-design.md)
- ネットワークの構造: [docs/network.md](docs/network.md)
- 用語集: [docs/glossary.md](docs/glossary.md)
- 開発ルール(エージェント向け): [AGENTS.md](AGENTS.md)

## セットアップ

### 1. 配布物を配置する

配布物は再配布が禁止されているため、このリポジトリには含まれていない。
コンペページのデータダウンロードから取得し、`data/raw/` に展開する。

```
data/raw/
├── simulator_dist/   # simulator_dist.zip を展開したもの
├── tutorial/         # 初級セミナー教材
└── sample_submit/    # sample_submit.zip を展開したもの
```

`pyproject.toml` はシミュレータの whl を `data/raw/simulator_dist/dist/linux/` から参照するので、これがないと依存のインストールもコンテナのビルドもできない。

### 2. 開発コンテナを起動する

1. `.env.example` をコピーして `.env` を作り、値を設定する
2. VS Code で「Dev Containers: Reopen in Container」を実行する

コンテナのビルド時に `uv sync` で依存がインストールされ、コンテナ作成後(`postCreateCommand`)に自作パッケージ `src/acac/` が編集可能な形でインストールされる。シミュレータ(`libCore.so`)が libpython3.10 にリンクされているため、Python は OS 標準の 3.10 を使う。

動作確認:

```bash
python -c "import ASRCAISim1; print('OK')"
```

### 3. エージェント用 skill を入れる

Claude Code / Codex 用の skill は [atsushi11o7/agent-skills](https://github.com/atsushi11o7/agent-skills) で管理しており、このリポジトリにはコミットしていない(`.claude/skills/`, `.agents/skills/` は gitignore 対象)。

```bash
for a in claude-code codex; do
  for s in git-commit gh-pr-create gh-issue-create signate-submit; do
    gh skill install atsushi11o7/agent-skills skills/$s --agent $a --scope project
  done
done
```

更新は `gh skill update --all`。

### 4. SIGNATE CLI にログインする(任意)

CLI から提出する場合だけ必要。Web 画面から提出するなら不要。

```bash
signate token -e <メールアドレス>   # パスワードを聞かれる
```

トークンは `~/.signate/` (Docker ボリューム `signate-config`)に保存されるので、コンテナを作り直しても残る。

## 配布物が更新されたとき

配布 whl はバージョン番号据え置きで中身が更新されることがある(v1.1.0、v1.2.0 で実施済み)。差し替えたら入れ直す。

```bash
uv sync --reinstall
```

`uv.lock` に記録された whl のハッシュも変わるので、`uv lock` で更新してコミットする。

## 対戦テスト

```bash
cd data/raw/simulator_dist
python validate.py --youth 1 --myagent-module-path Agents/MyAgent --num-validation 1 \
  --result-dir ../../interim/results
```

結果は `data/interim/results/0/validation_results.json` に保存される。オプションの詳細は `data/raw/simulator_dist/README.md` を参照。

`--num-validation N` の N 試合はすべて同じ初期配置になる。配置を変えて試すときは、1試合ずつ実行を繰り返す。
