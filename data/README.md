# data

データ一式の置き場所。このファイル以外は Git の管理対象外で、各自の環境で用意する。
構成は Cookiecutter Data Science の `data/` に倣う。

| ディレクトリ | 内容 |
|---|---|
| `raw/` | SIGNATE の配布物そのまま(`simulator_dist/`, `tutorial/`, `sample_submit/`)。手を加えない |
| `interim/` | 途中の生成物(対戦結果、ログ、リプレイ等) |
| `processed/` | 学習用に整形したデータセット |

配布物の取得と配置の手順は、リポジトリルートの [README.md](../README.md) の「配布物を配置する」を参照。
