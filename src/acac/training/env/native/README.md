# rdseed_fix: AMD Zen 5 の RDSEED の不具合を避ける

学習・評価のワーカーに `LD_PRELOAD` で読み込ませる小さな共有ライブラリ。提出物には入れない(評価環境には関係しない)。

## 症状

並列でワーカーを動かすと、試合の開始(`env.reset()`)が次のエラーで頻繁に失敗する。エラーに出る UUID は毎回同じ値。

```text
Entity with the given uuid (for track) '9bf49a6a-0755-4953-811f-ce125f2683d5' is already registered.
```

## 原因

AMD Zen 5 の CPU の RDSEED 命令の不具合(AMD-SB-7055 / CVE-2025-62626)。RDSEED が成功を報告したまま 0 を返すことがある。

- libstdc++ の `std::random_device` はこの命令で乱数を作る
- シミュレータは `boost::uuids::random_generator` で各エンティティの UUID を作り、その乱数の元に `std::random_device` を使う。元の乱数が 0 になると、毎回同じ UUID(`9bf49a6a…`)ができる
- 1試合で数百の UUID を作るので、同じ値が2回出ると登録で衝突する

この開発環境(Ryzen 7 9700X)での実測:

- `std::random_device` が 0 を返した回数: 200万回中 55〜748回(正常ならほぼ0)
- 12並列で `reset` を繰り返すと、12プロセス中11が1〜2回目で失敗した。1プロセスずつなら900回すべて成功した(負荷がかかると起きやすい)

根本的な対処は BIOS(AGESA)の更新だが、他への影響を避けるため更新しない。

## 対処

`std::random_device::_M_getval()`(乱数を1つ返す関数)を、OS の乱数 `getrandom(2)` を使う関数で置き換える。シミュレータの `libCore.so` はこの関数を libstdc++ から動的に参照しているので、`LD_PRELOAD` で先に読み込ませたライブラリの定義が使われる。シミュレータと配布物には手を加えない。

- 置き換えた後: 0 は200万回中0回、12並列で `reset` 1800回の失敗も0回
- `rdseed_fix.map` は記号の版(`GLIBCXX_3.4.18`)を付けるための version script

## 使われ方

`../rdseed_fix.py` が扱う。`VecEnv` がワーカーを起動する前に呼ぶ。

1. gcc でビルドし、`data/interim/native/librdseed_fix.so` に置く(ソースが新しくなったら作り直す)
2. 環境変数 `LD_PRELOAD` に足す。`spawn` で起動したワーカーはこれを引き継ぐ

- 環境変数 `ACAC_RDSEED_FIX=0` で無効にできる
- gcc がない場合は警告を出して、置き換えずに続ける
- `LD_PRELOAD` は起動時にしか効かないので、すでに動いているプロセス(pytest の中で直接作る Worker など)には効かない。並列でなければ失敗はほぼ起きない
