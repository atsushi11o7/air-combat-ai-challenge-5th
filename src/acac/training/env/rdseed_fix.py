"""AMD Zen 5 の RDSEED の不具合を避けるライブラリを、ワーカーに読み込ませる。

詳細は ``native/README.md``。
"""

import os
import subprocess
import sys
import warnings
from pathlib import Path

from ..paths import INTERIM_DIR

NATIVE_DIR = Path(__file__).resolve().parent / "native"
SOURCE = NATIVE_DIR / "rdseed_fix.c"
VERSION_SCRIPT = NATIVE_DIR / "rdseed_fix.map"
LIBRARY = INTERIM_DIR / "native" / "librdseed_fix.so"
DISABLE_ENV = "ACAC_RDSEED_FIX"


def build(output: Path = LIBRARY) -> Path:
    """共有ライブラリをビルドする。ソースより新しいものがあれば作り直さない。

    Args:
        output: 出力先。

    Returns:
        ビルドしたライブラリのパス。

    Raises:
        subprocess.CalledProcessError: ビルドに失敗した場合。
        FileNotFoundError: gcc がない場合。
    """
    newest = max(SOURCE.stat().st_mtime, VERSION_SCRIPT.stat().st_mtime)
    if output.exists() and output.stat().st_mtime >= newest:
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    # 同時に読み込まれても書きかけを読まないよう、一時ファイルに作ってから名前を付け替える
    tmp = output.with_name(f"{output.name}.{os.getpid()}.tmp")
    subprocess.run(
        ["gcc", "-O2", "-shared", "-fPIC", f"-Wl,--version-script={VERSION_SCRIPT}",
         str(SOURCE), "-o", str(tmp)],
        check=True,
        capture_output=True,
    )  # fmt: skip
    os.replace(tmp, output)
    return output


def enable() -> Path | None:
    """ライブラリをビルドし、これから起動するプロセスの ``LD_PRELOAD`` に足す。

    Returns:
        足したライブラリのパス。無効にしている場合や、使えない場合は None。
    """
    if os.environ.get(DISABLE_ENV) == "0" or not sys.platform.startswith("linux"):
        return None
    try:
        path = build()
    except (OSError, subprocess.CalledProcessError) as error:
        warnings.warn(f"rdseed_fix をビルドできないので使わない: {error}", stacklevel=2)
        return None
    preload = [p for p in os.environ.get("LD_PRELOAD", "").split(":") if p]
    if str(path) not in preload:
        os.environ["LD_PRELOAD"] = ":".join([str(path), *preload])
    return path
