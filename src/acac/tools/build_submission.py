"""submission/<name>/ と acac の推論コードを、提出できるディレクトリと zip に組み立てる。

使い方: python -m acac.tools.build_submission <name> [--model <チェックポイント>]
"""

import argparse
import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_DIR = REPO_ROOT / "src" / "acac"
OUTPUT_ROOT = REPO_ROOT / "data" / "interim" / "submissions"

# 学習用コードなどを提出物に入れないよう、同梱するものを列挙する
BUNDLED_PATHS = ["__init__.py", "agents", "policies", "models"]
# 提出物の中の重みのファイル名(入口の __init__.py が読む)
MODEL_FILE = "model.pt"
MODEL_INFO_FILE = "model.json"
REQUIRED_FUNCTIONS = {
    "getUserAgentClass",
    "getUserAgentModelConfig",
    "isUserAgentSingleAsset",
    "getUserPolicy",
}
MAX_ZIP_BYTES = 1024**3
IGNORED = shutil.ignore_patterns("__pycache__", "*.pyc")


def bundle_package(destination: Path) -> None:
    """acac のうち提出物に同梱する部分をコピーする。

    Args:
        destination: コピー先のディレクトリ。まだ存在しないこと。
    """
    destination.mkdir()
    for name in BUNDLED_PATHS:
        source = PACKAGE_DIR / name
        if source.is_dir():
            shutil.copytree(source, destination / name, ignore=IGNORED)
        else:
            shutil.copy2(source, destination / name)


def check_required_files(output_dir: Path) -> None:
    """提出物に必須のファイルと関数があるか確かめる。

    Args:
        output_dir: 組み立てた提出物のディレクトリ。

    Raises:
        ValueError: 必須のファイルか関数がない場合。
    """
    for name in ("__init__.py", "args.json"):
        if not (output_dir / name).is_file():
            raise ValueError(f"必須ファイルがありません: {name}")
    tree = ast.parse((output_dir / "__init__.py").read_text(encoding="utf-8"))
    defined = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    missing = REQUIRED_FUNCTIONS - defined
    if missing:
        raise ValueError(f"__init__.py に必須の関数がありません: {sorted(missing)}")


def find_absolute_acac_imports(output_dir: Path) -> list[str]:
    """開発環境では動くが提出先では失敗する `import acac` を探す。

    Args:
        output_dir: 組み立てた提出物のディレクトリ。

    Returns:
        見つかった import の位置("ファイル:行")のリスト。
    """
    found = []
    for path in output_dir.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules = [node.module or ""]
            else:
                continue
            if any(module.split(".")[0] == "acac" for module in modules):
                found.append(f"{path.relative_to(output_dir)}:{node.lineno}")
    return found


def find_unresolved_relative_imports(output_dir: Path) -> list[str]:
    """提出物の外や、同梱していないモジュールを指す相対 import を探す。

    同梱する側から training/ などを相対 import すると、開発環境では動くが提出物では失敗する。

    Args:
        output_dir: 組み立てた提出物のディレクトリ。

    Returns:
        見つかった import の位置と理由のリスト。
    """
    found = []
    for path in output_dir.rglob("*.py"):
        package = list(path.relative_to(output_dir).parent.parts)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ImportFrom) or node.level == 0:
                continue
            location = f"{path.relative_to(output_dir)}:{node.lineno}"
            if node.level - 1 > len(package):
                found.append(f"{location} (提出物の外)")
                continue
            base = package[: len(package) - (node.level - 1)]
            target = output_dir.joinpath(*base, *(node.module.split(".") if node.module else []))
            if not (target.with_suffix(".py").is_file() or (target / "__init__.py").is_file()):
                found.append(f"{location} ({'.'.join([*base, node.module or ''])} がない)")
    return found


# インストール済みの acac を import できなくして、提出物を読み込み4つの関数を呼ぶ
SMOKE_TEST = """
import importlib, sys
class BlockAcac:
    def find_spec(self, name, path=None, target=None):
        if name == "acac" or name.startswith("acac."):
            raise ImportError("installed acac is blocked")
sys.meta_path.insert(0, BlockAcac())
sys.path.insert(0, sys.argv[1])
module = importlib.import_module(sys.argv[2])
args = {"userModelID": "0"}
module.getUserAgentClass(args)
module.getUserAgentModelConfig(args)
module.isUserAgentSingleAsset(args)
from ASRCAISim1.policy import StandalonePolicy
assert isinstance(module.getUserPolicy(args), StandalonePolicy)
"""


def run_smoke_test(output_dir: Path) -> None:
    """インストール済みの acac が見えない別プロセスで提出物を読み込み、4つの関数を呼ぶ。

    Args:
        output_dir: 組み立てた提出物のディレクトリ。

    Raises:
        ValueError: 読み込みか関数の呼び出しに失敗した場合。
    """
    result = subprocess.run(
        [sys.executable, "-B", "-c", SMOKE_TEST, str(output_dir.parent), output_dir.name],
        cwd=output_dir.parent,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise ValueError(f"提出物を読み込めません:\n{result.stderr}")


def export_model(checkpoint: Path, output_dir: Path) -> None:
    """チェックポイントから推論に要るもの(ネットワークの大きさと重み)だけを書き出す。

    optimizer や学習の設定は入れない。どのチェックポイントから作ったかは ``model.json`` に残す。

    Args:
        checkpoint: ``training.bc.train`` などが保存したチェックポイント。
        output_dir: 組み立てた提出物のディレクトリ。
    """
    import torch

    data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    torch.save(
        {"model_config": data["model_config"], "state_dict": data["state_dict"]},
        output_dir / MODEL_FILE,
    )
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True
    ).stdout.strip()
    info = {
        "checkpoint": str(checkpoint.resolve().relative_to(REPO_ROOT)),
        "epoch": data.get("epoch"),
        "built_at_commit": commit,
    }
    (output_dir / MODEL_INFO_FILE).write_text(json.dumps(info, indent=2, ensure_ascii=False))


def build(name: str, model: Path | None = None) -> Path:
    """提出物を組み立て、検査して zip にする。

    Args:
        name: submission/ 配下のディレクトリ名。
        model: 同梱するチェックポイント。None なら重みを入れない。

    Returns:
        作った zip のパス。

    Raises:
        ValueError: 入口がない場合や、検査に失敗した場合。
    """
    source_dir = REPO_ROOT / "submission" / name
    if not source_dir.is_dir():
        raise ValueError(f"提出物の入口がありません: {source_dir}")

    output_dir = OUTPUT_ROOT / name
    if output_dir.exists():
        shutil.rmtree(output_dir)
    shutil.copytree(source_dir, output_dir, ignore=IGNORED)
    bundle_package(output_dir / "acac")
    if model is not None:
        export_model(Path(model), output_dir)

    check_required_files(output_dir)
    absolute_imports = find_absolute_acac_imports(output_dir)
    if absolute_imports:
        raise ValueError(f"acac を絶対 import しています: {absolute_imports}")
    unresolved = find_unresolved_relative_imports(output_dir)
    if unresolved:
        raise ValueError(f"解決できない相対 import があります: {unresolved}")
    run_smoke_test(output_dir)

    zip_path = Path(shutil.make_archive(str(output_dir), "zip", output_dir))
    if zip_path.stat().st_size > MAX_ZIP_BYTES:
        raise ValueError(f"zip が上限の1GBを超えています: {zip_path.stat().st_size} bytes")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="submission/ 配下のディレクトリ名")
    parser.add_argument("--model", type=Path, default=None, help="同梱するチェックポイント")
    args = parser.parse_args()
    zip_path = build(args.name, args.model)
    print(f"{zip_path} ({zip_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
