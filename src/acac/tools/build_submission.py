"""submission/<name>/ と acac の推論コードを、提出できるディレクトリと zip に組み立てる。

使い方: python -m acac.tools.build_submission rule_based
"""

import argparse
import ast
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_DIR = REPO_ROOT / "src" / "acac"
OUTPUT_ROOT = REPO_ROOT / "data" / "interim" / "submissions"

# 学習用コードなどを提出物に入れないよう、同梱するものを列挙する
BUNDLED_PATHS = ["__init__.py", "agents", "policies"]
REQUIRED_FUNCTIONS = {
    "getUserAgentClass",
    "getUserAgentModelConfig",
    "isUserAgentSingleAsset",
    "getUserPolicy",
}
MAX_ZIP_BYTES = 1024**3
IGNORED = shutil.ignore_patterns("__pycache__", "*.pyc")


def bundle_package(destination: Path) -> None:
    destination.mkdir()
    for name in BUNDLED_PATHS:
        source = PACKAGE_DIR / name
        if source.is_dir():
            shutil.copytree(source, destination / name, ignore=IGNORED)
        else:
            shutil.copy2(source, destination / name)


def check_required_files(output_dir: Path) -> None:
    for name in ("__init__.py", "args.json"):
        if not (output_dir / name).is_file():
            raise ValueError(f"必須ファイルがありません: {name}")
    tree = ast.parse((output_dir / "__init__.py").read_text(encoding="utf-8"))
    defined = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    missing = REQUIRED_FUNCTIONS - defined
    if missing:
        raise ValueError(f"__init__.py に必須の関数がありません: {sorted(missing)}")


def find_absolute_acac_imports(output_dir: Path) -> list[str]:
    """開発環境では動くが提出先では失敗する `import acac` を探す。"""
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


def build(name: str) -> Path:
    source_dir = REPO_ROOT / "submission" / name
    if not source_dir.is_dir():
        raise ValueError(f"提出物の入口がありません: {source_dir}")

    output_dir = OUTPUT_ROOT / name
    if output_dir.exists():
        shutil.rmtree(output_dir)
    shutil.copytree(source_dir, output_dir, ignore=IGNORED)
    bundle_package(output_dir / "acac")

    check_required_files(output_dir)
    absolute_imports = find_absolute_acac_imports(output_dir)
    if absolute_imports:
        raise ValueError(f"acac を絶対 import しています: {absolute_imports}")

    zip_path = Path(shutil.make_archive(str(output_dir), "zip", output_dir))
    if zip_path.stat().st_size > MAX_ZIP_BYTES:
        raise ValueError(f"zip が上限の1GBを超えています: {zip_path.stat().st_size} bytes")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="submission/ 配下のディレクトリ名")
    zip_path = build(parser.parse_args().name)
    print(f"{zip_path} ({zip_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
