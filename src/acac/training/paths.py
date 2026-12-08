"""学習・評価で使うリポジトリ内のパス。"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SIMULATOR_DIST = REPO_ROOT / "data" / "raw" / "simulator_dist"
COMMON_DIR = SIMULATOR_DIST / "common"
INTERIM_DIR = REPO_ROOT / "data" / "interim"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
