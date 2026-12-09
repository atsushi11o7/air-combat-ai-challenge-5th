"""BC の学習。

    python -m acac.training.bc.train name=<名前> [key=value ...]

設定は ``training/conf/bc.yaml``。出力は ``data/interim/bc/<名前>/<日時>/`` に、指標の記録
(``metrics.jsonl``)と、最後(``last.pt``)と検証用の損失が最小(``best.pt``)のチェックポイントを置く。
"""

import json
import math
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import torch

from ...models.network import ModelConfig, PolicyNetwork
from ..checkpoint import save_checkpoint
from ..paths import INTERIM_DIR, PROCESSED_DIR
from .data import TensorDataset, make_split
from .losses import LossConfig, Metrics, bc_loss


def _schedule(warmup: int, total: int):
    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(total - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return factor


@torch.no_grad()
def evaluate(model, data: TensorDataset, loss_config: LossConfig, batch_size: int) -> dict:
    """検証用データで損失と指標を求める。

    Args:
        model: ネットワーク。
        data: 検証用データ。
        loss_config: 損失の設定。
        batch_size: バッチの大きさ。

    Returns:
        損失の項(``val_`` を付けた名前)と指標。
    """
    model.eval()
    metrics = Metrics(loss_config)
    sums: dict[str, float] = {}
    count = 0
    for obs, labels in data.batches(batch_size, shuffle=False):
        out = model(obs)
        _, terms = bc_loss(out, labels, loss_config)
        n = len(labels["target"])
        for k, v in terms.items():
            sums[k] = sums.get(k, 0.0) + v * n
        count += n
        metrics.update(out, labels, obs["legal_target"])
    result = {f"val_{k}": v / max(count, 1) for k, v in sums.items()}
    result.update(metrics.result())
    return result


def run(config: dict[str, Any], out_dir: Path, data_dir: Path | None = None, log=print) -> dict:
    """BC の学習を行う。

    Args:
        config: ``conf/bc.yaml`` と同じ形の設定(hydra の部分を除く)。
        out_dir: 出力先。
        data_dir: 教師データのディレクトリ。None なら ``data/processed/bc/<config["data"]>``。
        log: 途中経過を出す関数。

    Returns:
        最後のエポックの指標。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(data_dir) if data_dir is not None else PROCESSED_DIR / "bc" / config["data"]
    device = torch.device(config["device"])
    torch.manual_seed(config["seed"])

    split = make_split(data_dir, config["val_fraction"], config["split_seed"])
    start = time.time()
    train_data = TensorDataset.load(data_dir, split["train"], device)
    val_data = TensorDataset.load(data_dir, split["val"], device)
    log(
        f"学習用 {len(split['train'])} 試合 {train_data.size} サンプル、"
        f"検証用 {len(split['val'])} 試合 {val_data.size} サンプル({time.time() - start:.0f}秒)"
    )

    model_fields = {f.name for f in fields(ModelConfig)}
    model_config = ModelConfig(**{k: v for k, v in config["model"].items() if k in model_fields})
    loss_config = LossConfig(
        **{**config["loss"], "accel_target": tuple(config["loss"]["accel_target"])}
    )
    model = PolicyNetwork(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    steps_per_epoch = math.ceil(train_data.size / config["batch_size"])
    total_steps = steps_per_epoch * config["epochs"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _schedule(config["warmup_steps"], total_steps)
    )
    generator = torch.Generator(device=device).manual_seed(config["seed"])

    best = math.inf
    result: dict = {}
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        epoch_start = time.time()
        sums: dict[str, float] = {}
        for obs, labels in train_data.batches(config["batch_size"], True, generator):
            loss, terms = bc_loss(model(obs), labels, loss_config)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()
            scheduler.step()
            for k, v in terms.items():
                sums[k] = sums.get(k, 0.0) + v
        result = {
            "epoch": epoch,
            "lr": scheduler.get_last_lr()[0],
            **{f"train_{k}": v / steps_per_epoch for k, v in sums.items()},
            **evaluate(model, val_data, loss_config, config["batch_size"]),
            "seconds": time.time() - epoch_start,
        }
        with open(out_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(result) + "\n")
        checkpoint = {
            "model_config": asdict(model_config),
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "metrics": result,
            "config": config,
            "data_dir": str(data_dir),
            "split": split,
        }
        save_checkpoint(checkpoint, out_dir / "last.pt")
        if result["val_loss"] < best:
            best = result["val_loss"]
            save_checkpoint(checkpoint, out_dir / "best.pt")
        log(
            f"[{epoch}/{config['epochs']}] train {result['train_loss']:.4f} "
            f"val {result['val_loss']:.4f} (yaw {result['val_yaw_nll']:.3f} "
            f"accel {result['val_accel_kl']:.3f} target {result['val_target_ce']:.4f}) "
            f"yaw_mae {result['yaw_mae']:.3f} edge/center {result['yaw_edge']:.2f}/"
            f"{result['yaw_center']:.2f} fire P/R {result['fire_precision']:.2f}/"
            f"{result['fire_recall']:.2f} accel {result['accel_mean']:+.2f} "
            f"neg {result['accel_negative']:.2f} ({result['seconds']:.0f}秒)"
        )
    return result


def main():
    import hydra
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("acac_interim", lambda: str(INTERIM_DIR), replace=True)

    @hydra.main(config_path="../conf", config_name="bc", version_base="1.3")
    def _main(cfg):
        from hydra.core.hydra_config import HydraConfig

        config = OmegaConf.to_container(cfg, resolve=True)
        run(config, Path(HydraConfig.get().runtime.output_dir))

    _main()


if __name__ == "__main__":
    main()
