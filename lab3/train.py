"""Команда навчання ЛР3.

    uv run python train.py --data-root /шлях/до/intel-image-classification

Робить: поділ і split.csv -> перевірки пунктів 1-2 -> сім запусків з журналами ->
вибір конфігурації за validation -> lab3_model.pt. Test тут не завантажується.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import checks
import common as C
from split import build_split, control_markdown, control_table, overlap_check, write_split


def warm_cache(data_root: Path) -> None:
    """Декодує train і validation наперед, щоб час першого запуску не включав читання JPEG."""
    for part in ("train", "validation"):
        ds = C.SplitDataset(data_root, part, transform=lambda im: im)
        for p in ds.paths:
            C.load_rgb(p)


def run_dir(regime: str, seed: int) -> Path:
    return C.RUNS_DIR / f"{regime}_seed{seed}"


def train_run(regime: str, seed: int, data_root: Path, device: torch.device, split_hash: str) -> dict:
    model, opt = C.build_model(regime, seed, device)
    tl = C.train_loader(data_root)
    vl = C.eval_loader(data_root, "validation")
    history = []
    train_time = 0.0
    t_all = time.perf_counter()
    for epoch in range(1, C.EPOCHS + 1):
        t0 = time.perf_counter()
        loss = C.train_one_epoch(model, opt, tl, regime, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time += time.perf_counter() - t0
        logits, y = C.predict_logits(model, vl, device)
        f1 = C.macro_f1(y, logits.argmax(1))
        history.append({"epoch": epoch, "train_loss": loss, "val_macro_f1": f1})
        print(f"  [{regime} seed={seed}] epoch {epoch}/{C.EPOCHS}  loss={loss:.4f}  val macro-F1={f1:.4f}", flush=True)
    total_time = time.perf_counter() - t_all

    out = run_dir(regime, seed)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "val_logits.npy", logits.astype(np.float32))  # 1498 x 6, порядок split.csv
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "model.pt")  # лише локально
    log = {
        "regime": regime,
        "seed": seed,
        "config": C.config_dict(regime, seed),
        "git": C.git_info(),
        "split_sha256": split_hash,
        "env": C.env_info(device),
        "history": history,
        "final": {"train_loss": history[-1]["train_loss"], "val_macro_f1": history[-1]["val_macro_f1"]},
        "train_time_s": round(train_time, 2),
        "train_plus_val_time_s": round(total_time, 2),
        "time_note": "train_time_s - лише кроки навчання (304 кроки); train_plus_val_time_s - разом з оцінкою validation після кожної епохи",
    }
    (out / "run.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    return log


def select_and_save(logs: dict) -> dict:
    """Режим з найбільшим середнім F_r, у ньому - запуск з найбільшим F_{r,s}. Лише validation."""
    means = {r: float(np.mean([logs[(r, s)]["final"]["val_macro_f1"] for s in C.SEEDS[r]])) for r in C.SEEDS}
    regime = max(C.SEEDS, key=lambda r: means[r])  # при рівності - перший у фіксованому порядку
    seed = max(C.SEEDS[regime], key=lambda s: logs[(regime, s)]["final"]["val_macro_f1"])
    state = torch.load(run_dir(regime, seed) / "model.pt", map_location="cpu", weights_only=True)
    torch.save({"state_dict": state, "regime": regime, "seed": seed,
                "classes": C.CLASSES, "img_size": C.IMG_SIZE}, C.MODEL_PATH)
    sel = {"regime": regime, "seed": seed, "means": means,
           "val_macro_f1": logs[(regime, seed)]["final"]["val_macro_f1"]}
    (C.RESULTS_DIR / "selection.json").write_text(json.dumps(sel, ensure_ascii=False, indent=2), encoding="utf-8")
    return sel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, type=Path,
                    help="тека, що містить seg_train/seg_train і seg_test/seg_test")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps (для навчання)")
    ap.add_argument("--resume", action="store_true",
                    help="пропустити запуски, для яких уже є run.json, val_logits.npy і model.pt з тим самим split.csv")
    args = ap.parse_args()
    device = C.pick_device(args.device)
    torch.backends.cudnn.benchmark = False
    C.RESULTS_DIR.mkdir(exist_ok=True)
    C.FIG_DIR.mkdir(exist_ok=True)
    print(f"Пристрій навчання: {C.device_name(device)}; torch {torch.__version__}")

    # ---------------------------------------------------------------- поділ
    rows = build_split(args.data_root)
    write_split(rows)
    split_hash = C.sha256_file(C.SPLIT_CSV)
    stats, ok = control_table(rows)
    no_overlap, n_inter = overlap_check(rows)
    split_md = control_markdown(stats, ok, no_overlap, n_inter) + f"\n\nSHA-256 `split.csv`: `{split_hash}`"
    print(split_md)
    if not (ok and no_overlap):
        sys.exit("Поділ не збігається з контрольною таблицею - знайдіть помилку, перш ніж іти далі.")

    # ---------------------------------------------------------------- перевірки пунктів 1-2
    print("Прогрів кешу зображень...", flush=True)
    warm_cache(args.data_root)
    print("Перевірки пункту 1...", flush=True)
    batch_md = checks.batch_figure(args.data_root)
    l0 = {r: checks.initial_loss(r, args.data_root, device) for r in ("scratch", "frozen")}
    l0_md = checks.initial_loss_markdown(l0)
    print(l0_md)

    print("Перевірки пункту 2...", flush=True)
    params_md, params_ok = checks.params_check(device)
    changes = {r: checks.run_change_check(r, args.data_root, device) for r in ("frozen", "unfreeze")}
    changes_md, changes_ok = checks.changes_markdown(changes)
    buggy = checks.run_change_check("frozen", args.data_root, device, use_set_train_mode=False)
    bn_md = checks.bn_experiment_markdown(changes["frozen"], buggy)
    print(params_md, changes_md, bn_md, sep="\n\n")

    C.update_readme({
        "split": split_md, "batch": batch_md, "l0": l0_md,
        "params": params_md, "changes": changes_md, "bn": bn_md,
    }, C.RESULTS_DIR / "checks.md")
    (C.RESULTS_DIR / "checks.json").write_text(json.dumps({
        "split_ok": ok, "no_overlap": no_overlap, "initial_loss": l0, "params_ok": params_ok,
        "changes": {r: v["rows"] for r, v in changes.items()}, "changes_ok": changes_ok,
        "bn_experiment": {"correct": changes["frozen"]["bn_delta"], "model_train": buggy["bn_delta"],
                          "rows": buggy["rows"], "losses_correct": changes["frozen"]["losses"],
                          "losses_model_train": buggy["losses"]},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    if not (params_ok and changes_ok):
        sys.exit("Перевірки режимів не збіглися з очікуваними - основний експеримент не запускається.")

    # ---------------------------------------------------------------- сім запусків
    logs = {}
    for i, (regime, seed) in enumerate(C.RUN_ORDER, 1):
        d = run_dir(regime, seed)
        if args.resume and all((d / f).exists() for f in ("run.json", "val_logits.npy", "model.pt")):
            log = json.loads((d / "run.json").read_text(encoding="utf-8"))
            if log["split_sha256"] == split_hash:
                print(f"Запуск {i}: {regime} seed={seed} - вже є, пропускаю (--resume)")
                logs[(regime, seed)] = log
                continue
        print(f"Запуск {i}/7: {regime} seed={seed}", flush=True)
        logs[(regime, seed)] = train_run(regime, seed, args.data_root, device, split_hash)
        print(f"  час навчання: {logs[(regime, seed)]['train_time_s']:.1f} с", flush=True)

    # ---------------------------------------------------------------- вибір
    sel = select_and_save(logs)
    print(f"\nСередні macro-F1 на validation: " + ", ".join(f"{r}={m:.4f}" for r, m in sel["means"].items()))
    print(f"Вибрано: {sel['regime']} seed={sel['seed']} (val macro-F1 = {sel['val_macro_f1']:.4f}) -> {C.MODEL_PATH.name}")
    print("Далі: uv run python analyze.py --data-root <той самий шлях>")


if __name__ == "__main__":
    main()
