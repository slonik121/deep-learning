"""Єдина команда ЛР4: FP32 проти INT8 (ONNX Runtime, CPU).

    uv run python run.py --model ../lab3/lab3_model.pt --split ../lab3/split.csv --data-root /шлях/до/intel-image-classification

Кроки: контроль поділу -> експорт у ONNX і перевірка відповідності -> калібрувальна вибірка -> квантизація
(per-channel) -> якість (парне порівняння) -> діапазони ваг і дослід per-tensor -> затримка.
Записує lab4_results.json і підставляє таблиці у README.md між маркерами <!-- BEGIN:... -->.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import common as C
import report


def log(msg: str) -> None:
    print(msg, flush=True)


def die(msg: str) -> None:
    sys.exit("\nПОМИЛКА РЕАЛІЗАЦІЇ (перевірка не збіглася з контролем): " + msg)


def measure_latency(sess_fp32, sess_int8, x: np.ndarray) -> dict:
    """Протокол п. 5: 3 раунди; у кожному спершу FP32, потім INT8; 20 прогрівальних і 100 вимірів на варіант.

    Один вимір - один виклик sess.run між двома зчитуваннями time.perf_counter() і нічого більше.
    """
    import time as _t
    from onnx_tools import INPUT_NAME

    feeds = {INPUT_NAME: x}
    sessions = {"fp32": sess_fp32, "int8": sess_int8}
    rounds: dict[str, list[list[float]]] = {"fp32": [], "int8": []}
    perf = _t.perf_counter
    for rnd in range(C.LAT_ROUNDS):
        for name in ("fp32", "int8"):
            run = sessions[name].run
            for _ in range(C.LAT_WARMUP):
                run(None, feeds)
            vals = []
            for _ in range(C.LAT_MEASURES):
                t0 = perf()
                run(None, feeds)
                t1 = perf()
                vals.append((t1 - t0) * 1e3)
            rounds[name].append(vals)
            log(f"  раунд {rnd + 1}, {name}: p50 = {np.percentile(vals, 50):.3f} мс")
    return rounds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path, help="lab3_model.pt із ЛР3")
    ap.add_argument("--split", required=True, type=Path, help="split.csv із ЛР3")
    ap.add_argument("--data-root", required=True, type=Path, help="тека з seg_train/ і seg_test/")
    ap.add_argument("--artifacts", type=Path, default=C.ARTIFACTS_DIR, help="куди писати .onnx (не в репозиторій)")
    ap.add_argument("--lab3-analysis", type=Path, default=None,
                    help="results/analysis.json із ЛР3 (за замовчуванням <тека моделі>/results/analysis.json)")
    ap.add_argument("--cpu-name", default=None, help="вручну задати модель процесора для звіту")
    ap.add_argument("--no-readme", action="store_true", help="не оновлювати README.md")
    args = ap.parse_args()

    # важкі імпорти - після розбору аргументів, щоб --help працював миттєво
    import onnx_tools as O
    from data import load_array

    t_start = time.perf_counter()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    fp32_path = args.artifacts / "lab4_fp32.onnx"
    prep_path = args.artifacts / "lab4_fp32_prep.onnx"
    int8_path = args.artifacts / "lab4_int8.onnx"
    pt_path = args.artifacts / "lab4_int8_per_tensor.onnx"

    R: dict = {"meta": {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": C.git_info(),
        "model_file": str(args.model), "model_sha256": C.sha256_file(args.model),
        "split_file": str(args.split), "split_sha256": C.sha256_file(args.split),
    }}
    R["environment"] = C.env_info(args.cpu_name)
    R["session"] = O.session_info()
    log(f"CPU: {R['environment']['cpu_model']}")
    log(f"ONNX Runtime {R['environment']['onnxruntime']}, PyTorch {R['environment']['torch']}")

    # ------------------------------------------------------------------ 0. поділ
    rows = C.read_split(args.split)
    ctrl = C.split_control(rows)
    R["split_control"] = ctrl
    log(f"Контроль поділу (train/test, 18+2 клітинок): {'збіг' if ctrl['ok'] else 'НЕ ЗБІГАЄТЬСЯ'}")
    if not ctrl["ok"]:
        die("split.csv не збігається з контрольною таблицею ЛР3 - виправте ЛР3 до початку ЛР4.")
    test = C.test_rows(rows)
    y = np.array([C.CLASS_TO_IDX[r["label"]] for r in test])

    # ------------------------------------------------------------------ модель
    model, meta = O.load_lab3_model(args.model)
    R["model"] = meta
    if list(meta["classes"]) != C.CLASSES:
        die(f"порядок класів у файлі моделі {meta['classes']} не збігається з {C.CLASSES}")
    img_size = int(meta["img_size"])
    log(f"Модель: режим {meta['regime']}, зерно {meta['seed']}, img_size {img_size}")

    log("Завантажую 1502 зображення test ...")
    X = load_array(args.data_root, test, img_size)

    # ------------------------------------------------------------------ 1. експорт і відповідність
    log("1. Логіти PyTorch ...")
    z_torch = O.torch_logits(model, X)
    log("   експорт у ONNX ...")
    export_time = O.export_fp32(model, fp32_path, img_size)
    sess_fp32 = O.make_session(fp32_path)
    z_onnx = O.ort_logits(sess_fp32, X)
    pred_torch, pred_fp32 = z_torch.argmax(1), z_onnx.argmax(1)
    max_diff = float(np.max(np.abs(z_onnx.astype(np.float64) - z_torch.astype(np.float64))))
    agree = float(np.mean(pred_torch == pred_fp32))
    f1_torch, f1_onnx = C.macro_f1(y, pred_torch), C.macro_f1(y, pred_fp32)
    ops = O.graph_op_counts(fp32_path)

    lab3_f1 = None
    la = args.lab3_analysis or (args.model.resolve().parent / "results" / "analysis.json")
    if la.exists():
        try:
            import json
            lab3_f1 = float(json.loads(la.read_text(encoding="utf-8"))["test"]["macro_f1"])
        except Exception:  # noqa: BLE001
            lab3_f1 = None
    checks = {
        "max_diff_below_1e-3": max_diff < C.EXPORT_CONTROL_MAX_DIFF,
        "class_agreement_is_1": agree == 1.0,
        "f1_equal": abs(f1_torch - f1_onnx) < 1e-12,
        "conv_nodes_20": ops["Conv"] == C.EXPECTED_CONV_NODES,
        "no_batchnorm": ops["BatchNormalization"] == C.EXPECTED_BN_NODES,
        "f1_matches_lab3": (None if lab3_f1 is None else abs(f1_torch - lab3_f1) < 5e-5),
    }
    R["export"] = {"time_s": export_time, "opset": C.OPSET, "max_abs_logit_diff": max_diff,
                   "class_agreement": agree, "macro_f1_pytorch": f1_torch, "macro_f1_onnx_fp32": f1_onnx,
                   "lab3_test_macro_f1": lab3_f1, "ops": ops, "checks": checks}
    log(f"   max|Δlogits| = {max_diff:.3e}; збіг класів = {agree:.4f}; macro-F1 PyTorch/ONNX = {f1_torch:.4f}/{f1_onnx:.4f}; "
        f"Conv = {ops['Conv']}, BatchNormalization = {ops['BatchNormalization']}")
    if lab3_f1 is None:
        log("   (результатів ЛР3 для звірки macro-F1 не знайдено - порівняйте вручну з вашим числом test у ЛР3)")
    elif not checks["f1_matches_lab3"]:
        log(f"   УВАГА: macro-F1 PyTorch {f1_torch:.4f} відрізняється від ЛР3 ({lab3_f1:.4f})")
    hard = {k: v for k, v in checks.items() if v is False}
    if hard:
        C.dump_json(R)
        die("експорт: не збіглися " + ", ".join(hard) +
            ". Типові причини: інше перетворення входу, модель не в eval(), інший порядок класів.")

    # ------------------------------------------------------------------ 2. калібрування й квантизація
    calib_rows, calib_info = C.select_calibration(rows)
    R["calibration"] = calib_info
    log(f"2. Калібрувальна вибірка: {calib_info['count']} зображень, сума імен {calib_info['sum']}, "
        f"за класами {calib_info['by_class']} -> {'збіг' if calib_info['ok'] else 'НЕ ЗБІГАЄТЬСЯ'}")
    if not calib_info["ok"]:
        C.dump_json(R)
        die("калібрувальна вибірка не збігається з контрольними числами.")
    calib = load_array(args.data_root, calib_rows, img_size)

    log("   quant_pre_process ...")
    pre_time = O.prepare_graph(fp32_path, prep_path)
    log("   quantize_static (per-channel) ...")
    q_time = O.quantize_int8(prep_path, int8_path, calib, per_channel=True)
    R["quantization"] = {"preprocess_time_s": pre_time, "quantize_time_s": q_time, "per_channel": True,
                         "settings": {"quant_format": "QDQ", "activation_type": "QUInt8", "weight_type": "QInt8",
                                      "per_channel": True, "calibrate_method": "MinMax",
                                      "pre_process": "quant_pre_process(fp32, prep, skip_symbolic_shape=True)",
                                      "calibration_reader": "по одному зображенню, 1 x 3 x S x S"}}
    log(f"   час: експорт {export_time:.2f} с; підготовка графа {pre_time:.2f} с; квантизація {q_time:.2f} с")

    # ------------------------------------------------------------------ 3. якість
    sess_int8 = O.make_session(int8_path)
    z_int8 = O.ort_logits(sess_int8, X)
    pred_int8 = z_int8.argmax(1)
    row_fp32 = C.quality_row(y, pred_fp32, pred_fp32)
    row_int8 = C.quality_row(y, pred_int8, pred_fp32)
    n = len(y)
    p = row_fp32["accuracy"]
    se_single = C.single_model_se(p, n)
    R["quality"] = {"n": n, "fp32": row_fp32, "int8": row_int8, "single_model_se": se_single,
                    "se_ratio_single_to_paired": (se_single / row_int8["se_delta_acc"]
                                                  if row_int8["se_delta_acc"] > 0 else None)}
    log(f"3. INT8: macro-F1 {row_int8['macro_f1']:.4f}, accuracy {row_int8['accuracy']:.4f}, "
        f"згода {row_int8['agreement']:.4f}, b={row_int8['b']}, c={row_int8['c']}, "
        f"Δacc={row_int8['delta_acc']:+.4f} ± {row_int8['se_delta_acc']:.4f} -> {row_int8['verdict']}")

    # ------------------------------------------------------------------ 4. діапазони ваг і per-tensor
    ranges = O.conv_channel_ranges(fp32_path)
    R["channel_ranges"] = ranges
    log("4. Три згортки з найбільшим r: " +
        "; ".join(f"{c['name']} r={c['r']:.2f}" for c in ranges["top3"]) +
        f"; медіана r за {ranges['n_conv']} згортками = {ranges['median_r']:.2f} ({ranges['median_r_bits']:.2f} біта)")
    log("   quantize_static (per-tensor) ...")
    qt_time = O.quantize_int8(prep_path, pt_path, calib, per_channel=False)
    z_pt = O.ort_logits(O.make_session(pt_path), X)
    pred_pt = z_pt.argmax(1)
    row_pt = C.quality_row(y, pred_pt, pred_fp32)
    pred_result = {
        "agreement_falls_predicted": C.PREDICTION["agreement_falls"],
        "agreement_falls_actual": bool(row_pt["agreement"] < row_int8["agreement"]),
        "f1_change_beyond_noise_predicted": C.PREDICTION["f1_change_beyond_noise"],
        "f1_change_beyond_noise_actual": bool(not row_pt["within_noise"]),
    }
    pred_result["agreement_match"] = pred_result["agreement_falls_predicted"] == pred_result["agreement_falls_actual"]
    pred_result["f1_match"] = pred_result["f1_change_beyond_noise_predicted"] == pred_result["f1_change_beyond_noise_actual"]
    R["per_tensor"] = {"quantize_time_s": qt_time, "row": row_pt, "prediction": pred_result,
                       "file_mb": C.file_mb(pt_path)}
    log(f"   per-tensor: macro-F1 {row_pt['macro_f1']:.4f}, згода {row_pt['agreement']:.4f} "
        f"(per-channel {row_int8['agreement']:.4f}), b={row_pt['b']}, c={row_pt['c']} -> {row_pt['verdict']}")

    # ------------------------------------------------------------------ 5. затримка
    x1 = np.array(X[0:1], dtype=np.float32, order="C", copy=True)  # перше зображення test у порядку split.csv (копія, щоб звільнити X)
    assert x1.shape == (1, 3, img_size, img_size) and x1.dtype == np.float32
    del X, calib, z_torch, z_onnx, z_int8, z_pt, sess_fp32, sess_int8
    gc.collect()
    log("5. Затримка: створюю сесії заздалегідь ...")
    s_fp32, s_int8 = O.make_session(fp32_path), O.make_session(int8_path)
    log("   Вимірювання (ноутбук має бути підключений до живлення, важкі програми закриті) ...")
    rounds = measure_latency(s_fp32, s_int8, x1)
    st_f, st_i = C.latency_stats(rounds["fp32"]), C.latency_stats(rounds["int8"])
    mb_f, mb_i = C.file_mb(fp32_path), C.file_mb(int8_path)
    st_f["rounds_ms"], st_i["rounds_ms"] = rounds["fp32"], rounds["int8"]
    R["latency"] = {
        "protocol": {"batch_size": 1, "input": "перше зображення test у порядку split.csv, float32 1x3xSxS",
                     "threads": C.THREADS, "rounds": C.LAT_ROUNDS, "warmup_per_round": C.LAT_WARMUP,
                     "measures_per_round": C.LAT_MEASURES, "order_in_round": ["fp32", "int8"],
                     "timer": "time.perf_counter(), один виклик sess.run між двома зчитуваннями"},
        "fp32": {**st_f, "file_mb": mb_f}, "int8": {**st_i, "file_mb": mb_i},
        "speedup_p50": st_f["p50_ms"] / st_i["p50_ms"], "speedup_p95": st_f["p95_ms"] / st_i["p95_ms"],
        "size_ratio": mb_f / mb_i,
        "p95_ratio": st_f["p95_ms"] / st_i["p95_ms"],
        "intervals_disjoint": C.intervals_disjoint(st_f["p50_rounds_min"], st_f["p50_rounds_max"],
                                                  st_i["p50_rounds_min"], st_i["p50_rounds_max"]),
    }
    log(f"   FP32: p50 {st_f['p50_ms']:.3f} мс, p95 {st_f['p95_ms']:.3f} мс | INT8: p50 {st_i['p50_ms']:.3f} мс, "
        f"p95 {st_i['p95_ms']:.3f} мс | прискорення (p50) {R['latency']['speedup_p50']:.2f}")
    R["total_runtime_s"] = time.perf_counter() - t_start

    # ------------------------------------------------------------------ результати
    C.dump_json(R)
    log(f"Записано {C.RESULTS_JSON.name}")
    if not args.no_readme:
        C.update_readme(report.build_blocks(R))
        log("README.md оновлено (results.md)")


if __name__ == "__main__":
    main()
