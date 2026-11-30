"""Спільні (не залежні від torch/onnx) визначення ЛР4: константи, поділ, калібрувальна вибірка,
парне порівняння якості, статистика затримки, опис середовища, оновлення README.

Модуль навмисно не імпортує torch, onnx і onnxruntime: його можна перевіряти й імпортувати без них.
"""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import math
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

# --------------------------------------------------------------------------- шляхи
LAB_DIR = Path(__file__).resolve().parent
README = LAB_DIR / "README.md"
RESULTS_JSON = LAB_DIR / "lab4_results.json"
RESULTS_MD = LAB_DIR / "results.md"
ARTIFACTS_DIR = LAB_DIR / "artifacts"  # .onnx-файли (у .gitignore)

# --------------------------------------------------------------------------- дані
CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Рядок «Разом» контрольної таблиці ЛР3 (кількість, сума числових імен).
EXPECTED_TOTALS = {"train": (1200, 11_993_084), "test": (1502, 33_351_444)}
# Контрольна таблиця ЛР3 по класах для частин train і test.
EXPECTED_PER_CLASS = {
    "buildings": {"train": (200, 1_996_761), "test": (219, 4_837_559)},
    "forest":    {"train": (200, 2_032_625), "test": (237, 5_291_326)},
    "glacier":   {"train": (200, 2_183_923), "test": (277, 6_157_250)},
    "mountain":  {"train": (200, 1_950_345), "test": (263, 5_849_765)},
    "sea":       {"train": (200, 1_987_613), "test": (255, 5_668_011)},
    "street":    {"train": (200, 1_841_817), "test": (251, 5_547_533)},
}

# Калібрувальна вибірка: контрольні числа з умови.
CALIB_N = 200
CALIB_SUM = 1_921_470
CALIB_CLASS_COUNTS = {"buildings": 40, "forest": 35, "glacier": 36, "mountain": 33, "sea": 29, "street": 27}

# --------------------------------------------------------------------------- фіксовані налаштування
EVAL_BATCH = 64
THREADS = 1
LAT_ROUNDS = 3
LAT_WARMUP = 20
LAT_MEASURES = 100
OPSET = 17
EXPORT_CONTROL_MAX_DIFF = 1e-3
EXPECTED_CONV_NODES = 20
EXPECTED_BN_NODES = 0

# Прогноз досліду з потензорними вагами (записаний ДО запуску; текст - у README, розділ 5).
# Ці дві величини - машинне відображення прогнозу, за яким скрипт лише звіряє результат.
PREDICTION = {
    "agreement_falls": True,          # згода з FP32 для per-tensor нижча, ніж для per-channel
    "f1_change_beyond_noise": False,  # зміна якості відносно FP32 за правилом п. 3 не відрізняється від шуму
}


# =========================================================================== утиліти
def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_mb(path: Path) -> float:
    """Розмір файлу в МБ = кількість байтів / 10^6."""
    return Path(path).stat().st_size / 1e6


def git_info() -> dict:
    def run(args):
        return subprocess.run(args, cwd=LAB_DIR, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"commit": run(["git", "rev-parse", "HEAD"]),
                "dirty": bool(run(["git", "status", "--porcelain", "--", "."]))}
    except Exception:  # noqa: BLE001 - немає git або репозиторію
        return {"commit": None, "dirty": None}


def fmt(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}"


def fint(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def jsonable(o):
    """Перетворює numpy-типи на звичайні, щоб json.dumps не падав."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, np.generic):
        return o.item()
    return o


# =========================================================================== поділ
def read_split(path: Path) -> list[dict]:
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def numeric_name(file: str) -> int:
    return int(Path(file).stem)


def split_control(rows: list[dict]) -> dict:
    """Кількість і сума числових імен для train і test (по класах і разом) + перетин частин."""
    out: dict = {"parts": {}}
    ok_all = True
    for part in ("train", "test"):
        per_class = {}
        for cls in CLASSES:
            sel = [r for r in rows if r["part"] == part and r["label"] == cls]
            got = (len(sel), sum(numeric_name(r["file"]) for r in sel))
            exp = EXPECTED_PER_CLASS[cls][part]
            per_class[cls] = {"count": got[0], "sum": got[1], "expected": list(exp), "ok": got == exp}
        sel = [r for r in rows if r["part"] == part]
        got = (len(sel), sum(numeric_name(r["file"]) for r in sel))
        exp = EXPECTED_TOTALS[part]
        total = {"count": got[0], "sum": got[1], "expected": list(exp), "ok": got == exp}
        part_ok = total["ok"] and all(v["ok"] for v in per_class.values())
        ok_all &= part_ok
        out["parts"][part] = {"per_class": per_class, "total": total, "ok": part_ok}
    files = {p: {r["file"] for r in rows if r["part"] == p} for p in ("train", "test")}
    out["overlap_train_test"] = len(files["train"] & files["test"])
    out["ok"] = bool(ok_all and out["overlap_train_test"] == 0)
    return out


def test_rows(rows: list[dict]) -> list[dict]:
    """Рядки test у порядку split.csv."""
    return [r for r in rows if r["part"] == "test"]


# =========================================================================== калібрувальна вибірка
def select_calibration(rows: list[dict]) -> tuple[list[dict], dict]:
    """1200 рядків train, відсортованих за іменем файлу як рядки; idx = default_rng(0).permutation(1200)[:200]."""
    train = sorted((r for r in rows if r["part"] == "train"), key=lambda r: r["file"])
    if len(train) != 1200:
        raise RuntimeError(f"У split.csv {len(train)} рядків train, очікувалось 1200")
    idx = np.random.default_rng(0).permutation(len(train))[:CALIB_N]
    calib = [train[int(i)] for i in idx]
    counts = Counter(r["label"] for r in calib)
    by_class = {c: counts.get(c, 0) for c in CLASSES}
    total = sum(numeric_name(r["file"]) for r in calib)
    info = {
        "count": len(calib), "sum": total, "by_class": by_class,
        "expected": {"count": CALIB_N, "sum": CALIB_SUM, "by_class": CALIB_CLASS_COUNTS},
        "ok": bool(len(calib) == CALIB_N and total == CALIB_SUM and by_class == CALIB_CLASS_COUNTS),
    }
    return calib, info


# =========================================================================== якість
def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro", labels=list(range(len(CLASSES)))))


def quality_row(y: np.ndarray, pred: np.ndarray, pred_fp32: np.ndarray) -> dict:
    """macro-F1, accuracy, згода з FP32 і парне порівняння з FP32 (b, c, Δacc, SE, вердикт)."""
    n = len(y)
    ok_v, ok_f = pred == y, pred_fp32 == y
    b = int(np.sum(ok_v & ~ok_f))       # INT8 (варіант) правильно, FP32 помиляється
    c = int(np.sum(~ok_v & ok_f))       # FP32 правильно, варіант помиляється
    both_wrong_diff = int(np.sum((pred != pred_fp32) & ~ok_v & ~ok_f))  # обидва хибні, але різні класи
    s = b + c
    thr = 2.0 * math.sqrt(s)
    within = abs(b - c) <= thr
    if within:
        verdict = "не відрізняється від шуму"
    else:
        verdict = "відрізняється від шуму: варіант " + ("кращий" if b > c else "гірший") + " за FP32"
    return {
        "macro_f1": macro_f1(y, pred),
        "accuracy": float(ok_v.mean()),
        "agreement": float(np.mean(pred == pred_fp32)),
        "n_disagree": int(np.sum(pred != pred_fp32)),
        "b": b, "c": c, "both_wrong_diff": both_wrong_diff,
        "delta_acc": (b - c) / n,
        "se_delta_acc": math.sqrt(s) / n,
        "threshold_2sqrt": thr,
        "within_noise": bool(within),
        "verdict": verdict,
    }


def single_model_se(p: float, n: int) -> float:
    return math.sqrt(p * (1.0 - p) / n)


# =========================================================================== затримка
def latency_stats(rounds_ms: list[list[float]]) -> dict:
    allv = np.concatenate([np.asarray(r, dtype=np.float64) for r in rounds_ms])
    p50_rounds = [float(np.percentile(r, 50)) for r in rounds_ms]
    return {
        "n": int(allv.size),
        "p50_ms": float(np.percentile(allv, 50)),
        "p95_ms": float(np.percentile(allv, 95)),
        "p50_rounds_ms": p50_rounds,
        "p50_rounds_min": min(p50_rounds), "p50_rounds_max": max(p50_rounds),
        "mean_ms": float(allv.mean()), "min_ms": float(allv.min()), "max_ms": float(allv.max()),
    }


def intervals_disjoint(a_min: float, a_max: float, b_min: float, b_max: float) -> bool:
    return a_max < b_min or b_max < a_min


# =========================================================================== середовище
def _sysctl(name: str) -> str | None:
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def cpu_model() -> str:
    try:
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
                if line.lower().startswith(("model name", "hardware", "cpu model")):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            s = _sysctl("machdep.cpu.brand_string")
            if s:
                return s
        if sys.platform.startswith("win"):
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True, text=True, check=True).stdout.strip()
            if out:
                return out.splitlines()[0].strip()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor() or platform.machine()


def cpu_int8_flags() -> dict:
    """Наближена перевірка наявності цілочисельних інструкцій (best effort; не замінює документацію CPU)."""
    found: dict[str, bool] = {}
    want_x86 = ["avx2", "avx512f", "avx512_vnni", "avx_vnni", "amx_int8"]
    want_arm = ["asimddp", "i8mm", "sve"]
    try:
        if sys.platform.startswith("linux"):
            text = Path("/proc/cpuinfo").read_text(errors="ignore")
            flags: set[str] = set()
            for line in text.splitlines():
                key = line.split(":", 1)[0].strip().lower()
                if key in ("flags", "features"):
                    flags |= set(line.split(":", 1)[1].split())
            for f in want_x86 + want_arm:
                found[f] = f in flags
        elif sys.platform == "darwin":
            if platform.machine() == "arm64":
                found["FEAT_DotProd"] = _sysctl("hw.optional.arm.FEAT_DotProd") == "1"
                found["FEAT_I8MM"] = _sysctl("hw.optional.arm.FEAT_I8MM") == "1"
            else:
                feats = ((_sysctl("machdep.cpu.features") or "") + " " + (_sysctl("machdep.cpu.leaf7_features") or "")).upper()
                found["AVX2"] = "AVX2" in feats
                found["AVX512F"] = "AVX512F" in feats
                found["AVX512VNNI"] = "AVX512VNNI" in feats
    except Exception:  # noqa: BLE001
        pass
    positive = [k for k, v in found.items() if v and k in
                ("avx512_vnni", "avx_vnni", "amx_int8", "asimddp", "i8mm", "FEAT_DotProd", "FEAT_I8MM", "AVX512VNNI")]
    return {"detected": found, "int8_dot_product": bool(positive), "int8_dot_product_flags": positive,
            "known": bool(found)}


def pkg_version(name: str) -> str:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "не встановлено"


def env_info(cpu_name_override: str | None = None) -> dict:
    return {
        "cpu_model": cpu_name_override or cpu_model(),
        "cpu_int8": cpu_int8_flags(),
        "cpu_count_logical": __import__("os").cpu_count(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": pkg_version("torch"),
        "torchvision": pkg_version("torchvision"),
        "onnx": pkg_version("onnx"),
        "onnxruntime": pkg_version("onnxruntime"),
        "numpy": pkg_version("numpy"),
        "scikit-learn": pkg_version("scikit-learn"),
        "pillow": pkg_version("pillow"),
    }


# =========================================================================== README
def replace_block(text: str, name: str, content: str) -> str:
    """Замінює вміст між маркерами <!-- BEGIN:name --> і <!-- END:name -->."""
    begin, end = f"<!-- BEGIN:{name} -->", f"<!-- END:{name} -->"
    i, j = text.find(begin), text.find(end)
    if i < 0 or j < 0:
        raise KeyError(f"У README немає маркерів {name}")
    return text[: i + len(begin)] + "\n" + content.strip("\n") + "\n" + text[j:]


def update_readme(blocks: dict[str, str], readme: Path = README, results_md: Path = RESULTS_MD) -> None:
    results_md.write_text("\n\n".join(blocks.values()) + "\n", encoding="utf-8")
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        for name, content in blocks.items():
            text = replace_block(text, name, content)
        readme.write_text(text, encoding="utf-8")


def dump_json(obj: dict, path: Path = RESULTS_JSON) -> None:
    path.write_text(json.dumps(jsonable(obj), indent=2, ensure_ascii=False), encoding="utf-8")
