"""Побудова поділу train / validation / test за процедурою з умови і контроль за таблицею."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from common import CLASSES, EXPECTED_SPLIT, PARTS, SPLIT_CSV, TRAIN_PER_CLASS


def sorted_files(folder: Path) -> list[str]:
    """Імена .jpg, відсортовані як рядки (так само, як sorted() і ImageFolder)."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Немає теки {folder}. Перевірте --data-root.")
    return sorted(p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".jpg")


def build_split(data_root: Path) -> list[dict]:
    data_root = Path(data_root)
    rows: list[dict] = []

    # train: один генератор на всі класи, класи у фіксованому порядку
    rng = np.random.default_rng(0)
    for label in CLASSES:
        files = sorted_files(data_root / "seg_train" / "seg_train" / label)
        idx = np.arange(len(files))
        rng.shuffle(idx)
        rows += [{"file": files[i], "label": label, "part": "train"} for i in idx[:TRAIN_PER_CLASS]]

    # validation / test: новий генератор, знову один на всі класи
    rng = np.random.default_rng(0)
    for label in CLASSES:
        files = sorted_files(data_root / "seg_test" / "seg_test" / label)
        idx = np.arange(len(files))
        rng.shuffle(idx)
        cut = len(files) // 2
        rows += [{"file": files[i], "label": label, "part": "validation"} for i in idx[:cut]]
        rows += [{"file": files[i], "label": label, "part": "test"} for i in idx[cut:]]
    return rows


def write_split(rows: list[dict], path: Path = SPLIT_CSV) -> None:
    # Фіксований формат: \n як кінець рядка, щоб SHA-256 не залежав від ОС.
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "label", "part"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def control_table(rows: list[dict]) -> tuple[dict, bool]:
    """{label: {part: (count, sum)}} і ознака повного збігу з таблицею умови."""
    stats = {c: {p: [0, 0] for p in PARTS} for c in CLASSES}
    for r in rows:
        s = stats[r["label"]][r["part"]]
        s[0] += 1
        s[1] += int(Path(r["file"]).stem)
    ok = all(tuple(stats[c][p]) == EXPECTED_SPLIT[c][p] for c in CLASSES for p in PARTS)
    return stats, ok


def overlap_check(rows: list[dict]) -> tuple[bool, int]:
    """Чи не входить жоден файл у дві частини (і чи немає дублікатів узагалі)."""
    files = [r["file"] for r in rows]
    by_part = {p: {r["file"] for r in rows if r["part"] == p} for p in PARTS}
    inter = (by_part["train"] & by_part["validation"]) | (by_part["train"] & by_part["test"]) \
        | (by_part["validation"] & by_part["test"])
    return len(inter) == 0 and len(set(files)) == len(files), len(inter)


def _n(x: int) -> str:
    return f"{x:,}".replace(",", " ")


def control_markdown(stats: dict, ok: bool, no_overlap: bool, n_inter: int) -> str:
    lines = ["| Клас | train | validation | test | Збіг |", "|---|---|---|---|---|"]
    tot = {p: [0, 0] for p in PARTS}
    for c in CLASSES:
        cells, match = [], True
        for p in PARTS:
            n, s = stats[c][p]
            tot[p][0] += n
            tot[p][1] += s
            good = (n, s) == EXPECTED_SPLIT[c][p]
            match &= good
            cells.append(f"{n} / {_n(s)}" + ("" if good else " ❌"))
        lines.append(f"| {c} | " + " | ".join(cells) + f" | {'✅' if match else '❌'} |")
    exp_tot = {p: [sum(EXPECTED_SPLIT[c][p][0] for c in CLASSES), sum(EXPECTED_SPLIT[c][p][1] for c in CLASSES)]
               for p in PARTS}
    lines.append("| **Разом** | " + " | ".join(f"{tot[p][0]} / {_n(tot[p][1])}" for p in PARTS)
                 + f" | {'✅' if tot == exp_tot else '❌'} |")
    lines.append("")
    lines.append(f"**Усі 18 клітинок збігаються з контрольною таблицею: {'так' if ok else 'НІ'}.**  ")
    lines.append(f"**Перетин частин:** {n_inter} файлів; дублікатів немає: {'так' if no_overlap else 'НІ'}.")
    return "\n".join(lines)
