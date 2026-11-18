"""Команда аналізу ЛР3.

    uv run python analyze.py --data-root /шлях/до/intel-image-classification

Робить: перевірка SHA-256 split.csv у семи журналах -> таблиця запусків і криві ->
розклад ефектів -> перевірка вибору lab3_model.pt -> одноразова оцінка на test (CPU) ->
матриця плутанини -> п'ять характерних помилок -> висновок. Усі числа вставляються в README.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix  # noqa: E402

import common as C  # noqa: E402

ERROR_NOTES = C.LAB_DIR / "error_notes.json"
COLORS = {"scratch": "tab:red", "frozen": "tab:blue", "unfreeze": "tab:green"}
STYLES = {1: "-", 2: "--", 3: ":"}


def pp(x: float) -> str:
    """Різниця macro-F1 у пунктах (×100) зі знаком."""
    return f"{100 * x:+.2f}"


# =========================================================================== журнали
def load_logs() -> dict:
    if not C.SPLIT_CSV.exists():
        sys.exit("Немає split.csv - спершу запустіть train.py.")
    current = C.sha256_file(C.SPLIT_CSV)
    logs, errors = {}, []
    for regime, seed in C.RUN_ORDER:
        p = C.RUNS_DIR / f"{regime}_seed{seed}" / "run.json"
        if not p.exists():
            errors.append(f"немає журналу {p.relative_to(C.LAB_DIR)}")
            continue
        log = json.loads(p.read_text(encoding="utf-8"))
        if log["split_sha256"] != current:
            errors.append(f"{p.relative_to(C.LAB_DIR)}: split_sha256={log['split_sha256'][:12]}… "
                          f"не збігається з поточним split.csv ({current[:12]}…)")
        logs[(regime, seed)] = log
    hashes = {log["split_sha256"] for log in logs.values()}
    if len(hashes) > 1:
        errors.append(f"журнали записані на різних поділах: {sorted(h[:12] for h in hashes)}")
    if errors:
        sys.exit("ПОМИЛКА перевірки версії даних:\n  - " + "\n  - ".join(errors)
                 + "\nЗапуски на різних поділах порівнювати не можна: перенавчіть усі сім (train.py).")
    print(f"SHA-256 split.csv однаковий у всіх 7 журналах і збігається з поточним: {current}")
    return logs, current


def F(logs, r, s):
    return logs[(r, s)]["final"]["val_macro_f1"]


# =========================================================================== пункт 3
def runs_table(logs) -> str:
    lines = ["| # | Режим | Зерно | Втрата train, епоха 8 | macro-F1 validation, епоха 8 | Час навчання, с |",
             "|---|---|---|---|---|---|"]
    for i, (r, s) in enumerate(C.RUN_ORDER, 1):
        lg = logs[(r, s)]
        lines.append(f"| {i} | {r} | {s} | {lg['final']['train_loss']:.4f} | {lg['final']['val_macro_f1']:.4f} | "
                     f"{lg['train_time_s']:.1f} |")
    commits = {(lg["git"]["commit"], lg["git"]["dirty"]) for lg in logs.values()}
    devices = {lg["env"]["device"] for lg in logs.values()}
    lines.append("")
    lines.append(f"Час - лише кроки навчання (304 кроки оптимізатора), без оцінки validation. "
                 f"Пристрій: {', '.join(sorted(devices))}.  ")
    lines.append("Коміти коду в журналах: " + "; ".join(
        f"`{(c or 'немає git')[:10]}`{' (є незакомічені зміни)' if d else ''}" for c, d in sorted(commits, key=str)) + ".")
    return "\n".join(lines)


def curves_figure(logs, path=C.FIG_DIR / "curves.png") -> str:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for i, (r, s) in enumerate(C.RUN_ORDER, 1):
        h = logs[(r, s)]["history"]
        ep = [e["epoch"] for e in h]
        kw = dict(color=COLORS[r], linestyle=STYLES[s], marker="o", ms=3, label=f"#{i} {r}, seed {s}")
        a1.plot(ep, [e["train_loss"] for e in h], **kw)
        a2.plot(ep, [e["val_macro_f1"] for e in h], **kw)
    a1.set(title="Втрата на train", xlabel="епоха", ylabel="CrossEntropy")
    a2.set(title="macro-F1 на validation", xlabel="епоха", ylabel="macro-F1")
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.set_xticks(range(1, C.EPOCHS + 1))
    a2.axhline(1 / 6, color="gray", lw=0.8, ls="-.")
    a2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return f"![Криві семи запусків](figures/{path.name})"


# =========================================================================== пункт 4
def effects(logs) -> dict:
    e = {"F_scratch": F(logs, "scratch", 1)}
    for r in ("frozen", "unfreeze"):
        vals = [F(logs, r, s) for s in C.SEEDS[r]]
        e[f"mean_{r}"] = float(np.mean(vals))
        e[f"R_{r}"] = float(max(vals) - min(vals))
    e["R"] = max(e["R_frozen"], e["R_unfreeze"])
    e["d_pre"] = e["mean_frozen"] - e["F_scratch"]
    e["d_unf"] = e["mean_unfreeze"] - e["mean_frozen"]
    e["d_total"] = e["d_pre"] + e["d_unf"]
    return e


def verdict(d: float, R: float) -> str:
    if abs(d) <= R:
        return "$\\lvert\\Delta\\rvert \\le R$: різниця не відрізняється від розкиду - результату немає"
    return "$\\lvert\\Delta\\rvert > R$: ефект вартий перевірки, але не доведений"


def effects_markdown(e: dict) -> str:
    return "\n".join([
        "| Величина | Значення |",
        "|---|---|",
        f"| $F_{{\\text{{scratch}},1}}$ | {e['F_scratch']:.4f} |",
        f"| $\\bar F_{{\\text{{frozen}}}}$, $R_{{\\text{{frozen}}}}$ | {e['mean_frozen']:.4f}, {e['R_frozen']:.4f} |",
        f"| $\\bar F_{{\\text{{unfreeze}}}}$, $R_{{\\text{{unfreeze}}}}$ | {e['mean_unfreeze']:.4f}, {e['R_unfreeze']:.4f} |",
        f"| $R=\\max(R_{{\\text{{frozen}}}}, R_{{\\text{{unfreeze}}}})$ | {e['R']:.4f} |",
        f"| $\\Delta_{{\\text{{pre}}}}=\\bar F_{{\\text{{frozen}}}}-F_{{\\text{{scratch}},1}}$ | {e['d_pre']:+.4f} ({pp(e['d_pre'])} п.) |",
        f"| $\\Delta_{{\\text{{unf}}}}=\\bar F_{{\\text{{unfreeze}}}}-\\bar F_{{\\text{{frozen}}}}$ | {e['d_unf']:+.4f} ({pp(e['d_unf'])} п.) |",
        f"| $\\Delta_{{\\text{{pre}}}}+\\Delta_{{\\text{{unf}}}}=\\bar F_{{\\text{{unfreeze}}}}-F_{{\\text{{scratch}},1}}$ | {e['d_total']:+.4f} ({pp(e['d_total'])} п.) |",
        "",
        f"**Інтерпретація.** $\\Delta_{{\\text{{pre}}}}$: {verdict(e['d_pre'], e['R'])} "
        f"($\\lvert\\Delta_{{\\text{{pre}}}}\\rvert / R = {abs(e['d_pre']) / e['R']:.1f}$).  " if e["R"] > 0 else
        f"**Інтерпретація.** $\\Delta_{{\\text{{pre}}}}$: {verdict(e['d_pre'], e['R'])}.  ",
        f"$\\Delta_{{\\text{{unf}}}}$: {verdict(e['d_unf'], e['R'])}"
        + (f" ($\\lvert\\Delta_{{\\text{{unf}}}}\\rvert / R = {abs(e['d_unf']) / e['R']:.1f}$)." if e["R"] > 0 else "."),
    ])


def effects_discussion(logs, e) -> str:
    h = logs[("scratch", 1)]["history"]
    f_sc = [x["val_macro_f1"] for x in h]
    late = f_sc[-4:]
    jump = max([abs(f_sc[i] - f_sc[i - 1]) for i in range(max(1, len(f_sc) - 4), len(f_sc))] or [0.0])
    times = {r: np.mean([logs[(r, s)]["train_time_s"] for s in C.SEEDS[r]]) for r in C.SEEDS}
    fr, un = e["R_frozen"], e["R_unfreeze"]
    bigger = "unfreeze" if un > fr else "frozen"
    return "\n".join([
        "**Що змінює зерно.** `torch.manual_seed(seed)` задає глобальний генератор PyTorch, з якого беруться: "
        "(а) ініціалізація всього, що створюється випадково - у `scratch` це вся мережа (усі згортки й `fc`), "
        "у `frozen` і `unfreeze` лише нова голова `fc` (кістяк - фіксовані ваги ImageNet); "
        "(б) порядок пакетів (перемішування `DataLoader`); (в) аугментації (`RandomResizedCrop`, "
        "`RandomHorizontalFlip`). Отже, у `scratch` зерно змінює і стартову точку всієї мережі, і траєкторію; "
        "у `frozen` - лише старт лінійної голови та потік даних, а задача для `fc` над фіксованими ознаками "
        "майже опукла (логістична регресія з аугментаціями), тому розкид малий; у `unfreeze` ті самі джерела, "
        "але через 8,4 млн параметрів `layer4` і BN у режимі train різні порядки пакетів і кропи ведуть до "
        "різних кінцевих ваг, тому розкид може бути більшим. "
        f"У наших запусках $R_{{\\text{{frozen}}}}={fr:.4f}$, $R_{{\\text{{unfreeze}}}}={un:.4f}$ "
        f"(більший - у `{bigger}`); з трьох значень розмах сам дуже неточний "
        "($\\mathrm{SD}(R_r)\\approx 0{,}89\\,\\sigma$), тож порівнювати розкиди режимів можна лише якісно.",
        "",
        "**Чому $R$ не характеризує розкид запуску 1.** $R$ виміряно на запусках 2-7, де кістяк однаковий "
        "(ImageNet) і зерно впливає лише на голову та потік даних. У `scratch` зерно визначає ініціалізацію "
        "всіх 11,2 млн параметрів, навчання з нуля на 1200 зображеннях з $\\eta=3\\cdot10^{-3}$ набагато "
        "менш стабільне, і його розкид між зернами, найімовірніше, значно більший за $R$ - а оцінити його з "
        "одного запуску неможливо. Крива запуску 1 це підтверджує: macro-F1 на validation за епохи "
        f"{len(f_sc) - len(late) + 1}-{len(f_sc)} = " + ", ".join(f"{v:.3f}" for v in late)
        + f" (розмах {max(late) - min(late):.3f}, найбільший стрибок між сусідніми епохами {jump:.3f}), "
        f"тоді як $R={e['R']:.4f}$. "
        + (f"Висновок щодо $\\Delta_{{\\text{{pre}}}}={e['d_pre']:+.3f}$ від цього не змінюється: ефект у "
           f"{abs(e['d_pre']) / max(jump, 1e-9):.1f} раза більший за найбільший стрибок кривої `scratch` "
           "між епохами, тож жодне правдоподібне коливання запуску 1 його не пояснює. Але точна величина "
           "$\\Delta_{\\text{pre}}$ невизначена приблизно на розкид `scratch`, а не на $R$."
           if abs(e["d_pre"]) > 3 * max(jump, max(late) - min(late)) else
           "Тут $\\Delta_{\\text{pre}}$ сумірна з коливаннями кривої `scratch`, тому порівняння з $R$ "
           "занижує невизначеність і висновок щодо $\\Delta_{\\text{pre}}$ слід вважати нестійким."),
        "",
        "**Чи однаковий бюджет за часом.** Бюджет однаковий за кількістю кроків (304) і даними, але не за часом: "
        "середній час навчання - " + ", ".join(f"`{r}` {times[r]:.1f} с" for r in C.SEEDS) + ". "
        "У `frozen` градієнти рахуються лише для `fc` і зворотний прохід через кістяк не потрібен; у `unfreeze` "
        "він іде лише через `layer4`; у `scratch` - через усю мережу і оновлюються всі параметри. "
        f"Тобто `scratch` отримав найбільше обчислень, а `frozen` - у {times['scratch'] / times['frozen']:.1f} "
        "раза менше за часом.",
    ])


# =========================================================================== пункт 5
def check_selection(logs, e, data_root: Path) -> tuple[dict, str]:
    means = {"scratch": e["F_scratch"], "frozen": e["mean_frozen"], "unfreeze": e["mean_unfreeze"]}
    regime = max(C.SEEDS, key=lambda r: means[r])
    seed = max(C.SEEDS[regime], key=lambda s: F(logs, regime, s))
    if not C.MODEL_PATH.exists():
        sys.exit("Немає lab3_model.pt - спершу train.py.")
    ckpt = torch.load(C.MODEL_PATH, map_location="cpu", weights_only=False)
    problems = []
    if (ckpt.get("regime"), ckpt.get("seed")) != (regime, seed):
        problems.append(f"lab3_model.pt: {ckpt.get('regime')} seed={ckpt.get('seed')}, а за правилом - {regime} seed={seed}")
    if ckpt.get("classes") != C.CLASSES or ckpt.get("img_size") != C.IMG_SIZE:
        problems.append("lab3_model.pt: classes або img_size не відповідають умові")
    if set(ckpt) != {"state_dict", "regime", "seed", "classes", "img_size"}:
        problems.append(f"lab3_model.pt: ключі {sorted(ckpt)}")
    if problems:
        sys.exit("ПОМИЛКА перевірки вибору:\n  - " + "\n  - ".join(problems))
    model = load_model(ckpt)
    # Ваги в lab3_model.pt - саме того запуску: logits validation на CPU мають збігтися з val_logits.npy.
    val_logits, yv = C.predict_logits(model, C.eval_loader(data_root, "validation"), torch.device("cpu"))
    saved = np.load(C.RUNS_DIR / f"{regime}_seed{seed}" / "val_logits.npy")
    max_diff = float(np.abs(val_logits - saved).max())
    agree = float((val_logits.argmax(1) == saved.argmax(1)).mean())
    f1_cpu = C.macro_f1(yv, val_logits.argmax(1))
    if abs(f1_cpu - F(logs, regime, seed)) > 0.01 or agree < 0.98:
        sys.exit(f"ПОМИЛКА: ваги lab3_model.pt не відтворюють журнал запуску {regime} seed={seed} "
                 f"(macro-F1 на CPU {f1_cpu:.4f} проти {F(logs, regime, seed):.4f}, збіг передбачень {agree:.3f}).")
    noise_note = ""
    if regime in ("frozen", "unfreeze") and abs(e["d_unf"]) <= e["R"]:
        noise_note = ("\n\n**Увага:** $\\lvert\\Delta_{\\text{unf}}\\rvert \\le R$, тому вибір між `frozen` і "
                      "`unfreeze` визначив шум, а не доведена перевага режиму. Процедура від цього не змінюється.")
    md = "\n".join([
        "| Режим | $\\bar F_r$ на validation |", "|---|---|",
        *[f"| {r} | {means[r]:.4f}{' ← найбільше' if r == regime else ''} |" for r in C.SEEDS],
        "",
        f"Вибрано режим **{regime}**, у ньому запуск з найбільшим $F_{{r,s}}$: **зерно {seed}** "
        f"($F_{{{regime},{seed}}} = {F(logs, regime, seed):.4f}$; інші зерна: "
        + ", ".join(f"{s} → {F(logs, regime, s):.4f}" for s in C.SEEDS[regime] if s != seed) + ").",
        "",
        f"Перевірка `lab3_model.pt` командою аналізу: `regime={ckpt['regime']}`, `seed={ckpt['seed']}`, "
        f"`img_size={ckpt['img_size']}` відповідають правилу вибору за журналами ✅; логіти validation, "
        f"обчислені на CPU з цих ваг, збігаються з `val_logits.npy` запуску (макс. |різниця| = {max_diff:.2e}, "
        f"збіг передбачень {100 * agree:.2f} %, macro-F1 {f1_cpu:.4f}).",
    ]) + noise_note
    return {"regime": regime, "seed": seed, "val_f1": F(logs, regime, seed), "means": means}, md


def load_model(ckpt) -> torch.nn.Module:
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, len(C.CLASSES))
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


def test_evaluation(sel, data_root: Path):
    """ЄДИНЕ місце, де завантажується test. Викликається лише з команди аналізу, на CPU."""
    torch.set_num_threads(max(1, torch.get_num_threads()))
    ckpt = torch.load(C.MODEL_PATH, map_location="cpu", weights_only=False)
    model = load_model(ckpt)
    loader = C.eval_loader(data_root, "test")
    logits, y = C.predict_logits(model, loader, torch.device("cpu"))
    np.save(C.RESULTS_DIR / "test_logits.npy", logits)
    return logits, y, loader.dataset


def confusion_figure(cm, path=C.FIG_DIR / "confusion_matrix.png") -> str:
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(6), C.CLASSES, rotation=35, ha="right")
    ax.set_yticks(range(6), C.CLASSES)
    ax.set_xlabel("передбачений клас")
    ax.set_ylabel("справжній клас")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Матриця плутанини на test")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return f"![Матриця плутанини](figures/{path.name})"


def test_markdown(sel, logits, y, e) -> tuple[str, dict]:
    pred = logits.argmax(1)
    f1 = C.macro_f1(y, pred)
    acc = float(accuracy_score(y, pred))
    n = len(y)
    se = math.sqrt(acc * (1 - acc) / n)
    cm = confusion_matrix(y, pred, labels=list(range(6)))
    diff = f1 - sel["val_f1"]
    mean_r = sel["means"][sel["regime"]]
    lines = [
        f"| Модель | macro-F1 validation | macro-F1 test | accuracy test |",
        "|---|---|---|---|",
        f"| {sel['regime']}, зерно {sel['seed']} | {sel['val_f1']:.4f} | **{f1:.4f}** | {acc:.4f} |",
        "",
        "Матриця плутанини (рядки - справжній клас, стовпці - передбачений):",
        "",
        "| справжній \\ передбачений | " + " | ".join(C.CLASSES) + " | разом |",
        "|---|" + "---|" * 7,
        *[f"| **{C.CLASSES[i]}** | " + " | ".join(str(int(v)) for v in cm[i]) + f" | {int(cm[i].sum())} |" for i in range(6)],
        "",
        confusion_figure(cm),
        "",
        f"**Зміщення через вибір найкращого.** $F^{{\\text{{test}}}} - F^{{\\text{{val}}}}_{{\\text{{вибраний}}}} = "
        f"{f1:.4f} - {sel['val_f1']:.4f} = {diff:+.4f}$ ({pp(diff)} п.); для порівняння, середнє режиму "
        f"$\\bar F_{{\\text{{{sel['regime']}}}}} = {mean_r:.4f}$ відрізняється від test на {f1 - mean_r:+.4f}. "
        f"Шум скінченної вибірки: $p = {acc:.4f}$, $n = {n}$, "
        f"$\\mathrm{{SE}} = \\sqrt{{p(1-p)/n}} = {se:.4f}$ (≈ {100 * se:.2f} п.); для validation "
        f"($n=1498$) - така сама величина, тож різниця двох незалежних оцінок має SE ≈ "
        f"{math.sqrt(2) * se:.4f}. Вибір максимуму з трьох запусків додає оптимізму приблизно на різницю між "
        f"найкращим і середнім запуском режиму: {sel['val_f1'] - mean_r:+.4f}. "
        + ("Тут різниця має навіть протилежний знак: test вищий за validation."
           if diff > 0 else
           ("Спад на test у межах двох SE різниці, тобто зміщення не виділяється з шуму вибірки."
            if abs(diff) <= 2 * math.sqrt(2) * se else
            "Спад на test перевищує дві SE різниці - зміщення (разом із різницею половин) видно."))
        + " Зміщення може бути непомітним або навіть від'ємним, бо (1) різниця між зернами "
        "в одному режимі мала порівняно з SE вибірки, тож «найкращий» запуск обрано майже випадково; (2) test і "
        "validation - різні випадкові половини `seg_test`, і їхні оцінки відрізняються на величину порядку SE "
        "незалежно від вибору; (3) складність половин може відрізнятися (інший склад важких зображень).",
    ]
    return "\n".join(lines), {"macro_f1": f1, "accuracy": acc, "se": se, "cm": cm.tolist()}


def five_errors(logits, y, ds) -> tuple[list[dict], dict]:
    pred = logits.argmax(1)
    prob = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    files = np.array(ds.files)
    pairs = {}
    for i in np.where(pred != y)[0]:
        pairs.setdefault((int(y[i]), int(pred[i])), []).append(int(i))
    order = sorted(pairs, key=lambda k: (-len(pairs[k]), k[0], k[1]))
    for k in order:
        pairs[k].sort(key=lambda i: files[i])  # за іменем як рядок
    chosen, rnd = [], 0
    while len(chosen) < 5 and any(len(pairs[k]) > rnd for k in order):
        for k in order[: 5 if rnd == 0 else len(order)]:
            if len(chosen) == 5:
                break
            if len(pairs[k]) > rnd:
                i = pairs[k][rnd]
                chosen.append({"idx": i, "file": str(files[i]), "true": C.CLASSES[k[0]], "pred": C.CLASSES[k[1]],
                               "prob": float(prob[i, k[1]]), "count": len(pairs[k])})
        rnd += 1
    return chosen, pairs


def errors_markdown(chosen, data_root: Path, path=C.FIG_DIR / "five_errors.png") -> str:
    if not chosen:
        return "На test немає жодної помилки - таблиця помилок порожня."
    notes = json.loads(ERROR_NOTES.read_text(encoding="utf-8")) if ERROR_NOTES.exists() else {}
    fig, axes = plt.subplots(1, len(chosen), figsize=(3.2 * len(chosen), 3.9))
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, chosen):
        ax.imshow(C.load_rgb(C.image_path(data_root, "test", c["true"], c["file"])))
        ax.set_title(f"{c['file']}\nсправжній: {c['true']}\nпередбачено: {c['pred']} ({c['prob']:.2f})", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    lines = ["| Файл | Справжній клас | Передбачений клас | Імовірність передбаченого класу | "
             "Кількість таких помилок у test | Категорія (одним реченням) |",
             "|---|---|---|---|---|---|"]
    missing = []
    for c in chosen:
        note = notes.get(c["file"], "").strip()
        if not note:
            missing.append(c["file"])
            note = "_заповніть у `error_notes.json`_"
        lines.append(f"| `{c['file']}` | {c['true']} | {c['pred']} | {c['prob']:.3f} | {c['count']} | {note} |")
    lines += ["", f"![П'ять характерних помилок](figures/{path.name})", "",
              "Порядок вибору: пари (справжній, передбачений) за спаданням кількості, при рівності - за зростанням "
              "індексу справжнього, потім передбаченого класу; з кожної пари - перший файл за іменем як рядок.",
              "",
              "Плутанина **glacier ↔ mountain** - властивість набору: заснiжені гірські вершини й льодовики часто "
              "є на тому самому кадрі, а межа між класами в розмітці умовна; «виправляти» її не потрібно."]
    if missing:
        print("УВАГА: немає опису категорії в error_notes.json для: " + ", ".join(missing))
        if not ERROR_NOTES.exists() or set(notes) != {c["file"] for c in chosen}:
            template = {c["file"]: notes.get(c["file"], "") for c in chosen}
            ERROR_NOTES.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Створено шаблон {ERROR_NOTES.name}: допишіть по одному реченню й повторіть analyze.py.")
    return "\n".join(lines)


# =========================================================================== пункт 6
def conclusion(e, logs, sel, test) -> str:
    R = e["R"]
    times = {r: np.mean([logs[(r, s)]["train_time_s"] for s in C.SEEDS[r]]) for r in C.SEEDS}

    def sentence(name, d, what):
        direction = "позитивний" if d > 0 else ("негативний" if d < 0 else "нульовий")
        if abs(d) > R:
            ratio = f"(у {abs(d) / R:.1f} раза більше за розкид), " if R > 0 else ""
            rel = (f"$\\lvert\\Delta\\rvert = {abs(d):.4f} > R = {R:.4f}$ {ratio}"
                   "тож ефект вартий перевірки, хоч за правилом із трьома зернами й не доведений")
        else:
            rel = (f"$\\lvert\\Delta\\rvert = {abs(d):.4f} \\le R = {R:.4f}$, тож різниця не відрізняється "
                   "від розкиду між зернами - результату немає")
        return (f"**{name}** ({what}). Напрям: {direction}"
                f" ({'unfreeze' if 'unf' in name else 'frozen'} {'краще' if d > 0 else 'не краще'}). Величина: ${name_tex(name)} = {d:+.4f}$, тобто {pp(d)} пункту macro-F1. "
                f"Співвідношення з розкидом: {rel}.")

    def name_tex(name):
        return "\\Delta_{\\text{pre}}" if "pre" in name else "\\Delta_{\\text{unf}}"

    if abs(e["d_unf"]) > R and e["d_unf"] > 0:
        rec = ("`unfreeze`: його перевага над `frozen` перевищує розкид, а додатковий час навчання "
               f"({times['unfreeze']:.0f} с проти {times['frozen']:.0f} с) невеликий")
    else:
        rec = ("`frozen`: попередньо навчені ознаки дають майже весь виграш, різниця з `unfreeze` у межах "
               f"розкиду, а навчання найшвидше ({times['frozen']:.0f} с проти {times['unfreeze']:.0f} с у `unfreeze` "
               f"і {times['scratch']:.0f} с у `scratch`) і найстабільніше між зернами")
    return "\n\n".join([
        sentence("Δ_pre", e["d_pre"], "внесок попередньо навчених ознак: frozen проти scratch") .replace("**Δ_pre**", "**$\\Delta_{\\text{pre}}$**"),
        sentence("Δ_unf", e["d_unf"], "внесок донавчання `layer4`: unfreeze проти frozen").replace("**Δ_unf**", "**$\\Delta_{\\text{unf}}$**"),
        f"Числа: $F_{{\\text{{scratch}},1}} = {e['F_scratch']:.4f}$, $\\bar F_{{\\text{{frozen}}}} = {e['mean_frozen']:.4f}$ "
        f"($R_{{\\text{{frozen}}}} = {e['R_frozen']:.4f}$), $\\bar F_{{\\text{{unfreeze}}}} = {e['mean_unfreeze']:.4f}$ "
        f"($R_{{\\text{{unfreeze}}}} = {e['R_unfreeze']:.4f}$); повний виграш трансферу "
        f"$\\Delta_{{\\text{{pre}}}}+\\Delta_{{\\text{{unf}}}} = {e['d_total']:+.4f}$ ({pp(e['d_total'])} п.). "
        f"Вибрана модель ({sel['regime']}, зерно {sel['seed']}) на test: macro-F1 = {test['macro_f1']:.4f}.",
        "Обидва ефекти виміряно за конкретного бюджету в 304 кроки оптимізатора (8 епох по 38 кроків): з довшим "
        "навчанням `scratch` міг би скоротити відставання, тому $\\Delta_{\\text{pre}}$ - це перевага трансферу саме "
        "за малого бюджету, а не гранична. Крім того, розкид `scratch` між зернами не виміряно (один запуск).",
        f"Для нової задачі з 200 зображеннями на клас я взяв би режим {rec}.",
    ])


# =========================================================================== main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, type=Path,
                    help="тека, що містить seg_train/seg_train і seg_test/seg_test")
    args = ap.parse_args()
    C.FIG_DIR.mkdir(exist_ok=True)
    C.RESULTS_DIR.mkdir(exist_ok=True)

    logs, split_hash = load_logs()
    runs_md = runs_table(logs)
    curves_md = curves_figure(logs)
    e = effects(logs)
    eff_md = effects_markdown(e)
    disc_md = effects_discussion(logs, e)
    print(runs_md, eff_md, sep="\n\n")

    sel, sel_md = check_selection(logs, e, args.data_root)
    print(sel_md)

    logits, y, ds = test_evaluation(sel, args.data_root)  # test - один раз, CPU
    test_md, test = test_markdown(sel, logits, y, e)
    chosen, _ = five_errors(logits, y, ds)
    err_md = errors_markdown(chosen, args.data_root)
    concl_md = conclusion(e, logs, sel, test)
    print(test_md, err_md, concl_md, sep="\n\n")

    C.update_readme({
        "runs": runs_md + "\n\n" + curves_md,
        "effects": eff_md,
        "discussion": disc_md,
        "selection": sel_md,
        "test": test_md,
        "errors": err_md,
        "conclusion": concl_md,
    }, C.RESULTS_DIR / "analysis.md")
    (C.RESULTS_DIR / "analysis.json").write_text(json.dumps({
        "split_sha256": split_hash, "effects": e, "selection": sel, "test": test,
        "five_errors": chosen,
        "runs": {f"{r}_seed{s}": logs[(r, s)]["final"] | {"train_time_s": logs[(r, s)]["train_time_s"]}
                 for r, s in C.RUN_ORDER},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nREADME.md оновлено (results/analysis.md, results/analysis.json).")


if __name__ == "__main__":
    main()
