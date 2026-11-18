"""Перевірки пунктів 1-2: пакет після перетворень, початкова втрата, параметри, що змінюється, дослід із BN."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from common import (CLASSES, FIG_DIR, MEAN, REGIMES, STD, TOP_MODULES, TOTAL_PARAMS,  # noqa: E402
                    build_model, fmt, n_params, set_train_mode, train_loader)

LN6 = math.log(6)


# --------------------------------------------------------------------------- пункт 1
def batch_figure(data_root: Path, path: Path = FIG_DIR / "train_batch.png") -> str:
    """Перші 16 зображень навчального пакета так, як їх отримує модель (з оберненим нормуванням)."""
    torch.manual_seed(1)
    x, y = next(iter(train_loader(data_root)))
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    fig, axes = plt.subplots(4, 4, figsize=(9, 9.6))
    for ax, img, lab in zip(axes.flat, x[:16], y[:16]):
        ax.imshow((img * std + mean).clamp(0, 1).permute(1, 2, 0).numpy())
        ax.set_title(f"{int(lab)}: {CLASSES[int(lab)]}", fontsize=10)
        ax.axis("off")
    fig.suptitle("Перший навчальний пакет після аугментацій (обернене нормування), 160×160", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return (f"![Пакет після перетворень](figures/{path.name})\n\n"
            f"Розмір пакета: `{tuple(x.shape)}`, діапазон значень після нормування: "
            f"[{x.min():.2f}; {x.max():.2f}]. Підпис над зображенням - індекс і назва класу.")


@torch.no_grad()
def initial_loss(regime: str, data_root: Path, device) -> dict:
    model, _ = build_model(regime, 1, device)
    loader = train_loader(data_root)
    set_train_mode(model, regime)
    x, y = next(iter(loader))
    x, y = x.to(device), y.to(device)
    feats = {}
    h = model.avgpool.register_forward_hook(lambda m, i, o: feats.__setitem__("f", o.flatten(1)))
    logits = model(x)
    h.remove()
    loss = nn.functional.cross_entropy(logits, y).item()
    return {
        "loss": loss,
        "logit_std": logits.std(dim=1).mean().item(),        # розкид логітів між класами
        "feat_norm": feats["f"].norm(dim=1).mean().item(),   # норма 512-вимірних ознак
        "feat_mean": feats["f"].mean().item(),
    }


def initial_loss_markdown(res: dict) -> str:
    lines = [
        "| Режим | $L_0$ | $L_0-\\ln 6$ | сер. ‖ознаки‖ (512-вим.) | сер. std логітів між класами |",
        "|---|---|---|---|---|",
    ]
    for r, v in res.items():
        lines.append(f"| {r} | {fmt(v['loss'])} | {v['loss'] - LN6:+.4f} | {v['feat_norm']:.2f} | {v['logit_std']:.3f} |")
    lines.append(f"\n$\\ln 6 \\approx {LN6:.4f}$ - втрата моделі, що дає всім класам імовірність $1/6$.\n")
    s, f = res["scratch"], res["frozen"]

    def near(v):
        d = v["loss"] - LN6
        if abs(d) < 0.05:
            return "практично збігається з $\\ln 6$"
        if d < 0:
            return "трохи нижча за $\\ln 6$ (нерівність виконується в середньому, а це один пакет)"
        return "близька до $\\ln 6$" if d < 0.3 else "помітно вища за $\\ln 6$"
    cmp_norm = "більші" if f["feat_norm"] > s["feat_norm"] else "не більші"
    lines.append(
        "**Пояснення.** Для будь-яких логітів $z$ виконується $\\log\\sum_k e^{z_k} \\ge \\bar z + \\ln 6$, "
        "тому $\\mathrm{CE} = \\log\\sum_k e^{z_k} - z_y \\ge \\ln 6 + (\\bar z - z_y)$. Голова `fc` випадкова й не "
        "пов'язана з мітками, тож $\\mathbb{E}[\\bar z - z_y]=0$ і очікувано $L_0 \\ge \\ln 6$; рівність - лише "
        "коли логіти однакові. Перевищення над $\\ln 6$ зростає з розкидом логітів між класами, а той пропорційний "
        "нормі 512-вимірних ознак на вході `fc` (ваги голови $\\sim U(-1/\\sqrt{512}, 1/\\sqrt{512})$). "
        f"У scratch (випадкові згортки, BN у режимі train) середня норма ознак {s['feat_norm']:.2f}, розкид логітів "
        f"{s['logit_std']:.3f}, і $L_0$ {near(s)} (відхилення {s['loss'] - LN6:+.3f}). У frozen ознаки ImageNet-кістяка "
        f"(BN в eval зі статистиками ImageNet) {cmp_norm} за нормою ({f['feat_norm']:.2f}), розкид логітів "
        f"{f['logit_std']:.3f}, і $L_0$ {near(f)} (відхилення {f['loss'] - LN6:+.3f}). Відхилення не є помилкою: "
        "так поводиться нова випадкова лінійна голова, логіти якої масштабуються разом з ознаками; помилкою було б "
        "$L_0$ значно нижче $\\ln 6$ (витік міток) або NaN / дуже великі значення (немає нормування)."
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- пункт 2: параметри
def params_check(device) -> tuple[str, bool]:
    lines = ["| Режим | Усього | `requires_grad=True` | Очікувано | Групи AdamW (параметрів, lr) | "
             "Заморожених в оптимізаторі | Усі trainable в оптимізаторі | Збіг |",
             "|---|---|---|---|---|---|---|---|"]
    all_ok = True
    for regime, cfg in REGIMES.items():
        model, opt = build_model(regime, 1, device)
        total = n_params(model.parameters())
        trainable = n_params(p for p in model.parameters() if p.requires_grad)
        in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
        frozen_in_opt = sum(1 for p in model.parameters() if not p.requires_grad and id(p) in in_opt)
        trainable_missing = sum(1 for p in model.parameters() if p.requires_grad and id(p) not in in_opt)
        groups = "; ".join(f"`{g['name']}`: {n_params(g['params']):,} / {g['lr']:g}".replace(",", " ")
                           for g in opt.param_groups)
        expected_groups = [(n, lr) for n, lr in cfg["groups"]]
        ok = (total == TOTAL_PARAMS and trainable == cfg["expected_trainable"] and frozen_in_opt == 0
              and trainable_missing == 0 and n_params(p for g in opt.param_groups for p in g["params"]) == trainable
              and [(g["name"], g["lr"]) for g in opt.param_groups] == expected_groups
              and all(g["weight_decay"] == 1e-4 for g in opt.param_groups))
        all_ok &= ok
        lines.append(f"| {regime} | {total:,} | {trainable:,} | {cfg['expected_trainable']:,} | {groups} | "
                     f"{frozen_in_opt} | {'так' if trainable_missing == 0 else 'ні'} | {'✅' if ok else '❌'} |"
                     .replace(",", " "))
    lines.append("\nКількість параметрів - сума `numel()`. Для `unfreeze`: `fc` = 3 078, `layer4` = 8 393 728. "
                 "У всіх групах `weight_decay = 1e-4`.")
    return "\n".join(lines), all_ok


# --------------------------------------------------------------------------- пункт 2: що змінюється
def _is_bn_buffer(name: str) -> bool:
    return name.endswith(("running_mean", "running_var", "num_batches_tracked"))


def run_change_check(regime: str, data_root: Path, device, use_set_train_mode: bool = True) -> dict:
    """5 кроків оптимізатора на перших 5 пакетах і точне порівняння state_dict по модулях."""
    model, opt = build_model(regime, 1, device)
    loader = train_loader(data_root)
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if use_set_train_mode:
        set_train_mode(model, regime)
    else:
        model.train()  # навмисна помилка
    criterion = nn.CrossEntropyLoss()
    losses = []
    for step, (x, y) in enumerate(loader):
        if step == 5:
            break
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    after = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    param_names = {n for n, _ in model.named_parameters()}

    rows = []
    for mod in TOP_MODULES:
        keys = [k for k in before if k.startswith(mod + ".")]
        pkeys = [k for k in keys if k in param_names]
        bkeys = [k for k in keys if _is_bn_buffer(k)]
        p_changed = any(not torch.equal(before[k], after[k]) for k in pkeys)
        has_bn = any(isinstance(m, nn.BatchNorm2d) for m in getattr(model, mod).modules())
        bn_changed = any(not torch.equal(before[k], after[k]) for k in bkeys) if has_bn else None
        frozen = mod in REGIMES[regime]["eval_modules"]
        if frozen:
            exp_p, exp_bn = False, (False if has_bn else None)
        else:
            exp_p, exp_bn = True, (True if has_bn else None)
        rows.append({"module": mod, "params_changed": p_changed, "bn_changed": bn_changed,
                     "ok": (p_changed == exp_p and bn_changed == exp_bn)})

    k = "layer1.0.bn1"
    bn_delta = {
        "running_mean": (after[f"{k}.running_mean"] - before[f"{k}.running_mean"]).abs().max().item(),
        "running_var": (after[f"{k}.running_var"] - before[f"{k}.running_var"]).abs().max().item(),
        "num_batches_tracked": int(after[f"{k}.num_batches_tracked"] - before[f"{k}.num_batches_tracked"]),
    }
    return {"rows": rows, "losses": losses, "bn_delta": bn_delta}


def _yn(v):
    return "немає BN" if v is None else ("так" if v else "ні")


def changes_markdown(results: dict[str, dict]) -> tuple[str, bool]:
    lines = ["| Режим | Модуль | Параметри змінилися | Ковзні статистики BN змінилися | Збігається з очікуваним |",
             "|---|---|---|---|---|"]
    ok = True
    for regime, res in results.items():
        for r in res["rows"]:
            ok &= r["ok"]
            lines.append(f"| {regime} | `{r['module']}` | {_yn(r['params_changed'])} | {_yn(r['bn_changed'])} | "
                         f"{'так' if r['ok'] else 'НІ'} |")
    lines.append(f"\n**Усі рядки збігаються з очікуваним: {'так' if ok else 'НІ'}.** Порівняння точне "
                 "(`torch.equal`), враховано `running_mean`, `running_var`, `num_batches_tracked`.")
    return "\n".join(lines), ok


def bn_experiment_markdown(correct: dict, buggy: dict) -> str:
    lines = ["| Модуль | Параметри змінилися | Ковзні статистики BN змінилися |", "|---|---|---|"]
    for r in buggy["rows"]:
        lines.append(f"| `{r['module']}` | {_yn(r['params_changed'])} | {_yn(r['bn_changed'])} |")
    bd, cd = buggy["bn_delta"], correct["bn_delta"]
    lines += [
        "",
        "Максимальна абсолютна зміна статистик `layer1.0.bn1` після 5 кроків:",
        "",
        "| Варіант | max \\|Δ `running_mean`\\| | max \\|Δ `running_var`\\| | Δ `num_batches_tracked` |",
        "|---|---|---|---|",
        f"| `set_train_mode` (правильно) | {cd['running_mean']:.6g} | {cd['running_var']:.6g} | {cd['num_batches_tracked']} |",
        f"| `model.train()` (помилка) | {bd['running_mean']:.6g} | {bd['running_var']:.6g} | {bd['num_batches_tracked']} |",
        "",
        "Втрата на 5 перевірочних кроках (frozen, зерно 1):",
        "",
        "| Крок | 1 | 2 | 3 | 4 | 5 |",
        "|---|---|---|---|---|---|",
        "| `set_train_mode` | " + " | ".join(f"{v:.4f}" for v in correct["losses"]) + " |",
        "| `model.train()` | " + " | ".join(f"{v:.4f}" for v in buggy["losses"]) + " |",
    ]
    changed_bn = [r["module"] for r in buggy["rows"] if r["bn_changed"]]
    changed_p = [r["module"] for r in buggy["rows"] if r["params_changed"]]
    lines += [
        "",
        f"**Результат.** Параметри змінилися лише в: {', '.join(f'`{m}`' for m in changed_p) or '-'}; "
        f"ковзні статистики BN змінилися в: {', '.join(f'`{m}`' for m in changed_bn) or '-'}. "
        f"Втрата на кроці 5 / кроці 1: {correct['losses'][-1] / correct['losses'][0]:.2f} (правильно) і "
        f"{buggy['losses'][-1] / buggy['losses'][0]:.2f} (`model.train()`): в обох варіантах втрата того самого порядку "
        "й спадає, тож за кривою втрати на train помилку не відрізнити від нормального навчання - її видно лише "
        "прямою перевіркою буферів (і, можливо, за розбіжністю train/validation).",
    ]
    return "\n".join(lines)
