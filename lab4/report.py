"""Генерація markdown-блоків README з lab4_results.json (без залежностей від torch/onnx)."""
from __future__ import annotations

import math

from common import CLASSES, fint


def f(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}"


def sg(x: float, nd: int = 4) -> str:
    return f"{x:+.{nd}f}"


def yn(v) -> str:
    return "так" if v else "ні"


def ok(v: bool) -> str:
    return "✅" if v else "❌"


# --------------------------------------------------------------------------- блоки
def block_env(R: dict) -> str:
    e, s, m = R["environment"], R["session"], R["model"]
    flags = e["cpu_int8"]
    if flags["known"]:
        det = ", ".join(f"{k}: {'так' if v else 'ні'}" for k, v in flags["detected"].items())
        int8_hw = f"{yn(flags['int8_dot_product'])} ({det})"
    else:
        int8_hw = "не вдалося визначити автоматично (допишіть вручну за документацією процесора)"
    g = R["meta"]["git"]
    git = "немає git" if g["commit"] is None else f"`{g['commit'][:12]}`, незакомічені зміни: {yn(g['dirty'])}"
    rows = [
        ("Процесор", e["cpu_model"]),
        ("Цілочисельні інструкції (VNNI / dot-product / I8MM)", int8_hw),
        ("Логічних ядер (усього; у вимірюванні використано 1 потік)", e["cpu_count_logical"]),
        ("Операційна система", e["os"]),
        ("Python", e["python"]),
        ("PyTorch", e["torch"]),
        ("torchvision", e["torchvision"]),
        ("ONNX", e["onnx"]),
        ("ONNX Runtime", e["onnxruntime"]),
        ("NumPy / scikit-learn / Pillow", f"{e['numpy']} / {e['scikit-learn']} / {e['pillow']}"),
        ("Провайдер, потоки", f"CPUExecutionProvider; intra_op = {s['intra_op_num_threads']}, inter_op = {s['inter_op_num_threads']}"),
        ("Рівень оптимізації графа", f"за замовчуванням ({s['graph_optimization_level_default']})"),
        ("Розмір пакета (затримка / якість)", "1 / 64"),
        ("Модель ЛР3", f"режим `{m['regime']}`, зерно {m['seed']}, img_size {m['img_size']}"),
        ("Коміт коду", git),
        ("SHA-256 `lab3_model.pt`", f"`{R['meta']['model_sha256']}`"),
        ("SHA-256 `split.csv`", f"`{R['meta']['split_sha256']}`"),
    ]
    return "| Параметр | Значення |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)


def block_checks(R: dict) -> str:
    sc = R["split_control"]
    L = ["Клітинка: «кількість / сума числових імен файлів»; ✅ - збіглося з контрольною таблицею ЛР3.\n",
         "| Клас | train | test |", "|---|---|---|"]
    for cls in CLASSES:
        cells = []
        for part in ("train", "test"):
            c = sc["parts"][part]["per_class"][cls]
            cells.append(f"{c['count']} / {fint(c['sum'])} {ok(c['ok'])}")
        L.append(f"| {cls} | " + " | ".join(cells) + " |")
    tot = [sc["parts"][p]["total"] for p in ("train", "test")]
    L.append("| **Разом** | " + " | ".join(f"{t['count']} / {fint(t['sum'])} {ok(t['ok'])}" for t in tot) + " |")
    L.append(f"\nУсі клітинки збіглися: **{yn(sc['ok'])}**; файлів, що входять і в train, і в test: {sc['overlap_train_test']}.\n")
    ci = R["calibration"]
    L += ["**Калібрувальна вибірка** (200 зображень train; `default_rng(0).permutation(1200)[:200]` "
          "за відсортованим за іменем списком):\n",
          "| Величина | Отримано | Контроль | Збіг |", "|---|---|---|---|",
          f"| Кількість | {ci['count']} | {ci['expected']['count']} | {ok(ci['count'] == ci['expected']['count'])} |",
          f"| Сума числових імен | {fint(ci['sum'])} | {fint(ci['expected']['sum'])} | {ok(ci['sum'] == ci['expected']['sum'])} |"]
    for cls in CLASSES:
        got, exp = ci["by_class"][cls], ci["expected"]["by_class"][cls]
        L.append(f"| {cls} | {got} | {exp} | {ok(got == exp)} |")
    return "\n".join(L)


def block_export(R: dict) -> str:
    x, q = R["export"], R["quantization"]
    ch = x["checks"]
    lab3 = x["lab3_test_macro_f1"]
    L = ["| Величина | Значення | Контроль | Збіг |", "|---|---|---|---|",
         f"| max \\|z_ONNX − z_PyTorch\\| | {x['max_abs_logit_diff']:.3e} | < 1e-3 (порядок 1e-5) | {ok(ch['max_diff_below_1e-3'])} |",
         f"| Частка збігу argmax | {f(x['class_agreement'])} | 1.0000 | {ok(ch['class_agreement_is_1'])} |",
         f"| macro-F1 PyTorch (test) | {f(x['macro_f1_pytorch'])} | = число test з ЛР3" +
         (f" ({f(lab3)})" if lab3 is not None else " (звірте вручну)") + " | " +
         (ok(ch["f1_matches_lab3"]) if ch["f1_matches_lab3"] is not None else "—") + " |",
         f"| macro-F1 ONNX FP32 (test) | {f(x['macro_f1_onnx_fp32'])} | = macro-F1 PyTorch | {ok(ch['f1_equal'])} |",
         f"| Вузлів `Conv` | {x['ops']['Conv']} | 20 | {ok(ch['conv_nodes_20'])} |",
         f"| Вузлів `BatchNormalization` | {x['ops']['BatchNormalization']} | 0 | {ok(ch['no_batchnorm'])} |",
         f"| Усього вузлів у графі | {x['ops']['total_nodes']} | — | — |",
         ]
    L.append("\n**Час (окремо):**\n")
    L += ["| Етап | Час, с |", "|---|---|",
          f"| Експорт у ONNX (`torch.onnx.export`) | {f(x['time_s'], 2)} |",
          f"| Підготовка графа (`quant_pre_process`) | {f(q['preprocess_time_s'], 2)} |",
          f"| Калібрування й статична квантизація (per-channel) | {f(q['quantize_time_s'], 2)} |",
          f"| Квантизація per-tensor (дослід, п. 4) | {f(R['per_tensor']['quantize_time_s'], 2)} |",
          f"| Усе виконання команди (з вимірюванням затримки) | {f(R['total_runtime_s'], 1)} |"]
    return "\n".join(L)


def _qrow(name: str, r: dict) -> str:
    return (f"| {name} | {f(r['macro_f1'])} | {f(r['accuracy'])} | {f(r['agreement'])} | {r['b']} | {r['c']} | "
            f"{sg(r['delta_acc'])} ± {f(r['se_delta_acc'])} |")


QHEAD = ("| Варіант | macro-F1 | accuracy | Згода з FP32 | b | c | Δacc ± SE |\n"
         "|---|---|---|---|---|---|---|")


def block_quality(R: dict) -> str:
    q = R["quality"]
    a, b_ = q["fp32"], q["int8"]
    n = q["n"]
    L = [QHEAD, _qrow("FP32", a), _qrow("INT8 (per-channel)", b_), ""]
    L.append(f"n = {n}; b - INT8 правильно, FP32 помиляється; c - навпаки.\n")
    s = b_["b"] + b_["c"]
    L.append(f"**Правило інтерпретації.** $|b-c| = {abs(b_['b'] - b_['c'])}$; $2\\sqrt{{b+c}} = 2\\sqrt{{{s}}} = {f(b_['threshold_2sqrt'], 2)}$. "
             f"Оскільки ${'|b-c| \\le 2\\sqrt{b+c}' if b_['within_noise'] else '|b-c| > 2\\sqrt{b+c}'}$, "
             f"різниця якості **{b_['verdict']}**.\n")
    ratio = q["se_ratio_single_to_paired"]
    L.append(f"**Парна похибка проти похибки однієї моделі.** $\\mathrm{{SE}}(\\Delta_{{acc}}) = \\sqrt{{b+c}}/n = {f(b_['se_delta_acc'])}$, "
             f"тоді як $\\sqrt{{p(1-p)/n}} = {f(q['single_model_se'])}$ при $p = {f(a['accuracy'])}$" +
             (f" - парна похибка менша у {ratio:.1f} раза.\n" if ratio else " (b + c = 0: парна похибка нульова).\n"))
    L.append(f"Згода INT8 з FP32: {f(b_['agreement'])} ({b_['n_disagree']} з {n} зображень дають інший клас).")
    return "\n".join(L)


def block_ranges(R: dict) -> str:
    cr = R["channel_ranges"]
    L = [f"Для кожного з {cr['n_conv']} вузлів `Conv` графа `lab4_fp32.onnx`: $\\alpha_c = \\max|w|$ за елементами каналу $c$, "
         "$r = \\max_c\\alpha_c / \\mathrm{median}_c\\,\\alpha_c$.\n",
         "| # | Згортка | Форма ваги | $r$ | $\\log_2 r$, біт |", "|---|---|---|---|---|"]
    for i, c in enumerate(cr["top3"], 1):
        L.append(f"| {i} | `{c['name']}` | {tuple(c['shape'])} | {f(c['r'], 2)} | {f(c['bits_median_channel'], 2)} |")
    L.append(f"\nМедіана $r$ за {cr['n_conv']} згортками: **{f(cr['median_r'], 2)}**, тобто медіанному каналу "
             f"потензорний крок коштує $\\log_2 {f(cr['median_r'], 2)} = {f(cr['median_r_bits'], 2)}$ біта.\n")
    L.append("<details><summary>Усі згортки</summary>\n\n| Згортка | Форма | $r$ |\n|---|---|---|")
    for c in cr["convs"]:
        L.append(f"| `{c['name']}` | {tuple(c['shape'])} | {f(c['r'], 2)} |")
    L.append("\n</details>")
    return "\n".join(L)


def block_per_tensor(R: dict) -> str:
    q, pt = R["quality"], R["per_tensor"]
    i8, r = q["int8"], pt["row"]
    pr = pt["prediction"]
    L = [QHEAD, _qrow("FP32", q["fp32"]), _qrow("INT8 (per-channel)", i8), _qrow("INT8 (per-tensor)", r), ""]
    L.append("**Розбіжності з FP32** (зображення, на яких передбачений клас інший):\n")
    L += ["| Варіант | Усього розбіжностей | b (INT8 правильно, FP32 ні) | c (FP32 правильно, INT8 ні) | Обидва хибні, різні класи |",
          "|---|---|---|---|---|"]
    for name, row in (("INT8 (per-channel)", i8), ("INT8 (per-tensor)", r)):
        L.append(f"| {name} | {row['n_disagree']} | {row['b']} | {row['c']} | {row['both_wrong_diff']} |")
    L.append(f"\nПравило п. 3 для per-tensor: $|b-c| = {abs(r['b'] - r['c'])}$, $2\\sqrt{{b+c}} = {f(r['threshold_2sqrt'], 2)}$ → "
             f"**{r['verdict']}**.\n")
    L.append("**Зіставлення з прогнозом** (прогноз - у розділі «Прогноз до запуску»):\n")
    L += ["| Твердження прогнозу | Прогноз | Результат | Збіг |", "|---|---|---|---|",
          f"| Згода з FP32 для per-tensor нижча, ніж для per-channel ({f(r['agreement'])} проти {f(i8['agreement'])}) | "
          f"{yn(pr['agreement_falls_predicted'])} | {yn(pr['agreement_falls_actual'])} | {ok(pr['agreement_match'])} |",
          f"| Зміна якості відносно FP32 відрізняється від шуму (правило п. 3) | "
          f"{yn(pr['f1_change_beyond_noise_predicted'])} | {yn(pr['f1_change_beyond_noise_actual'])} | {ok(pr['f1_match'])} |",
          f"| macro-F1 per-tensor / per-channel / FP32 | — | {f(r['macro_f1'])} / {f(i8['macro_f1'])} / {f(q['fp32']['macro_f1'])} | — |"]
    return "\n".join(L)


def block_latency(R: dict) -> str:
    lt = R["latency"]
    fp, i8 = lt["fp32"], lt["int8"]
    rr = lambda xs: ", ".join(f"{v:.3f}" for v in xs)
    L = ["| Варіант | Файл, МБ | p50, мс | p95, мс | p50 за раундами, мс |", "|---|---|---|---|---|",
         f"| FP32 | {f(fp['file_mb'], 2)} | {f(fp['p50_ms'], 3)} | {f(fp['p95_ms'], 3)} | {rr(fp['p50_rounds_ms'])} |",
         f"| INT8 | {f(i8['file_mb'], 2)} | {f(i8['p50_ms'], 3)} | {f(i8['p95_ms'], 3)} | {rr(i8['p50_rounds_ms'])} |", ""]
    L.append(f"Прискорення за p50: $\\mathrm{{p50}}_{{FP32}}/\\mathrm{{p50}}_{{INT8}} = {f(fp['p50_ms'], 3)}/{f(i8['p50_ms'], 3)} = "
             f"{f(lt['speedup_p50'], 2)}$; за p95: {f(lt['speedup_p95'], 2)}; розмір файлу: у {f(lt['size_ratio'], 2)} раза менший.\n")
    L.append(f"**Правило інтерпретації.** Відрізки $[\\min,\\max]$ значень p50 за раундами: FP32 [{f(fp['p50_rounds_min'], 3)}; {f(fp['p50_rounds_max'], 3)}], "
             f"INT8 [{f(i8['p50_rounds_min'], 3)}; {f(i8['p50_rounds_max'], 3)}] мс. "
             f"Відрізки {'не перетинаються' if lt['intervals_disjoint'] else 'перетинаються'} → зміна затримки "
             f"**{'виміряна' if lt['intervals_disjoint'] else 'не виміряна (різниця не перевищує розкид між раундами)'}**.\n")
    e = R["environment"]
    L.append(f"Умови: {e['cpu_model']}; {e['os']}; Python {e['python']}, PyTorch {e['torch']}, ONNX {e['onnx']}, "
             f"ONNX Runtime {e['onnxruntime']}; потоків 1 (intra і inter), розмір пакета 1; "
             f"по {lt['protocol']['rounds']} раунди × {lt['protocol']['measures_per_round']} вимірів "
             f"(+{lt['protocol']['warmup_per_round']} прогрівальних на варіант у кожному раунді). "
             "Усі 300 вимірів кожного варіанта - у `lab4_results.json`.")
    return "\n".join(L)


def block_conclusion(R: dict) -> str:
    lt, q = R["latency"], R["quality"]
    fp, i8 = lt["fp32"], lt["int8"]
    row = q["int8"]
    e = R["environment"]
    sp, sr = lt["speedup_p50"], lt["size_ratio"]
    hw = e["cpu_int8"]
    L = []
    L.append(f"1. **Ресурси.** Розмір файлу: {f(fp['file_mb'], 2)} → {f(i8['file_mb'], 2)} МБ, у {f(sr, 2)} раза менший. "
             f"p50: {f(fp['p50_ms'], 3)} → {f(i8['p50_ms'], 3)} мс (у {f(sp, 2)} раза "
             f"{'швидше' if sp > 1 else 'повільніше' if sp < 1 else 'без змін'}"
             f"{'' if sp >= 1 else ', тобто INT8 повільніша за FP32'}); "
             f"p95: {f(fp['p95_ms'], 3)} → {f(i8['p95_ms'], 3)} мс (у {f(lt['p95_ratio'], 2)} раза). "
             f"За правилом п. 5 зміна затримки {'**виміряна**' if lt['intervals_disjoint'] else '**не виміряна**'}: "
             f"відрізки p50 за раундами FP32 [{f(fp['p50_rounds_min'], 3)}; {f(fp['p50_rounds_max'], 3)}] і "
             f"INT8 [{f(i8['p50_rounds_min'], 3)}; {f(i8['p50_rounds_max'], 3)}] "
             f"{'не перетинаються' if lt['intervals_disjoint'] else 'перетинаються'}.")
    L.append(f"2. **Якість.** macro-F1 {f(q['fp32']['macro_f1'])} → {f(row['macro_f1'])}; "
             f"$\\Delta_{{acc}} = {sg(row['delta_acc'])} \\pm {f(row['se_delta_acc'])}$ ($b = {row['b']}$, $c = {row['c']}$, "
             f"$|b-c| = {abs(row['b'] - row['c'])}$ проти $2\\sqrt{{b+c}} = {f(row['threshold_2sqrt'], 2)}$): "
             f"зміна якості **{row['verdict']}**. Згода передбачень з FP32 - {f(row['agreement'])} "
             f"({row['n_disagree']} зображень із {q['n']} змінили клас).")
    if sp >= 0.9 * sr:
        cmp_ = f"близьке до зменшення байтів ваг (×{f(sr, 2)})"
    elif sp > 1.15:
        cmp_ = f"помітно менше за зменшення байтів ваг (×{f(sr, 2)})"
    elif sp >= 0.87:
        cmp_ = "практично відсутнє (≈ ×1)"
    else:
        cmp_ = "від'ємне: INT8 повільніша за FP32"
    if hw["known"] and hw["int8_dot_product"]:
        hwtxt = (f"Процесор має інструкції цілочисельного скалярного добутку ({', '.join(hw['int8_dot_product_flags'])}), "
                 "тож ядра INT8 можуть виконувати більше операцій за такт, ніж ядра FP32.")
    elif hw["known"]:
        hwtxt = ("Ознак інструкцій цілочисельного скалярного добутку (VNNI / dot-product) у процесора не виявлено, "
                 "тож INT8-ядра не мають суттєвої переваги за пропускною здатністю над FP32 (а накладні витрати "
                 "на квантизацію/деквантизацію активацій і проміжні перетворення залишаються).")
    else:
        hwtxt = "Наявність цілочисельних ядер для INT8 автоматично визначити не вдалося - перевірте за документацією процесора."
    L.append(f"3. **Пояснення прискорення.** Прискорення ×{f(sp, 2)} - {cmp_}. За моделлю даху час ≈ "
             "$\\max(T_{\\text{обчислення}}, T_{\\text{пам'ять}})$: чотириразове зменшення байтів ваг скорочує лише $T_{\\text{пам'ять}}$. "
             "Для згорткової ResNet-18 при $B = 1$ арифметична інтенсивність висока "
             "(≈ 1.9 GFLOP на ≈ 45 МБ ваг FP32, тобто ≈ 40 FLOP/Б), тож інференс обмежений обчисленнями, і виграш "
             "визначається співвідношенням пропускної здатності цілочисельних та FP32-ядер, а не лише обсягом байтів. " + hwtxt)
    good = row["within_noise"] and sp > 1 and lt["intervals_disjoint"]
    if good:
        suit = (f"INT8-модель **придатна** для цієї задачі на цьому ноутбуці: якість не відрізняється від шуму, "
                f"а затримка виміряно зменшилась у {f(sp, 2)} раза, файл - у {f(sr, 2)} раза.")
    elif row["within_noise"]:
        suit = ("INT8-модель **не дає вигоди** на цьому ноутбуці: якість не відрізняється від шуму, "
                "але виміряного виграшу в затримці немає " +
                ("(INT8 повільніша)." if sp < 1 else "(виграш не перевищує розкид між раундами)." if not lt["intervals_disjoint"] else "."))
        suit += f" Єдина вигода - розмір файлу (у {f(sr, 2)} раза менший), якщо він важливий."
    else:
        direction = "INT8 гірша за FP32" if row["b"] < row["c"] else "INT8 кращою за FP32"
        suit = ("INT8-модель **сумнівна** для цієї задачі: зміна якості виходить за межі шуму "
                f"({direction}: $b = {row['b']}$, $c = {row['c']}$); перед використанням потрібна додаткова перевірка.")
    L.append("4. **Придатність.** " + suit)
    L.append("\nВисновок стосується конкретного процесора " f"({e['cpu_model']}) та ONNX Runtime {e['onnxruntime']}.")
    return "\n".join(L)


def build_blocks(R: dict) -> dict[str, str]:
    return {
        "env": block_env(R),
        "checks": block_checks(R),
        "export": block_export(R),
        "quality": block_quality(R),
        "ranges": block_ranges(R),
        "per_tensor": block_per_tensor(R),
        "latency": block_latency(R),
        "conclusion": block_conclusion(R),
    }
