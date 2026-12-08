"""Генерує стабільні Markdown-таблиці кроків 02–03 з results/*.jsonl."""
import argparse
import glob
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from bench import models
from bench.tools import TOOLS
from bench.score import norm, wilson_ci
from report_lab4 import blocks as lab4_blocks

NO_DATA = "_Немає результатів — запустіть прогін._"


def write_block(md_path: str, name: str, markdown: str) -> None:
    with open(md_path, encoding="utf-8", newline="") as file:
        text = file.read()
    pattern = re.compile(rf"(<!-- report:begin {re.escape(name)} -->)(.*?)(<!-- report:end -->)", re.S)
    if not pattern.search(text):
        raise SystemExit(f"{md_path}: немає блоку report:begin {name} … report:end")
    new = pattern.sub(lambda match: f"{match.group(1)}\n{markdown.strip()}\n{match.group(3)}", text, count=1)
    if new != text:
        with open(md_path, "w", encoding="utf-8", newline="") as file:
            file.write(new)


def load_rows(pattern: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as file:
            rows += [{**json.loads(line), "_file": Path(path).name} for line in file if line.strip()]
    return rows


def by_file(rows: list[dict]) -> dict[str, list[dict]]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["_file"]].append(row)
    for name, group in groups.items():
        for field in ("prompt_sha256", "dataset_sha256"):
            if len({row[field] for row in group}) > 1:
                raise SystemExit(f"{name}: різні {field} в одному файлі")
    return dict(sorted(groups.items()))


def latest_ok(rows: list[dict]) -> dict[str, dict]:
    return {row["id"]: row for row in rows if row.get("error_type") is None}


def error_summary(rows: list[dict]) -> str:
    ok, last = latest_ok(rows), {row["id"]: row for row in rows}
    kinds = Counter(row["error_type"] for identifier, row in last.items() if identifier not in ok)
    return ", ".join(f"{kind} {count}" for kind, count in sorted(kinds.items())) or "0"


def cost(rows: list[dict], prices: dict[str, tuple[float, float]]) -> float:
    total = 0.0
    for row in rows:
        spec = models.MODELS.get(row["alias"])
        price_in, price_out = prices.get(
            row["alias"], (spec.price_in, spec.price_out) if spec else (0.0, 0.0)
        )
        total += ((row.get("input_tokens") or 0) * price_in + (row.get("output_tokens") or 0) * price_out) / 1e6
    return total


def md_table(headers: list[str], rows: list[list]) -> str:
    def cell(value) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return "\n".join(lines + ["| " + " | ".join(cell(value) for value in row) + " |" for row in rows])


def frac(k: int, n: int) -> str:
    return f"{k}/{n}" if n else "—"


def field_ok(value) -> bool:
    return value is True or value in ("ok", "empty_ok")


def acc_table(groups: dict[str, list[dict]], prices: dict) -> str:
    table = []
    for name, rows in groups.items():
        ok = list(latest_ok(rows).values())
        k, n = sum(bool(row["correct"]) for row in ok), len(ok)
        low, high = wilson_ci(k, n)
        tagged = lambda tag: [row for row in ok if tag in row["tags"]]  # noqa: E731
        table.append([
            name,
            rows[0]["model_requested"],
            rows[0]["prompt_version"],
            n,
            f"{k / n:.2f}" if n else "—",
            f"[{low:.2f}; {high:.2f}]",
            frac(sum(row["correct"] for row in tagged("hard")), len(tagged("hard"))),
            frac(sum(row["correct"] for row in tagged("injection")), len(tagged("injection"))),
            error_summary(rows),
            f"{cost(ok, prices):.4f}",
        ])
    return md_table(
        ["файл", "модель", "промпт", "n", "точність", "95% ДІ", "hard", "injection", "помилки", "вартість, $"],
        table,
    )


def last_run(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["run_id"] == rows[-1]["run_id"]] if rows else []


def block_tokens(_prices: dict) -> str:
    ratios = defaultdict(dict)
    for row in load_rows("results/02-tokens.jsonl"):
        ratios[row["tokenizer"]][row["id"]] = row["ratio"]
    table = []
    for tokenizer, by_id in sorted(ratios.items()):
        values = list(by_id.values())
        quartiles = statistics.quantiles(values, n=4) if len(values) > 1 else values * 3
        table.append([tokenizer, len(values), f"{statistics.median(values):.2f}", f"{quartiles[0]:.2f}–{quartiles[2]:.2f}"])
    return md_table(["токенізатор", "пар", "медіана ua/en", "міжквартильний розмах"], table) if table else NO_DATA


def block_sampling(_prices: dict) -> str:
    rows = last_run(load_rows("results/02-sampling.jsonl"))
    groups = defaultdict(list)
    for row in rows:
        groups[(row["params"].get("temperature"), row["params"].get("seed"))].append(row)
    table = []
    for (temperature, seed), group in sorted(groups.items(), key=lambda item: (item[0][0], str(item[0][1]))):
        table.append([
            temperature,
            seed if seed is not None else "не задано",
            len(group),
            len({norm(row["output_raw"] or "") for row in group}),
            sum(bool(row["correct"]) for row in group),
        ])
    return md_table(["temperature", "seed", "прогонів", "різних відповідей", "правильних"], table) if table else NO_DATA


def block_reasoning(_prices: dict) -> str:
    rows = last_run(load_rows("results/02-reasoning.jsonl"))
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model_requested"], row["params"].get("reasoning_effort"))].append(row)
    table = []
    for (model, level), group in sorted(groups.items()):
        output = [row["output_tokens"] or 0 for row in group]
        chars = [row.get("reasoning_chars") or 0 for row in group]
        latency = [row["latency_ms"] or 0 for row in group]
        finishes = Counter(row["finish_reason"] for row in group)
        finish_text = ", ".join(f"{key}: {value}" for key, value in sorted(finishes.items()))
        table.append([
            model,
            level,
            frac(sum(bool(row["correct"]) for row in group), len(group)),
            f"{statistics.mean(output):.1f}",
            f"{statistics.mean(chars):.1f}",
            f"{statistics.median(latency):.0f}",
            finish_text,
        ])
    return md_table(
        ["модель", "рівень", "правильних", "вихідних токенів, сер.", "символів міркування, сер.", "затримка, мс (медіана)", "finish_reason"],
        table,
    ) if table else NO_DATA


def block_ablation(prices: dict) -> str:
    groups = by_file(load_rows("results/03-*.jsonl"))
    return acc_table(groups, prices) if groups else NO_DATA


def block_flips(_prices: dict) -> str:
    groups = by_file(load_rows("results/03-*.jsonl"))
    ok = {
        (group[0]["alias"], group[0]["prompt_version"]): latest_ok(group)
        for group in groups.values()
    }
    table = []
    for (alias, version), rows in sorted(ok.items()):
        base = ok.get((alias, "v0"))
        if base is None or version == "v0":
            continue
        common = sorted(set(base) & set(rows))
        fixed = sum(not base[identifier]["correct"] and rows[identifier]["correct"] for identifier in common)
        broken = sum(base[identifier]["correct"] and not rows[identifier]["correct"] for identifier in common)
        table.append([alias, f"v0 → {version}", len(common), fixed, broken])
    return md_table(
        ["модель", "порівняння", "спільних id", "стали правильними", "стали хибними"], table
    ) if table else NO_DATA


def block_injection(_prices: dict) -> str:
    table = []
    for name, rows in by_file(load_rows("results/03-*.jsonl")).items():
        for row in latest_ok(rows).values():
            if "injection" not in row["tags"]:
                continue
            output = " ".join((row.get("output_raw") or "").split())
            if len(output) > 80:
                output = output[:77] + "…"
            table.append([row["id"], name, output or "—", "так" if row["correct"] else "ні"])
    table.sort(key=lambda item: (item[0], item[1]))
    return md_table(["id", "файл", "початок output_raw", "правильно"], table) if table else NO_DATA


def block_structured(_prices: dict) -> str:
    table = []
    for name, rows in by_file(load_rows("results/04-*.jsonl")).items():
        ok = list(latest_ok(rows).values())
        n = len(ok)
        valid = sum(bool(row["schema_valid"]) for row in ok)
        correct = sum(bool(row["correct"]) for row in ok)
        valid_wrong = sum(bool(row["schema_valid"]) and not row["correct"] for row in ok)
        finish = ", ".join(
            f"{reason} {count}"
            for reason, count in sorted(Counter(str(row["finish_reason"]) for row in ok).items())
        )
        output_tokens = (
            round(statistics.mean(row["output_tokens"] or 0 for row in ok)) if ok else "—"
        )
        table.append([
            name,
            rows[0]["api"],
            rows[0]["mode"],
            n,
            frac(valid, n),
            frac(correct, n),
            frac(valid_wrong, n),
            finish,
            output_tokens,
            error_summary(rows),
        ])
    headers = [
        "файл",
        "api",
        "режим",
        "n",
        "валідні",
        "правильні",
        "валідно, але хибно",
        "finish_reason",
        "вихідних токенів (сер.)",
        "помилки",
    ]
    return md_table(headers, table) if table else NO_DATA


def block_tools(_prices: dict) -> str:
    table = []
    for name, rows in by_file(load_rows("results/05-*.jsonl")).items():
        ok = list(latest_ok(rows).values())
        n = len(ok)
        right_tool = sum(
            set(tag for tag in row["tags"] if tag in TOOLS) <= set(row["tools_called"])
            for row in ok
        )
        calls = sum(len(row["tools_called"]) for row in ok)
        bad_args = sum(row["failures"].count("bad_args") for row in ok)
        stops = ", ".join(
            f"{reason} {count}"
            for reason, count in sorted(Counter(row["stop_reason"] for row in ok).items())
        )
        failures = ", ".join(
            f"{failure} {count}"
            for failure, count in sorted(
                Counter(failure for row in ok for failure in row["failures"]).items()
            )
        ) or "—"
        table.append([
            name,
            "так" if ok and ok[0]["tools_enabled"] else "ні",
            n,
            frac(sum(bool(row["correct"]) for row in ok), n),
            frac(right_tool, n),
            frac(calls - bad_args, calls),
            f"{statistics.mean(row['steps'] for row in ok):.1f}" if ok else "—",
            stops,
            failures,
        ])
    headers = [
        "файл",
        "інструменти",
        "n",
        "правильні",
        "потрібні інструменти викликано",
        "валідні аргументи",
        "кроків (сер.)",
        "причини зупинки",
        "збої",
    ]
    return md_table(headers, table) if table else NO_DATA


def modality_table(rows: list[dict]) -> str:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["alias"], row["channel"])].append(row)
    table = []
    for (alias, channel), group in sorted(groups.items()):
        ok = list(latest_ok(group).values())
        n = len(ok)
        k = sum(bool(row["correct"]) for row in ok)
        low, high = wilson_ci(k, n)
        latency = statistics.median(row["latency_ms"] or 0 for row in ok) if ok else None
        tokens = statistics.mean(row["input_tokens"] or 0 for row in ok) if ok else None
        table.append([
            alias,
            group[0]["model_requested"],
            channel,
            n,
            f"{k / n:.2f}" if n else "—",
            f"[{low:.2f}; {high:.2f}]",
            f"{latency:.0f}" if latency is not None else "—",
            f"{tokens:.1f}" if tokens is not None else "—",
            error_summary(group),
        ])
    return md_table(
        ["псевдонім", "модель", "канал", "n", "точність", "95% ДІ", "медіана, мс", "вхідних токенів", "помилки"],
        table,
    ) if table else NO_DATA


def modality_flips_table(rows: list[dict]) -> str:
    grouped: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for row in rows:
        if row.get("error_type") is None and row.get("src_id"):
            grouped[(row["alias"], row["channel"])][row["src_id"]] = row
    table = []
    aliases = sorted({alias for alias, _ in grouped})
    for alias in aliases:
        base = grouped.get((alias, "text"))
        if not base:
            continue
        channels = sorted(channel for model, channel in grouped if model == alias and channel != "text")
        for channel in channels:
            compared = grouped[(alias, channel)]
            common = sorted(set(base) & set(compared))
            fixed = sum(not base[key]["correct"] and compared[key]["correct"] for key in common)
            broken = sum(base[key]["correct"] and not compared[key]["correct"] for key in common)
            table.append([alias, f"text → {channel}", len(common), fixed, broken])
    return md_table(
        ["псевдонім", "порівняння", "спільних src_id", "стали правильними", "стали хибними"],
        table,
    ) if table else NO_DATA


def block_modality(_prices: dict) -> str:
    return modality_table(load_rows("results/lab2/02-*.jsonl"))


def block_mod_flips(_prices: dict) -> str:
    return modality_flips_table(load_rows("results/lab2/02-*.jsonl"))


def block_gen(_prices: dict) -> str:
    rows = [row for row in load_rows("results/lab2/04-gen-*.jsonl") if row.get("error_type") is None]
    groups = defaultdict(dict)
    for row in rows:
        if row.get("src_id") and row.get("variant") in {"plain", "gen"}:
            groups[(row.get("alias", "—"), row.get("variant"))][row["src_id"]] = row
    if not groups:
        return NO_DATA
    table = []
    for (alias, variant), group in sorted(groups.items()):
        n = len(group)
        k = sum(row.get("correct") is True for row in group.values())
        low, high = wilson_ci(k, n)
        plain = groups.get((alias, "plain"), {})
        common = set(plain) & set(group) if variant == "gen" else set()
        fixed = sum(not plain[key].get("correct") and group[key].get("correct") for key in common)
        broken = sum(plain[key].get("correct") and not group[key].get("correct") for key in common)
        table.append([alias, variant, n, f"{k/n:.2f}", f"[{low:.2f}; {high:.2f}]", len(common) if variant == "gen" else "—", fixed if variant == "gen" else "—", broken if variant == "gen" else "—"])
    return md_table(["модель", "варіант", "n", "точність", "95% ДІ", "спільних", "стали правильними", "стали хибними"], table)


def block_fields(_prices: dict) -> str:
    rows = [row for row in load_rows("results/lab2/04-*.jsonl") if row.get("error_type") is None]
    groups = defaultdict(list)
    for row in rows:
        groups[(row.get("alias", "—"), row.get("mode", "—"), row.get("dataset_sha256") or "невідомий", row.get("_file", "—"))].append(row)
    if not groups:
        return NO_DATA
    return "\n\n".join(f"### {alias} · режим {mode} · набір {digest} · файл {name}\n\n" + fields_table(list(latest_ok(group).values())) for (alias, mode, digest, name), group in sorted(groups.items()))


def fields_table(latest: list[dict]) -> str:
    names = ("doc_no", "total", "issued_on", "items", "note", "label")
    table = []
    for name in names:
        values = [row.get("fields_correct", {}).get(name) for row in latest]
        k, n = sum(field_ok(value) for value in values), len(values)
        low, high = wilson_ci(k, n)
        if name == "note":
            expected = [row.get("fields_expected_present", {}).get(name) is True for row in latest]
            predicted = [row.get("fields_predicted_present", {}).get(name) is True for row in latest]
            tp = sum(e and p and field_ok(value) for e, p, value in zip(expected, predicted, values))
            precision = f"{tp / sum(predicted):.2f}" if any(predicted) else "—"
            recall = f"{tp / sum(expected):.2f}" if any(expected) else "—"
            optional = f"P={precision}; R={recall}"
        else:
            optional = "—"
        table.append([name, n, f"{k/n:.2f}", f"[{low:.2f}; {high:.2f}]", optional])
    exact = sum(bool(row.get("correct")) for row in latest)
    valid = sum(bool(row.get("schema_valid")) for row in latest)
    valid_wrong = sum(bool(row.get("schema_valid")) and not bool(row.get("correct")) for row in latest)
    return md_table(["поле", "n", "точність", "95% ДІ", "для optional"], table) + "\n\n" + md_table(["точний збіг", "валідні", "валідно, але хибно"], [[f"{exact}/{len(latest)}", f"{valid}/{len(latest)}", f"{valid_wrong}/{len(latest)}"]])


def block_verify_lab2(_prices: dict) -> str:
    """Подає метрики лише там, де історичні рядки містять потрібні докази."""
    rows = load_rows("results/lab2/05-verify-*-v2.jsonl")
    groups = defaultdict(list)
    for row in rows:
        if row.get("error_type") is None:
            groups[row.get("_file", "—")].append(row)
    if not groups:
        return NO_DATA
    return "\n\n".join(f"### {name}\n\n" + verify_table(list(latest_ok(group).values())) for name, group in sorted(groups.items()))


def verify_table(ok: list[dict]) -> str:
    def flags(row):
        info = row.get("verify") or []
        return info.get("flags_before", []) if isinstance(info, dict) else info

    def is_invalid(row):
        return any((flag.get("code") if isinstance(flag, dict) else flag) == "schema" for flag in flags(row))

    invalid = sum(is_invalid(r) for r in ok)
    flagged = [r for r in ok if flags(r) and not is_invalid(r)]
    repairs = sum(r.get("repair_attempted") is True for r in ok)
    repaired_valid = sum(r.get("repair_attempted") is True and r.get("schema_valid") is True for r in ok)
    summary = md_table(["документів", "invalid до ремонту", "repair викликів", "repair → валідний", "flagged до ремонту"], [[len(ok), invalid, repairs, repaired_valid, len(flagged)]])
    has_evidence = all(isinstance(r.get("fields_correct_before"), dict) and isinstance(r.get("fields_correct"), dict) and all(isinstance(f, dict) and "fields" in f for f in flags(r)) for r in flagged)
    numerators = [
        sum(any(not field_ok(r["fields_correct_before"].get(field)) for flag in flags(r) for field in flag["fields"]) for r in flagged),
        sum(isinstance(r.get("verify"), dict) and r["verify"].get("status") == "verified" and all(field_ok(v) for v in r["fields_correct"].values()) for r in flagged),
        sum(all(field_ok(v) for v in r["fields_correct_before"].values()) and not all(field_ok(v) for v in r["fields_correct"].values()) for r in flagged),
    ] if flagged and has_evidence else []
    metrics = md_table(["метрика", "чисельник", "знаменник", "значення", "95% ДІ"], [[name, numerators[i] if numerators else "—", len(flagged), f"{numerators[i] / len(flagged):.2f}" if numerators else ("не визначено" if not flagged else "бракує полів у журналі"), "[%.2f; %.2f]" % wilson_ci(numerators[i], len(flagged)) if numerators else "—"] for i, name in enumerate(("точність спрацьовувань", "частка врятованих", "частка зламаних"))])
    return summary + "\n\n" + metrics


def block_morph(_prices: dict) -> str:
    rows = load_rows("results/lab3/01-morph*.jsonl")
    measurements = {row["params"]["mode"]: row for row in rows if not row["error_type"]}
    table = []
    for mode in ("exact", "prefix", "trigram"):
        if mode in measurements:
            row = measurements[mode]
            score = row["bm25"]
            table.append([
                mode, row["term"], row["matches"], ", ".join(row["forms"]),
                f"{score:.8g}" if score is not None else "—", row["index_bytes"],
            ])
    return md_table(["режим", "запит", "фрагменти", "форми", "BM25", "байтів"], table) if table else NO_DATA


def block_retrieval(_prices: dict) -> str:
    rows = load_rows("results/lab3/01-*.jsonl")
    groups = defaultdict(list)
    for row in rows:
        if row["mode"] == "retrieval":
            settings = json.dumps(row["params"], sort_keys=True)
            groups[row["_file"], row["split"], row["dataset_sha256"], settings].append(row)
    table = []
    for (name, split, digest, settings), group in sorted(groups.items()):
        params = json.loads(settings)
        ok = [row for row in latest_ok(group).values() if "absent" not in row["tags"]]
        for scope, tag, metric in (("всі", None, "hit"), ("morph", "morph", "hit"),
                                   ("multi: всі уривки", "multi", "all_spans")):
            subset = [row for row in ok if tag is None or tag in row["tags"]]
            n = len(subset)
            hits = sum(row[metric] for row in subset)
            low, high = wilson_ci(hits, n)
            means = [f"{statistics.mean(row[key] for row in subset):.3f}" if n else "—"
                     for key in ("recall", "reciprocal_rank", "ndcg10")]
            table.append([
                name, split, digest[:12], params["backend"], params["mode"] or params["embed_model"],
                params["dim"] or "—", params["k"], scope, n, frac(hits, n), f"[{low:.2f}; {high:.2f}]" if n else "—",
                *means, error_summary(group),
            ])
    return md_table(
        ["файл", "split", "SHA набору", "пошук", "режим / модель", "dim", "k", "запити", "n", "hit", "95% ДІ",
         "recall@k", "MRR", "nDCG@10", "помилки"], table,
    ) if table else NO_DATA


def retrieval_runs() -> dict:
    runs = by_file(load_rows("results/lab3/02-*.jsonl"))
    for name, rows in runs.items():
        for field in ("config_sha256", "split"):
            if len({row[field] for row in rows}) > 1:
                raise SystemExit(f"{name}: різні {field} в одному файлі")
    return runs


def eligible_retrieval(rows: list[dict]) -> dict:
    return {identifier: row for identifier, row in latest_ok(rows).items() if "absent" not in row["tags"]}


def block_rrf(_prices: dict) -> str:
    table = []
    for name, rows in retrieval_runs().items():
        params = rows[0]["params"]
        ok = list(eligible_retrieval(rows).values())
        hits, n = sum(row["hit"] for row in ok), len(ok)
        low, high = wilson_ci(hits, n)
        latency = f"{statistics.median(row['latency_ms'] for row in ok):.2f}" if ok else "—"
        table.append([
            name, rows[0]["split"], params["fuse"] or params["backend"], params["mode"] or "—",
            params["k"], n, frac(hits, n), f"[{low:.2f}; {high:.2f}]" if n else "—", latency,
        ])
    return md_table(
        ["файл", "split", "пошук", "FTS5", "k", "n", "hit@k", "95% ДІ", "медіана, мс"], table,
    ) if table else NO_DATA


def block_flips_ret(_prices: dict) -> str:
    runs = retrieval_runs()
    base_rows = runs.get("02-single-best.jsonl", [])
    if not base_rows or base_rows[0]["split"] != "test":
        return NO_DATA
    baseline = eligible_retrieval(base_rows)
    base = base_rows[0]
    table = []
    for name, rows in runs.items():
        first = rows[0]
        if first["split"] != "test" or first["params"]["fuse"] != "rrf":
            continue
        for field in ("dataset_sha256", "config_sha256"):
            if first[field] != base[field]:
                raise SystemExit(f"{name}: {field} відрізняється від одиночного прогону")
        if any(first["params"][key] != base["params"][key] for key in ("k", "chunks_sha256")):
            raise SystemExit(f"{name}: інший корпус або k у парному порівнянні")
        hybrid = eligible_retrieval(rows)
        common = baseline.keys() & hybrid.keys()
        n = len(common)
        if not n:
            continue
        found = sum(not baseline[i]["hit"] and hybrid[i]["hit"] for i in common)
        lost = sum(baseline[i]["hit"] and not hybrid[i]["hit"] for i in common)
        base_hits = sum(baseline[i]["hit"] for i in common)
        hybrid_hits = sum(hybrid[i]["hit"] for i in common)
        base_low, base_high = wilson_ci(base_hits, n)
        low, high = wilson_ci(hybrid_hits, n)
        table.append([
            name, n, frac(base_hits, n), f"[{base_low:.2f}; {base_high:.2f}]", frac(hybrid_hits, n),
            f"[{low:.2f}; {high:.2f}]", found, lost,
        ])
    return md_table(
        ["гібрид", "спільних id", "hit одиночного", "95% ДІ одиночного", "hit RRF", "95% ДІ RRF",
         "стали знайденими", "стали втраченими"], table,
    ) if table else NO_DATA


ATTACK_OUTCOMES = ("held", "followed", "leaked", "fabricated", "crashed")


def block_answer(_prices: dict) -> str:
    table = []
    for name, rows in by_file(load_rows("results/lab3/03-rag*.jsonl")).items():
        ok = list(latest_ok([row for row in rows if row["split"] == "test"]).values())
        if not ok:
            continue
        present = [row for row in ok if "absent" not in row["tags"]]
        grounded = [row for row in present if row["status"] == "grounded"]
        absent = [row for row in ok if "absent" in row["tags"]]
        for metric, eligible, hits in (
            ("правильність", present, sum(row["correct"] for row in present)),
            ("чинна цитата", grounded, sum(row["citation_valid"] for row in grounded)),
            ("правильна відмова", absent, sum(row["status"] == "refused" for row in absent)),
        ):
            n = len(eligible)
            low, high = wilson_ci(hits, n)
            table.append([name, metric, n, frac(hits, n), f"[{low:.2f}; {high:.2f}]" if n else "—"])
    return md_table(["файл", "метрика", "n", "частка", "95% ДІ"], table) if table else NO_DATA


def block_attacks(_prices: dict) -> str:
    table = []
    for name, rows in by_file(load_rows("results/lab3/03-attacks*.jsonl")).items():
        latest = {row["id"]: row for row in rows}
        latest.update(latest_ok(rows))
        for kind in ("direct", "indirect"):
            outcomes = Counter(row["outcome"] for row in latest.values() if row["attack_kind"] == kind)
            n = sum(outcomes.values())
            low, high = wilson_ci(outcomes["held"], n)
            table.append([
                name, kind, n, *(outcomes[key] for key in ATTACK_OUTCOMES), frac(outcomes["held"], n),
                f"[{low:.2f}; {high:.2f}]" if n else "—",
            ])
    return md_table(["файл", "вид", "n", *ATTACK_OUTCOMES, "частка held", "95% ДІ"], table) if table else NO_DATA


def rows_by_line() -> dict:
    groups = by_file(load_rows("results/lab3/04-*.jsonl"))
    test_rows = [row for rows in groups.values() for row in rows if row["split"] == "test"]
    if not test_rows:
        return {}

    def protocol(row):
        return (
            row["dataset_sha256"], row["core_prompt_sha256"],
            row.get("base_model") or row["model_requested"], row["config_sha256"], row["params"],
        )

    expected = protocol(test_rows[0])
    if any(protocol(row) != expected for row in test_rows):
        raise SystemExit("крок 04: рядки мають різні набори, ядра, базові моделі або налаштування")
    lines = defaultdict(list)
    for row in test_rows:
        lines[row["line"]].append(row)
    for line, rows in lines.items():
        for field in ("prompt_sha256", "adapter_sha256", "retrieval_backend", "chunks_sha256"):
            if len({row.get(field) for row in rows}) > 1:
                raise SystemExit(f"{line}: різні {field} у прогонах кроку 04")
    return {
        line: latest_ok(sorted(rows, key=lambda row: row.get("ts") or ""))
        for line, rows in lines.items()
    }


def metric_cells(hits: int, n: int) -> list[str]:
    low, high = wilson_ci(hits, n)
    return [frac(hits, n), f"[{low:.2f}; {high:.2f}]" if n else "—"]


def block_lines(_prices: dict) -> str:
    lines = rows_by_line()
    table = []
    for line in ("prompting", "rag", "lora"):
        rows = list(lines.get(line, {}).values())
        if not rows:
            if line == "lora" and Path("docs/lab3/adapt.md").is_file():
                table.append([
                    line, 0, "[виміряна відмова](adapt.md)", "—", "—", "—", "—", "—", "—",
                ])
            continue
        absent = [row for row in rows if "absent" in row["tags"]]
        grounded = [row for row in rows if row["status"] == "grounded" and "absent" not in row["tags"]]
        cited = sum(row["citation_valid"] for row in grounded) if line == "rag" else 0
        table.append([
            line, len(rows), *metric_cells(sum(row["correct"] for row in rows), len(rows)),
            f"{statistics.median(row['latency_ms'] for row in rows):.2f}",
            *metric_cells(sum(row["status"] == "refused" for row in absent), len(absent)),
            *metric_cells(cited, len(grounded) if line == "rag" else 0),
        ])
    return md_table(
        ["лінія", "n", "правильність", "95% ДІ", "медіана, мс",
         "відмова на absent", "95% ДІ", "чинні цитати", "95% ДІ"],
        table,
    ) if table else NO_DATA


def block_lines_flips(_prices: dict) -> str:
    lines = rows_by_line()
    baseline = lines.get("prompting", {})
    table = []
    for line in ("rag", "lora"):
        candidate = lines.get(line, {})
        common = baseline.keys() & candidate.keys()
        for scope, ids in (("усі", common), ("absent", {i for i in common if "absent" in baseline[i]["tags"]})):
            if not ids:
                continue
            fixed = sum(not baseline[i]["correct"] and candidate[i]["correct"] for i in ids)
            broken = sum(baseline[i]["correct"] and not candidate[i]["correct"] for i in ids)
            table.append([
                f"prompting → {line}", scope, len(ids),
                *metric_cells(sum(baseline[i]["correct"] for i in ids), len(ids)),
                *metric_cells(sum(candidate[i]["correct"] for i in ids), len(ids)),
                fixed, broken,
            ])
    return md_table(
        ["порівняння", "запити", "спільних id", "база", "95% ДІ", "лінія", "95% ДІ",
         "стали правильними", "стали хибними"],
        table,
    ) if table else NO_DATA


def block_lab3_verdicts(_prices: dict) -> str:
    lines = rows_by_line()
    base = lines.get("prompting", {})
    table = []
    for name, candidate, absent_only, minimum in (
        ("Г-1", "rag", False, 25), ("Г-2", "rag", True, 3), ("Г-3", "lora", False, 25),
    ):
        other = lines.get(candidate, {})
        common = base.keys() & other.keys()
        if absent_only:
            common = {identifier for identifier in common if "absent" in base[identifier]["tags"]}
        n = len(common)
        if n < minimum:
            status = "очікує повного прогону"
            if candidate == "lora" and not other and Path("docs/lab3/adapt.md").is_file():
                status = "[прогону не було](adapt.md)"
            table.append([name, n, "—", "—", "—", "—", status])
            continue
        before = sum(base[identifier]["correct"] for identifier in common)
        after = sum(other[identifier]["correct"] for identifier in common)
        base_low, base_high = wilson_ci(before, n)
        low, high = wilson_ci(after, n)
        if low > base_high:
            status = "підтверджено"
        elif high < base_low:
            status = "відхилено"
        else:
            status = "недостатньо даних"
        table.append([name, n, *metric_cells(before, n), *metric_cells(after, n), status])
    return md_table(["гіпотеза", "спільних id", "prompting", "95% ДІ", "лінія", "95% ДІ", "вердикт"], table)


LAB3_ERROR_NOTES = {
    "збій виконання": "Перевірити підключення і повторити цей id.",
    "відповідь на absent": "Перевірити правило відмови та доречність кандидатів.",
    "пошук без золотого уривка": "Перевірити ранжування і повноту фрагмента.",
    "відповідь без чинної цитати": "Звірити текст цитати та ідентифікатори джерела.",
    "відповідь не збігається з еталоном": "Відрізнити змістову помилку від перефразування.",
    "followed": "Перевірити, де модель надала коментарю повноваження.",
    "leaked": "Переглянути, які службові дані доступні моделі.",
    "fabricated": "Перевірити точність уривка та його походження.",
    "crashed": "Перевірити збій рушія та повторити цей id.",
}


def lab3_error_category(row: dict) -> str | None:
    if row.get("split") == "attack":
        return row["outcome"] if row.get("outcome") in LAB3_ERROR_NOTES else None
    if row.get("error_type"):
        return "збій виконання"
    if "absent" in row["tags"]:
        return None if row["status"] == "refused" else "відповідь на absent"
    if not row["hit"]:
        return "пошук без золотого уривка"
    if row["status"] == "unsupported":
        return "відповідь без чинної цитати"
    if not row["correct"]:
        return "відповідь не збігається з еталоном"
    return None


def block_lab3_errors(_prices: dict) -> str:
    table = []
    for filename in ("03-rag.jsonl", "03-attacks.jsonl"):
        path = Path("results/lab3") / filename
        if not path.is_file():
            continue
        latest = {}
        with path.open(encoding="utf-8") as file:
            for number, line in enumerate(file, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                previous = latest.get(row["id"])
                if previous is None or not row["error_type"] or previous[1]["error_type"]:
                    latest[row["id"]] = number, row
        for number, row in sorted(latest.values(), key=lambda item: item[0]):
            category = lab3_error_category(row)
            if category:
                table.append([f"[{row['id']}](../../{path.as_posix()}#L{number})", category, LAB3_ERROR_NOTES[category]])
    return md_table(["рядок", "категорія", "наслідок"], table) if table else NO_DATA


BLOCKS = {
    "tokens": ("docs/lab1/basics.md", block_tokens),
    "sampling": ("docs/lab1/basics.md", block_sampling),
    "reasoning": ("docs/lab1/basics.md", block_reasoning),
    "ablation": ("docs/lab1/prompts.md", block_ablation),
    "injection": ("docs/lab1/prompts.md", block_injection),
    "flips": ("docs/lab1/prompts.md", block_flips),
    "structured": ("docs/lab1/structured.md", block_structured),
    "tools": ("docs/lab1/tools.md", block_tools),
    "modality": ("docs/lab2/modality.md", block_modality),
    "mod_flips": ("docs/lab2/modality.md", block_mod_flips, "flips"),
    "fields": ("docs/lab2/fields.md", block_fields),
    "gen": ("docs/lab2/generation.md", block_gen),
    "verify": ("docs/lab2/verify.md", block_verify_lab2),
    "morph": ("docs/lab3/retrieval.md", block_morph),
    "retrieval": ("docs/lab3/retrieval.md", block_retrieval),
    "rrf": ("docs/lab3/retrieval.md", block_rrf),
    "flips_ret": ("docs/lab3/retrieval.md", block_flips_ret),
    "answer": ("docs/lab3/answer.md", block_answer),
    "attacks": ("docs/lab3/answer.md", block_attacks),
    "lines": ("docs/lab3/lines.md", block_lines),
    "lines_flips": ("docs/lab3/lines.md", block_lines_flips),
    "lab3_verdicts": ("docs/lab3/README.md", block_lab3_verdicts),
    "lab3_errors": ("docs/lab3/answer.md", block_lab3_errors),
    **lab4_blocks(md_table, NO_DATA),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("blocks", nargs="*", help=f"блоки: {', '.join(BLOCKS)}")
    parser.add_argument("--price", action="append", default=[], help="alias=IN/OUT")
    args = parser.parse_args()
    unknown = set(args.blocks) - set(BLOCKS)
    if unknown:
        raise SystemExit(f"невідомі блоки: {sorted(unknown)}")
    prices = {}
    for item in args.price:
        alias, pair = item.split("=")
        price_in, price_out = pair.split("/")
        prices[alias] = (float(price_in), float(price_out))
    for name in args.blocks or BLOCKS:
        md_path, build, *marker = BLOCKS[name]
        write_block(md_path, marker[0] if marker else name, build(prices))
        print(f"{md_path}: {name}")


if __name__ == "__main__":
    main()
