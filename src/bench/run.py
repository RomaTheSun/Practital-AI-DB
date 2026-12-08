"""Прогін набору через модель: uv run python -m bench.run --prompt prompts/v1.md --model local."""
import argparse
import os
import random
import time
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError

from bench import agent_loop, clients, data, media, models, prompts, schema, score, service
from bench.fields import field_codes
from bench.schema_fields import DocFields

RETRYABLE = {"rate_limit", "server", "timeout"}


def error_type(exc: Exception) -> str:
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if code == 429:
        return "rate_limit"
    if isinstance(code, int) and code >= 500:
        return "server"
    if "timeout" in type(exc).__name__.lower():
        return "timeout"
    return "schema" if code == 400 and "schema" in str(exc).lower() else "other"


def with_retries(call, attempts: int = 5):
    """Повторює 429/5xx/timeout; повертає (результат, помилка)."""
    for index in range(1, attempts + 1):
        try:
            return call(), None
        except Exception as exc:  # noqa: BLE001
            kind = error_type(exc)
            detail = str(exc).lower()
            daily_quota = kind == "rate_limit" and (
                "per day limit exceeded" in detail or "daily" in detail
            )
            if kind not in RETRYABLE or index == attempts or daily_quota:
                message = f"{type(exc).__name__}: {exc}"[:500]
                for name, value in os.environ.items():
                    if name.endswith("_API_KEY") and value:
                        message = message.replace(value, "***")
                return None, (kind, message, daily_quota)
            time.sleep(min(60, 2**index) + random.uniform(0, 1))


def evaluate(
    example: data.Example, turn: clients.Turn, mode: str | None
) -> tuple[object, bool | None, bool]:
    """Повертає (parsed, schema_valid, correct) для кроків 03–04."""
    response_schema = DocFields if example.fields is not None else schema.StorageLabel
    if mode == "B":
        parsed = turn.parsed.model_dump(mode="json") if turn.parsed else None
        valid = turn.schema_valid
    elif mode == "A":
        try:
            parsed = response_schema.model_validate_json(
                score.clean(turn.text or "")
            ).model_dump(mode="json")
            valid = True
        except ValidationError:
            parsed, valid = None, False
    else:
        parsed, valid = score.parse_output(turn.text or ""), None
    correct = all(value in {"ok", "empty_ok"} for value in field_codes(example.fields, parsed).values()) if example.fields is not None else (parsed is not None and score.is_correct(example.expected, parsed))
    return parsed, valid, correct


def fill_turn(row: dict, example: data.Example, turn: clients.Turn, mode: str | None) -> None:
    parsed, valid, correct = evaluate(example, turn, mode)
    usage = turn.usage
    row.update(
        model_reported=turn.model_reported,
        output_raw=turn.text,
        parsed=parsed,
        schema_valid=valid,
        correct=correct,
        finish_reason=turn.finish_reason,
        input_tokens=usage.input,
        output_tokens=usage.output,
        reasoning_tokens=usage.reasoning,
        cached_tokens=usage.cached,
        latency_ms=turn.latency_ms,
        fields_correct=field_codes(example.fields, parsed) if example.fields is not None else None,
        fields_expected_present={key: value is not None for key, value in example.fields.items()} if example.fields is not None else None,
        fields_predicted_present={key: value is not None for key, value in (parsed or {}).items()} if example.fields is not None else None,
    )


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Прогін набору через модель")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--model", required=True, help="псевдонім з models.py")
    parser.add_argument("--data", default="data/golden.jsonl")
    parser.add_argument("--split")
    parser.add_argument("--tag")
    parser.add_argument("--ids", help="id через кому")
    parser.add_argument("--ids-file", help="файл з id, по одному в рядку")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--channel", choices=("text", "clean", "scan"))
    parser.add_argument("--mode", choices=["A", "B"], help="зарезервовано для кроку 04")
    parser.add_argument("--tools", help="зарезервовано для кроку 05")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--out")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-rpm", type=float)
    parser.add_argument(
        "--retry-attempts",
        type=int,
        default=5,
        help="кількість транспортних спроб на приклад (для малої квоти варто 1)",
    )
    parser.add_argument("--run-id")
    parser.add_argument(
        "--no-dotenv",
        action="store_true",
        help="не читати .env; потрібні змінні середовища вже мають бути задані",
    )
    return parser.parse_args(argv)


def default_out(args: argparse.Namespace, version: str) -> str:
    if args.channel:
        return f"results/lab2/02-{args.channel}-{args.model}.jsonl"
    if args.tools is not None:
        suffix = "notools" if args.tools == "none" else "tools"
        return f"results/05-{version}-{args.model}-{suffix}.jsonl"
    if args.mode:
        return f"results/04-{args.mode}-{args.model}.jsonl"
    return f"results/03-{version}-{args.model}.jsonl"


def request_input(
    example: data.Example,
    prompt: prompts.Prompt,
    dev: list[data.Example],
) -> tuple[list[dict], list[media.PreparedMedia] | None]:
    """Побудувати однаковий запит для text або прикріпленого зображення."""
    if example.channel in (None, "text"):
        return prompts.render(prompt, example, dev), None
    if not example.input_file:
        raise ValueError(f"{example.id}: для каналу {example.channel} потрібен input_file")
    placeholder = replace(example, input="Вміст документа подано у прикріпленому зображенні.")
    return prompts.render(prompt, placeholder, dev), media.prepare_media(example.input_file)


def ensure_channel_supported(spec: models.ModelSpec, channel: str | None, tools: str | None) -> None:
    if channel not in (None, "text") and not spec.caps.get("image"):
        raise SystemExit(
            f"модель {spec.alias!r} не має caps['image']; прогін зупинено до запису рядків"
        )
    if channel not in (None, "text") and tools is not None:
        raise SystemExit("медіаканал із tools ще не підтримується")


def fill_agent(row: dict, example: data.Example, result: agent_loop.AgentResult, latency_ms: int) -> None:
    """Поля результату кроку 05: суми циклу, фінальна відповідь і збої."""
    parsed = score.parse_output(result.final_text or "")
    row.update(
        model_reported=None,
        output_raw=result.final_text,
        parsed=parsed,
        schema_valid=None,
        correct=parsed is not None and score.is_correct(example.expected, parsed),
        finish_reason=result.stop_reason,
        input_tokens=result.usage_total.input,
        output_tokens=result.usage_total.output,
        reasoning_tokens=result.usage_total.reasoning,
        cached_tokens=result.usage_total.cached,
        latency_ms=latency_ms,
        stop_reason=result.stop_reason,
        steps=result.steps,
        failures=result.failures,
        tools_called=result.tools_called,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.no_dotenv:
        load_dotenv()
    spec, prompt = models.get(args.model), prompts.load_prompt(args.prompt)
    ensure_channel_supported(spec, args.channel, args.tools)
    examples = data.load_jsonl(args.data)
    if args.channel:
        examples = [replace(example, channel=args.channel) if example.fields is not None and example.channel is None else example for example in examples]
    ids = args.ids.split(",") if args.ids else None
    if args.ids_file:
        with open(args.ids_file, encoding="utf-8") as file:
            ids = file.read().split()
    out = Path(args.out or default_out(args, prompt.version))
    previous = data.read_rows(out)
    done = {row["id"] for row in previous if row["error_type"] is None}
    attempts = Counter(row["id"] for row in previous)
    selected = data.select(
        examples,
        split=args.split,
        tag=args.tag,
        ids=ids,
        limit=args.limit,
        channel=args.channel,
    )
    todo = [example for example in selected if not (args.resume and example.id in done)]
    dev = data.select(examples, split="dev")
    tool_names = [] if args.tools in (None, "none") else args.tools.split(",")
    tool_suffix = "_notools" if args.tools == "none" else "_tools" if args.tools else ""
    run_id = args.run_id or (
        f"{datetime.now(timezone.utc):%Y-%m-%dT%H-%MZ}_{prompt.version}_{args.model}{tool_suffix}"
    )
    trace_path = out.parent / "traces" / f"{run_id}.jsonl"
    common = dict(
        run_id=run_id,
        git_sha=data.git_sha(),
        dataset_sha256=data.sha256_file(args.data),
        prompt_version=prompt.version,
        prompt_sha256=prompt.sha256,
        alias=spec.alias,
        api=spec.api,
        model_requested=spec.model,
        params={**spec.params, "num_ctx": spec.num_ctx},
        mode=args.mode or "A",
        concurrency=1,
    )
    if args.tools is not None:
        common["tools_enabled"] = bool(tool_names)
    print(f"{run_id}: {len(todo)} прикладів → {out}")
    for example in todo:
        row = data.new_row(
            **common,
            id=example.id,
            split=example.split,
            tags=example.tags,
            src_id=example.src_id,
            channel=example.channel or ("text" if example.fields is not None else None),
            variant=example.variant,
            input_file=example.input_file,
            media_sha256=example.input_sha256 if example.channel not in (None, "text") else None,
            attempt=attempts[example.id] + 1,
        )
        try:
            messages, media_input = request_input(example, prompt, dev)
        except (OSError, ValueError) as exc:
            row.update(ts=data.utc_now(), error_type="media", error=f"{type(exc).__name__}: {exc}"[:500])
            data.append_row(out, row)
            print(f"  {example.id}: media")
            continue
        started = time.perf_counter()
        if args.tools is not None:
            result, error = with_retries(
                lambda: agent_loop.run_agent(
                    spec.alias,
                    messages,
                    tool_names,
                    run_id=run_id,
                    case_id=example.id,
                    trace_path=str(trace_path),
                ),
                attempts=max(1, args.retry_attempts),
            )
        elif example.fields is not None:
            result, error = with_retries(
                lambda: service.extract(None, model=spec.alias, channel=example.channel or "text", messages=messages, prepared_media=media_input, mode=args.mode or "A", repair=args.verify),
                attempts=max(1, args.retry_attempts),
            )
        else:
            use_schema = (DocFields if example.fields is not None else schema.StorageLabel) if args.mode == "B" else None
            result, error = with_retries(
                lambda: clients.chat(
                    spec.alias,
                    messages,
                    schema=use_schema,
                    media=media_input,
                ),
                attempts=max(1, args.retry_attempts),
            )
        row["ts"] = data.utc_now()
        if error:
            row.update(error_type=error[0], error=error[1])
        else:
            if args.tools is not None:
                fill_agent(
                    row,
                    example,
                    result,
                    round((time.perf_counter() - started) * 1000),
                )
            elif example.fields is not None:
                fill_turn(row, example, result["_initial_turn"], args.mode or "A")
                if args.verify:
                    row["initial_output_raw"] = row["output_raw"]
                    row["initial_parsed"] = row["parsed"]
                    row["initial_correct"] = row["correct"]
                    row["fields_correct_before"] = row["fields_correct"]
                    row["verify"] = {"flags_before": result["initial_violations"], "flags_after": result["violations"], "repaired": result["repair_attempted"], "repair_error": result["repair_error"], "status": "invalid" if row["parsed"] is None else "flagged" if result["violations"] else "verified"}
                    row["verify"]["fields_correct_before"] = row["fields_correct_before"]
                    row["repair_attempted"] = result["repair_attempted"]
                    if result["_repair_turn"] is not None:
                        fill_turn(row, example, result["_repair_turn"], "B")
                    row["latency_ms"] = round((time.perf_counter() - started) * 1000)
                    data.append_row(trace_path, {"run_id": run_id, "id": example.id, "initial_output_raw": row["initial_output_raw"], "output_raw": row["output_raw"], "verify": row["verify"]})
            else:
                fill_turn(row, example, result, args.mode)
        data.append_row(out, row)
        attempts[example.id] += 1
        print(f"  {example.id}: {row['error_type'] or ('правильно' if row['correct'] else 'хибно')}")
        if error and len(error) > 2 and error[2]:
            print("  добову квоту вичерпано — прогін зупинено; продовжте з --resume після скидання")
            break
        if args.max_rpm:
            time.sleep(60 / args.max_rpm)


if __name__ == "__main__":
    main()
