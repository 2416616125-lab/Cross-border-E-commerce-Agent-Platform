from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import NoReturn

from jun_commerce.config import get_settings
from jun_commerce.domain.service_compliance.sft_eval import (
    SftEvalCase,
    SftEvalReport,
    build_sft_eval_messages,
    evaluate_sft_reply,
    summarize_sft_eval,
)
from jun_commerce.domain.shared.ports import LLMPort
from jun_commerce.infrastructure.llm import StubLLMAdapter, build_llm_adapter
from jun_commerce.infrastructure.repositories.service_compliance_golden import (
    load_service_sft_eval_cases,
)

_PROVIDERS = ("stub", "deepseek", "openai", "local_sft")


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(2, "Invalid evaluation arguments. See --help.\n")


def _run(provider: str, cases: Sequence[SftEvalCase]) -> SftEvalReport:
    adapter: LLMPort
    if provider == "stub":
        adapter = StubLLMAdapter(responses=[case.reference_answer for case in cases])
    else:
        adapter = build_llm_adapter(get_settings().model_copy(update={"llm_provider": provider}))
    results = []
    for case in cases:
        response = adapter.complete(build_sft_eval_messages(case), temperature=0.0)
        results.append(evaluate_sft_reply(case, response.content))
    return summarize_sft_eval(provider, results)


def _summary(report: SftEvalReport) -> dict[str, object]:
    return dict(
        provider=report.provider,
        total_cases=report.total_cases,
        passed_cases=report.passed_cases,
        failed_cases=report.failed_cases,
        needs_human_review_cases=report.needs_human_review_cases,
        pass_rate=str(report.pass_rate),
        by_category={
            name: {"passed": passed, "total": total} for name, passed, total in report.by_category
        },
    )


def _render(first: SftEvalReport, second: SftEvalReport | None, fmt: str) -> str:
    if fmt == "json":
        data = _summary(first)
        if second:
            data["comparison"] = _summary(second)
            data["delta_pass_rate"] = str(second.pass_rate - first.pass_rate)
            data["delta_passed"] = {
                name: b - a
                for (name, a, _), (_, b, _) in zip(
                    first.by_category, second.by_category, strict=True
                )
            }
        return json.dumps(data, ensure_ascii=False, indent=2)
    rows = [*first.by_category, ("总计", first.passed_cases, first.total_cases)]
    lines = [f"# 客服评测 · {first.provider} {first.pass_rate}"]
    for report in (first, second):
        if report:
            lines.append(
                f"- {report.provider} 失败 {report.failed_cases} · "
                f"待人工复核 {report.needs_human_review_cases}"
            )
    if second:
        lines.extend(
            [
                f"对照 {second.provider} {second.pass_rate} · Δ "
                f"{second.pass_rate - first.pass_rate:+f}",
                "",
                f"| 分类 | {first.provider} | {second.provider} | Δ 通过数 |",
                "|---|---:|---:|---:|",
            ]
        )
        other = [*second.by_category, ("总计", second.passed_cases, second.total_cases)]
        for (name, a, total), (_, b, _) in zip(rows, other, strict=True):
            lines.append(f"| {name} | {a}/{total} | {b}/{total} | {b - a:+d} |")
    else:
        lines.extend(["", "| 分类 | 通过数 |", "|---|---:|"])
        lines.extend(f"| {name} | {a}/{total} |" for name, a, total in rows)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _Parser(prog="run_eval_18.py", allow_abbrev=False)
    parser.add_argument("--provider", choices=_PROVIDERS, default="stub")
    parser.add_argument("--compare-provider", choices=_PROVIDERS)
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output: Path | None = args.output
    if output and ".." in output.parts:
        parser.error("Invalid output")
    try:
        # Optional libraries can emit diagnostics containing local paths.
        with redirect_stderr(None), redirect_stdout(None):
            cases = load_service_sft_eval_cases()
            first = _run(args.provider, cases)
            second = _run(args.compare_provider, cases) if args.compare_provider else None
            report = _render(first, second, args.format)
        if output:
            with output.open("x", encoding="utf-8") as stream:
                print(report, file=stream)
        else:
            print(report)
    except Exception:
        print(
            "Evaluation failed. Check provider configuration and output destination.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
