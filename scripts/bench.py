"""Prints the knowledge-update benchmark as a markdown table.

    .venv/Scripts/python scripts/bench.py
"""

from __future__ import annotations

import sys

from chronomem.evaluation import DEFAULT_STRATEGIES, evaluate, scenarios


def main() -> int:
    suite = scenarios()
    reports = [evaluate(factory, suite) for _, factory in DEFAULT_STRATEGIES]

    print(f"{len(suite)} scenarios, {reports[0].total} queries\n")
    print("| strategy | accuracy | stale-fact rate | avg context | rows stored |")
    print("|---|---|---|---|---|")
    for report in reports:
        print(
            f"| {report.strategy} | {report.accuracy:.1%} | "
            f"{report.stale_rate:.1%} | {report.avg_context:.1f} | {report.rows_stored} |"
        )

    print("\nper-scenario accuracy")
    names = [s.name for s in suite]
    print(f"| strategy | {' | '.join(names)} |")
    print("|---" * (len(names) + 1) + "|")
    for report in reports:
        cells = []
        for name in names:
            cases = [c for c in report.cases if c.scenario == name]
            if not cases:
                cells.append("—")
                continue
            cells.append(f"{sum(1 for c in cases if c.correct)}/{len(cases)}")
        print(f"| {report.strategy} | {' | '.join(cells)} |")

    print("\nfailures")
    for report in reports:
        for case in report.cases:
            if not case.correct:
                print(
                    f"  {report.strategy:<12} {case.scenario:<22} {case.query:<28} "
                    f"expected={case.expected!r} got={case.predicted!r}"
                )

    return 0


if __name__ == "__main__":
    sys.exit(main())
