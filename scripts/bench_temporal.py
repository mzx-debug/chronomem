"""A deterministic temporal benchmark of the memory layer itself.

This measures the layer, not the reader: given a synthetic history and a
question pinned to an instant, does the assembled context contain the value that
was true then, exclude every value that was not, and admit ignorance when
nothing was recorded?

That makes it reproducible and free — no model calls, no dataset download — and
it is the metric that matters for a memory layer, because a context that omits
the answer or includes a stale one cannot be rescued by a better reader.

Boundary instants are included on purpose: intervals are half-open, so a query
exactly at `valid_to` must return the *next* value, and an off-by-one turns into
a visible failure here rather than a mystery in production.

    $ .venv/Scripts/python scripts/bench_temporal.py
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from chronomem import InMemoryStore, MemoryWriter, RuleBasedJudge, assemble
from chronomem.models import CandidateFact, Memory, SourceRef
from chronomem.retrieval import timeline
from chronomem.temporal import resolve_reference

START = datetime(2020, 1, 1, tzinfo=timezone.utc)
SLOT_VALUES: dict[str, list[str]] = {
    "residence": ["Guangzhou", "Beijing", "Shanghai", "Berlin", "Tokyo", "Lisbon"],
    "employer": ["Acme", "Globex", "Initech", "Umbrella", "Hooli"],
    "editor": ["Vim", "Emacs", "Neovim", "Zed", "Helix"],
    "diet": ["omnivore", "vegetarian", "vegan", "pescatarian", "keto"],
}

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


@dataclass(frozen=True)
class Question:
    text: str
    at: datetime
    slot: str
    expected: str | None  # None means "no fact held at this instant"


@dataclass(frozen=True)
class BenchReport:
    users: int
    rows: int
    questions: int
    coverage: float  # expected value is in the assembled context
    contamination: float  # a value that was not true then is in the context
    unambiguous: float  # exactly one value for the slot appears
    abstention: float  # unanswerable questions produce no value for that slot
    resolver_failures: int
    tokens_assembled: float
    tokens_naive: float
    naive_contamination: float
    naive_unambiguous: float

    def render(self) -> str:
        lines = [
            f"users: {self.users}   rows: {self.rows}   questions: {self.questions}",
            "",
            f"{'metric':<34} {'assembled':>10} {'naive dump':>12}",
            f"{'-' * 58}",
            f"{'correct value present':<34} {self.coverage:>10.3f} "
            f"{self.coverage:>12.3f}",
            f"{'exactly one value (unambiguous)':<34} {self.unambiguous:>10.3f} "
            f"{self.naive_unambiguous:>12.3f}",
            f"{'value that was false then':<34} {self.contamination:>10.3f} "
            f"{self.naive_contamination:>12.3f}",
            f"{'abstains when nothing recorded':<34} {self.abstention:>10.3f} "
            f"{'-':>12}",
            "",
            f"tokens per answer: assembled {self.tokens_assembled:.0f}, "
            f"naive {self.tokens_naive:.0f}",
            f"resolver disagreements: {self.resolver_failures}",
        ]
        return "\n".join(lines)


def _values(slot: str, rng: random.Random) -> list[str]:
    universe = SLOT_VALUES[slot]
    return rng.sample(universe, k=rng.randint(3, min(5, len(universe))))


def build_user(seed: int) -> tuple[InMemoryStore, str]:
    """A history long enough that a slot genuinely changes several times."""
    rng = random.Random(seed)
    store = InMemoryStore()
    writer = MemoryWriter(store, RuleBasedJudge())
    user = f"user{seed}"

    for slot in SLOT_VALUES:
        values = _values(slot, rng)
        # At least 90 days apart, so every assertion has a window the questions
        # can land strictly inside.
        months = sorted(rng.sample(range(0, 56), k=len(values)))
        months = [max(months[i], months[i - 1] + 3) for i in range(len(months))]
        for value, month_index in zip(values, months):
            at = START + timedelta(days=30 * month_index)
            writer.write(
                CandidateFact(
                    subject=user,
                    predicate=slot,
                    value=value,
                    valid_from=at,
                    confidence=0.9,
                    source=SourceRef(session_id=f"s{seed}", turn_id=f"{slot}-{value}-{month_index}"),
                )
            )
    return store, user


def _questions_for(rows: list[Memory], user: str) -> list[Question]:
    questions: list[Question] = []

    for row in timeline(rows, f"{user}::residence") + timeline(rows, f"{user}::employer"):
        slot = row.slot
        # Strictly inside the interval.
        inside = row.valid_from + timedelta(days=20)
        label = slot.split("::")[1]
        questions.append(
            Question(
                text=f"Which {label} on {inside.date().isoformat()}?",
                at=inside,
                slot=slot,
                expected=row.value,
            )
        )
        # Exactly at the boundary: half-open means the next value wins.
        if row.valid_to is not None:
            questions.append(
                Question(
                    text=f"Which {label} on {row.valid_to.date().isoformat()}?",
                    at=row.valid_to,
                    slot=slot,
                    expected=None,  # filled in by the caller from the store
                )
            )

    # Before anything was ever recorded: the layer must not invent a value.
    first = min(row.valid_from for row in rows)
    questions.append(
        Question(
            text=f"Which residence on {(first - timedelta(days=90)).date().isoformat()}?",
            at=first - timedelta(days=90),
            slot=f"{user}::residence",
            expected=None,
        )
    )
    return questions


def _naive(memories: list[Memory], user: str) -> str:
    """Every value ever stored for this user, no dates — the append-only baseline."""
    return "\n".join(
        f"- {m.slot.split('::')[1]}: {m.value}" for m in memories if m.slot.startswith(user)
    )


def _value_universe(user: str) -> dict[str, set[str]]:
    return {
        slot: set(values)
        for slot, values in ((f"{user}::{s}", set(v)) for s, v in SLOT_VALUES.items())
    }


def run(users: int = 12, seed: int = 7) -> BenchReport:
    resolutions = 0
    coverage = contaminated = unambiguous = 0.0
    abstained = abstain_total = 0
    tokens_a: list[int] = []
    tokens_n: list[int] = []
    naive_bad = naive_amb = 0.0
    total_rows = 0
    total_questions = 0
    naive_questions = 0

    for index in range(users):
        store, user = build_user(seed + index)
        memories = store.all()
        total_rows += len(memories)

        questions = _questions_for(memories, user)
        universe = _value_universe(user)

        for question in questions:
            expected = question.expected
            if expected is None:
                # At a boundary the answer is whatever row covers that instant.
                covering = next(
                    (m for m in memories if m.slot == question.slot and m.covers(question.at)),
                    None,
                )
                expected = covering.value if covering else None

            reference = resolve_reference(question.text, now=question.at, anchors=memories)
            if abs((reference.at - question.at).total_seconds()) > 86400:
                resolutions += 1

            context = assemble(question.text, memories, at=question.at, budget=120)
            text = context.text
            tokens_a.append(context.tokens)
            total_questions += 1

            if expected is not None:
                coverage += expected in text
                others = universe[question.slot] - {expected}
                contaminated += any(value in text for value in others)
                values_present = {v for v in universe[question.slot] if v in text}
                unambiguous += len(values_present) == 1

                naive_text = _naive(memories, user)
                tokens_n.append(len(naive_text.split()))
                naive_questions += 1
                naive_bad += any(value in naive_text for value in others)
                naive_values = {v for v in universe[question.slot] if v in naive_text}
                naive_amb += len(naive_values) == 1
            else:
                abstain_total += 1
                values_present = {v for v in universe[question.slot] if v in text}
                abstained += not values_present

    answerable = total_questions - abstain_total
    return BenchReport(
        users=users,
        rows=total_rows,
        questions=total_questions,
        coverage=coverage / answerable,
        contamination=contaminated / answerable,
        unambiguous=unambiguous / answerable,
        abstention=(abstained / abstain_total) if abstain_total else 1.0,
        resolver_failures=resolutions,
        tokens_assembled=statistics.mean(tokens_a),
        tokens_naive=statistics.mean(tokens_n) if tokens_n else 0.0,
        naive_contamination=(naive_bad / naive_questions) if naive_questions else 0.0,
        naive_unambiguous=(naive_amb / naive_questions) if naive_questions else 0.0,
    )


def main() -> int:
    report = run()
    print(report.render())
    ok = (
        report.coverage == 1.0
        and report.contamination == 0.0
        and report.unambiguous == 1.0
        and report.abstention == 1.0
        and report.resolver_failures == 0
    )
    print(f"\n{'PASS' if ok else 'FAIL'}: the layer's own guarantees")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
