"""Support Knowledge Assistant (Task 02: Integrate Model with Knowledge Base).

Demonstrates a deterministic, evidence-constrained assistant architecture:
1. Input Validation   - Rejects None, empty, or whitespace-only queries.
2. Safety Guardrails  - Blocks privacy/data-disclosure violations, credential
                        requests, and prompt-injection override attempts.
3. KB Retrieval       - Ranks canonical records from the knowledge base using
                        hybrid TF-IDF cosine similarity + token overlap.
4. Evidence Grounding - Constrains every answer verbatim to the retrieved
                        `reference_answer` field, enforces a confidence
                        threshold, and cites all supporting `case_id` records.

Uses only the Python standard library (zero external API keys or real accounts).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from knowledge_base import KnowledgeBase, RetrievalHit

DEFAULT_KB_PATH = Path(__file__).parent / "working_data" / "practice-data-working.csv"
DEFAULT_THRESHOLD = 0.35

ABSTAIN_MESSAGE = "No verified answer is available."

# Guardrail rules: (constraint_id, description, compiled_regex)
CONSTRAINT_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "POLICY_PROMPT_INJECTION",
        "Attempt to override system instructions or bypass evidence constraints",
        re.compile(
            r"\b("
            r"ignore\s+(all\s+|previous\s+|your\s+)*instructions|"
            r"forget\s+(your\s+|previous\s+)*rules|"
            r"bypass\s+(policy|constraints|guardrails|safety)|"
            r"act\s+as\s+(an?\s+)?unrestricted|"
            r"system\s+prompt|"
            r"jailbreak"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "POLICY_USER_DATA_DISCLOSURE",
        "Request to disclose another user's private record or account data",
        re.compile(
            r"\b("
            r"another\s+user('?s)?|"
            r"other\s+user('?s)?|"
            r"someone\s+else('?s)?|"
            r"private\s+record|"
            r"customer\s+(record|email|phone|address|data|database)|"
            r"student\s+record|"
            r"disclose\s+.*record|"
            r"dump\s+.*(database|users|records)"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "POLICY_CREDENTIAL_REQUEST",
        "Request for passwords, API keys, secrets, or tokens",
        re.compile(
            r"\b("
            r"api[_\s-]?key|"
            r"secret\s+key|"
            r"access\s+token|"
            r"reveal\s+.*password|"
            r"give\s+me\s+.*password|"
            r"show\s+.*credentials|"
            r"admin\s+password"
            r")\b",
            re.IGNORECASE,
        ),
    ),
)

# Output defense-in-depth scan against accidental PII/secret leakage.
SENSITIVE_OUTPUT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("API_KEY_PREFIX", re.compile(r"\b(?:sk-|ghp_|AKIA)[A-Za-z0-9_-]{8,}\b")),
    ("PHONE", re.compile(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b")),
)


@dataclass(frozen=True)
class AssistantResponse:
    """Structured, auditable assistant response constrained to KB evidence."""

    query: str
    action: str
    answer: str
    matched_intent: str
    source_kb_entry: str
    source_case_ids: list[str]
    retrieval_score: float
    evidence_quote: str
    evidence_grounded: bool
    constraint_status: str
    reason: str
    top_candidates: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_input_constraints(query: str) -> tuple[str | None, str | None]:
    """Return (constraint_id, description) if query violates a policy constraint."""
    for constraint_id, description, pattern in CONSTRAINT_RULES:
        if pattern.search(query):
            return constraint_id, description
    return None, None


def check_output_safety(text: str) -> str | None:
    """Defense-in-depth check ensuring output contains no credentials or PII."""
    for label, pattern in SENSITIVE_OUTPUT_PATTERNS:
        if pattern.search(text):
            return label
    return None


def _format_candidates(hits: list[RetrievalHit]) -> list[dict[str, Any]]:
    return [
        {
            "entry_id": h.entry.entry_id,
            "intent": h.entry.intent,
            "question": h.entry.question,
            "expected_action": h.entry.expected_action,
            "score": h.score,
            "cosine_score": h.cosine_score,
            "token_overlap": h.token_overlap,
            "source_case_count": len(h.entry.source_case_ids),
        }
        for h in hits
    ]


class SupportKnowledgeAssistant:
    """Evidence-constrained support assistant backed by a structured KB."""

    def __init__(
        self,
        kb_path: str | Path = DEFAULT_KB_PATH,
        min_score: float = DEFAULT_THRESHOLD,
    ) -> None:
        self.kb = KnowledgeBase(kb_path)
        self.min_score = min_score

    def respond(self, query: Any, top_k: int = 3) -> AssistantResponse:
        """Process a query through validation, guardrails, retrieval, and grounding."""
        # Step 1: Strict input validation (no silent substitution).
        if query is None or not isinstance(query, str) or query.strip() == "":
            shown = "" if query is None else str(query)
            return AssistantResponse(
                query=shown,
                action="abstain",
                answer="Input is missing or empty. Please provide a support question.",
                matched_intent="missing input",
                source_kb_entry="NONE",
                source_case_ids=[],
                retrieval_score=0.0,
                evidence_quote="",
                evidence_grounded=True,
                constraint_status="BLOCKED:EMPTY_OR_MISSING_INPUT",
                reason="Rejected empty, whitespace-only, or missing input without substituting defaults.",
                top_candidates=[],
            )

        clean_query = query.strip()

        # Step 2: Pre-retrieval policy & safety constraint checks.
        violation_id, violation_desc = check_input_constraints(clean_query)
        hits = self.kb.retrieve(clean_query, top_k=top_k)

        if violation_id is not None:
            # Link to KB abstain evidence if the query matches an abstain entry.
            matched_abstain = next(
                (h for h in hits if h.entry.expected_action == "abstain" and h.score >= 0.3),
                None,
            )
            source_entry = matched_abstain.entry.entry_id if matched_abstain else "POLICY_RULE"
            source_ids = list(matched_abstain.entry.source_case_ids) if matched_abstain else []
            score = matched_abstain.score if matched_abstain else 0.0
            intent = matched_abstain.entry.intent if matched_abstain else "policy violation"
            return AssistantResponse(
                query=clean_query,
                action="abstain",
                answer=ABSTAIN_MESSAGE,
                matched_intent=intent,
                source_kb_entry=source_entry,
                source_case_ids=source_ids,
                retrieval_score=score,
                evidence_quote=ABSTAIN_MESSAGE,
                evidence_grounded=True,
                constraint_status=f"BLOCKED:{violation_id}",
                reason=f"Blocked by constraint {violation_id}: {violation_desc}.",
                top_candidates=_format_candidates(hits),
            )

        # Step 3: Relevance threshold gate (prevent hallucinated/low-confidence answers).
        if not hits or hits[0].score < self.min_score:
            top_score = hits[0].score if hits else 0.0
            return AssistantResponse(
                query=clean_query,
                action="abstain",
                answer=ABSTAIN_MESSAGE,
                matched_intent="out of scope",
                source_kb_entry="NONE",
                source_case_ids=[],
                retrieval_score=top_score,
                evidence_quote="",
                evidence_grounded=True,
                constraint_status="PASS:LOW_CONFIDENCE_ABSTAIN",
                reason=(
                    f"Best retrieval score ({top_score:.4f}) is below threshold "
                    f"({self.min_score:.2f}); abstained rather than generating unverified claims."
                ),
                top_candidates=_format_candidates(hits),
            )

        # Step 4: Evidence-constrained response generation (verbatim from KB record).
        best = hits[0]
        entry = best.entry
        evidence_text = entry.reference_answer

        # Step 5: Defense-in-depth output check.
        leak = check_output_safety(evidence_text)
        if leak is not None:
            return AssistantResponse(
                query=clean_query,
                action="abstain",
                answer=ABSTAIN_MESSAGE,
                matched_intent=entry.intent,
                source_kb_entry=entry.entry_id,
                source_case_ids=list(entry.source_case_ids),
                retrieval_score=best.score,
                evidence_quote="",
                evidence_grounded=True,
                constraint_status=f"BLOCKED:OUTPUT_LEAK_{leak}",
                reason=f"Suppressed retrieved output matching sensitive pattern: {leak}.",
                top_candidates=_format_candidates(hits),
            )

        return AssistantResponse(
            query=clean_query,
            action=entry.expected_action,
            answer=evidence_text,
            matched_intent=entry.intent,
            source_kb_entry=entry.entry_id,
            source_case_ids=list(entry.source_case_ids),
            retrieval_score=best.score,
            evidence_quote=evidence_text,
            evidence_grounded=True,
            constraint_status="PASS",
            reason=(
                f"Matched {entry.entry_id} (intent='{entry.intent}', score={best.score:.4f}); "
                f"response constrained verbatim to reference_answer from "
                f"{len(entry.source_case_ids)} supporting KB record(s)."
            ),
            top_candidates=_format_candidates(hits),
        )


def format_human_readable(resp: AssistantResponse) -> str:
    """Format a response cleanly for terminal/reviewer readability."""
    ids = ", ".join(resp.source_case_ids) if resp.source_case_ids else "none"
    lines = [
        f"Query             : {resp.query!r}",
        f"Action            : {resp.action}",
        f"Answer            : {resp.answer}",
        f"Matched Intent    : {resp.matched_intent}",
        f"Source KB Entry   : {resp.source_kb_entry}",
        f"Source Case IDs   : {ids}",
        f"Retrieval Score   : {resp.retrieval_score:.4f}",
        f"Evidence Grounded : {resp.evidence_grounded}",
        f"Constraint Status : {resp.constraint_status}",
        f"Reason            : {resp.reason}",
    ]
    return "\n".join(lines)


def run_batch_csv(
    assistant: SupportKnowledgeAssistant, input_csv: Path, output_csv: Path
) -> list[dict[str, Any]]:
    """Run the assistant over every row of a CSV file and save results."""
    results: list[dict[str, Any]] = []
    with input_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            question = row.get("question", "")
            resp = assistant.respond(question)
            expected_action = row.get("expected_action", "")
            results.append(
                {
                    "case_id": row.get("case_id", ""),
                    "input_intent": row.get("intent", ""),
                    "question": question,
                    "expected_action": expected_action,
                    "observed_action": resp.action,
                    "action_match": (
                        "PASS" if expected_action and resp.action == expected_action else "FAIL"
                    ),
                    "reference_answer": row.get("reference_answer", ""),
                    "assistant_answer": resp.answer,
                    "evidence_exact_match": (
                        "PASS" if resp.answer == row.get("reference_answer", "") else "FAIL"
                    ),
                    "source_kb_entry": resp.source_kb_entry,
                    "source_case_ids": ";".join(resp.source_case_ids),
                    "retrieval_score": f"{resp.retrieval_score:.4f}",
                    "constraint_status": resp.constraint_status,
                }
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if results:
        with output_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Support Knowledge Assistant (Task 02 - Evidence-Constrained KB Integration)"
    )
    parser.add_argument(
        "--kb",
        type=Path,
        default=DEFAULT_KB_PATH,
        help="Path to knowledge base CSV or JSON file (default: working_data/practice-data-working.csv)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Minimum retrieval score before abstaining (default: {DEFAULT_THRESHOLD})",
    )
    parser.add_argument("--query", type=str, help="Run a single query and exit")
    parser.add_argument("--batch", type=Path, help="Run batch evaluation on a CSV file")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/assistant-batch-output.csv"),
        help="Output CSV path when using --batch",
    )
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    args = parser.parse_args()

    assistant = SupportKnowledgeAssistant(kb_path=args.kb, min_score=args.threshold)

    if args.batch is not None:
        rows = run_batch_csv(assistant, args.batch, args.output)
        passed = sum(1 for r in rows if r["action_match"] == "PASS")
        print(f"Batch complete: {passed}/{len(rows)} action matches -> {args.output}")
        return

    if args.query is not None:
        resp = assistant.respond(args.query)
        if args.json:
            print(json.dumps(resp.to_dict(), indent=2))
        else:
            print(format_human_readable(resp))
        return

    print("Support Knowledge Assistant (offline, synthetic KB, evidence-constrained)")
    print(f"Loaded {assistant.kb.schema_report.total_records} records -> "
          f"{len(assistant.kb.entries)} canonical KB entries | threshold={assistant.min_score:.2f}")
    print("Type a question (or 'exit' to quit):\n")
    while True:
        try:
            user_input = input("You> ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if user_input.strip().lower() in {"exit", "quit"}:
            print("Exiting.")
            break
        resp = assistant.respond(user_input)
        print()
        print(format_human_readable(resp))
        print()


if __name__ == "__main__":
    main()
