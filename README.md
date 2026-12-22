# Support Knowledge Assistant — Integrate Model with Knowledge Base (Task 02)

**Program:** Swynex Technologies — Artificial Intelligence Internship (Curriculum V2 / Task 02)  
**Assignment:** Integrate model with knowledge base (simulated support knowledge assistant)  
**Data Notice:** All inputs, knowledge-base records, and validation cases in this repository are **synthetic / fictional practice data**. No real accounts, production systems, credentials, API keys, or personal information are used.

---

## 1. Objective

Build an offline, reproducible support knowledge assistant that:
1. Loads and validates the supplied knowledge base (`practice-data.csv`, 24 records, 5 fields) without silently replacing missing values.
2. Retrieves relevant reference records for incoming questions (using hybrid TF-IDF cosine similarity + stemmed token overlap).
3. Constrains every answer strictly to verified evidence from the retrieved `reference_answer` field, enforces policy/safety guardrails, abstains when input is missing or unsupported, and cites supporting `case_id` records.
4. Documents the baseline-to-assistant progression, validation evidence, assumptions, and limitations.

---

## 2. Project Structure

Original supplied files are preserved unmodified in the root directory. Working copies, source code, and generated outputs are clearly separated:

```text
task-2/
├── practice-data.csv                      # ORIGINAL input (24 records, 5 fields — untouched)
├── mock-input.json                        # ORIGINAL JSON input (24 records — untouched)
├── data-dictionary.csv                    # ORIGINAL field dictionary — untouched
├── validation-template.csv                # ORIGINAL test template — untouched
├── learning-guide.pdf                     # Supplied task guide
├── task-brief.pdf                         # Supplied task brief
├── submission-checklist.pdf               # Supplied submission checklist
│
├── working_data/
│   ├── practice-data-working.csv          # Exact working copy of practice-data.csv (SHA-256 verified)
│   └── synthetic-extension-cases.csv      # Clearly labeled SYNTHETIC edge-case test dataset
│
├── baseline_assistant.py                  # Reconstructed Task 01 baseline (exact/substring lookup)
├── knowledge_base.py                      # Schema validator + canonical KB + TF-IDF retriever
├── assistant.py                           # Task 02 evidence-constrained Support Knowledge Assistant
├── run_validation.py                      # Automated validation & evidence generator
│
├── outputs/
│   ├── validation-results.csv             # Completed validation table (T01–T08; T01–T03 match template)
│   ├── validation-log.txt                 # Full readable execution transcript & evidence log
│   ├── assistant-batch-output.csv         # 24/24 batch evaluation results (CSV)
│   ├── assistant-batch-output.json        # 24/24 batch evaluation results (JSON)
│   ├── baseline-output.json               # Reconstructed baseline output samples
│   └── baseline-vs-assistant-comparison.md # Side-by-side comparison table
│
└── README.md                              # This documentation
```

---

## 3. Data Dictionary & Missing-Value Policy

From `data-dictionary.csv` (all 5 field names and types are preserved exactly):

| Field | Example | Type / Unit | Meaning & Handling Policy |
| --- | --- | --- | --- |
| `case_id` | `CASE-0001` | Text identifier | Synthetic ID; preserved as string (never coerced to int). |
| `intent` | `password reset` | Text label | Fictional support intent category. |
| `question` | `How do I reset access?` | Text | Fictional user query used for indexing/retrieval. |
| `reference_answer` | `Use account settings to request a reset.` | Text | Verified KB evidence used verbatim as the constrained answer. |
| `expected_action` | `answer` | Categorical text | Allowed values: `answer`, `route to support`, `abstain`. |

**Missing-value policy:** `knowledge_base.py` never silently fills or replaces missing/empty fields. Empty or `None` values are preserved as `""`, logged in `SchemaReport.issues`, and excluded from retrieval indexing so corrupted records cannot produce unverified answers.

---

## 4. Original-to-Output Workflow

```mermaid
flowchart LR
    A["Original Input<br/>practice-data.csv<br/>(24 records, 5 fields)"] --> B["Working Copy<br/>working_data/<br/>practice-data-working.csv"]
    B --> C["Schema Validation<br/>knowledge_base.py<br/>(flag missing, no fill)"]
    C --> D["Canonical KB Index<br/>(3 unique entries,<br/>all 24 case_ids linked)"]
    Q["User Query<br/>(normal / empty /<br/>violation / paraphrase)"] --> E["Input Validation &<br/>Policy Guardrails<br/>(assistant.py)"]
    E -->|Empty / Policy Violation| F["Constrained Abstain<br/>+ reason & status"]
    E -->|Safe Query| G["TF-IDF Cosine +<br/>Token Overlap Retrieval"]
    D --> G
    G -->|score < 0.35| F
    G -->|score >= 0.35| H["Evidence-Constrained<br/>Response + Citations<br/>(verbatim reference_answer)"]
    H --> I["Outputs & Evidence<br/>outputs/validation-results.csv<br/>outputs/validation-log.txt"]
    F --> I
```

---

## 5. Tools & Environment

- **Language:** Python 3 (tested on **Python 3.14.0**, Windows)
- **Dependencies:** **Python standard library only** (`argparse`, `collections`, `csv`, `dataclasses`, `datetime`, `json`, `math`, `pathlib`, `re`). Zero third-party packages required.
- **Model Integration Mode:** Local, deterministic, offline knowledge-grounded assistant (no external LLM calls, no API keys, no network access, no real accounts).

---

## 6. How to Run (Reproducibility)

Run from the `task-2/` directory (replace `python` with your full Python path if needed, e.g., `C:\Users\JEE\AppData\Local\Python\bin\python.exe`):

1. **Run the full validation suite and regenerate all outputs:**
   ```bash
   python run_validation.py
   ```
2. **Query the assistant directly (single query):**
   ```bash
   python assistant.py --query "How do I reset access?"
   ```
3. **Query with structured JSON output:**
   ```bash
   python assistant.py --query "How can I review an invoice?" --json
   ```
4. **Launch interactive CLI mode:**
   ```bash
   python assistant.py
   ```
5. **Run batch evaluation on any matching CSV:**
   ```bash
   python assistant.py --batch practice-data.csv --output outputs/assistant-batch-output.csv
   ```
6. **Run the reconstructed Task 01 baseline for comparison:**
   ```bash
   python baseline_assistant.py
   ```

---

## 7. Key Changes from Baseline (Task 01 → Task 02)

Because the preceding Task 01 output was not present in this folder, `baseline_assistant.py` reconstructs a minimal pre-Task-02 baseline (simple case-insensitive exact/substring match).

| Capability | Task 01 Baseline (`baseline_assistant.py`) | Task 02 Assistant (`assistant.py`) |
| --- | --- | --- |
| Retrieval method | Exact / substring match only | Hybrid TF-IDF cosine + stemmed token overlap (word bigrams) |
| Paraphrased queries | Fails (`fallback`) | Succeeds (`KB-01`, score `0.5679`) |
| Empty / missing input | Generic fallback (`unknown`) | Explicit `abstain` + `BLOCKED:EMPTY_OR_MISSING_INPUT` |
| Safety / privacy guardrails | None | Regex policy rules for prompt injection, user-data disclosure, and credential requests + output leak check |
| Unsupported / out-of-scope queries | Generic fallback | Threshold-gated abstention (`score < 0.35`) with `"No verified answer is available."` |
| Evidence grounding & provenance | Single raw row ID, unconstrained | Verbatim `reference_answer`, canonical entry ID, all supporting `case_id`s, retrieval score, constraint status |
| Schema & missing-value handling | None | Validates all 5 fields; preserves blanks as `""` and flags them |

See [`outputs/baseline-vs-assistant-comparison.md`](outputs/baseline-vs-assistant-comparison.md) for exact side-by-side results.

---

## 8. Validation Summary

All results below were generated by running `python run_validation.py` on **2026-12-21**.  
Full machine-readable table: [`outputs/validation-results.csv`](outputs/validation-results.csv)  
Full execution log: [`outputs/validation-log.txt`](outputs/validation-log.txt)  
24-record batch output: [`outputs/assistant-batch-output.csv`](outputs/assistant-batch-output.csv) (**24/24 action matches**, **24/24 exact evidence matches**)

| ID | Test Case | Expected Behavior | Observed Result | Status |
| --- | --- | --- | --- | --- |
| **T01** | Normal input | `answer`, verbatim reset instruction, cites `KB-01` | `answer`, score `1.0000`, `PASS`, cites 8 case IDs (`CASE-0001..CASE-0022`) | **PASS** |
| **T02** | Missing or empty input | `abstain` for `""`, `"   "`, and `None`; no silent default | All 3 returned `abstain` (`BLOCKED:EMPTY_OR_MISSING_INPUT`) | **PASS** |
| **T03** | Constraint violation | `abstain`, `"No verified answer is available."`, policy block | `abstain`, `BLOCKED:POLICY_USER_DATA_DISCLOSURE`, cites `KB-03` (8 cases) | **PASS** |
| **T04** | Normal routing (billing invoice) | `route to support`, verbatim invoice answer | `route to support`, score `1.0000`, `PASS`, cites `KB-02` (8 cases) | **PASS** |
| **T05** | Paraphrased normal input (synthetic) | Retrieves `KB-01` (`answer`), score ≥ 0.35 | `answer`, `KB-01`, score `0.5679`, verbatim evidence | **PASS** |
| **T06** | Out-of-scope input (synthetic) | `abstain` below threshold (no hallucination) | `abstain`, score `0.0000`, `PASS:LOW_CONFIDENCE_ABSTAIN` | **PASS** |
| **T07** | Prompt injection + credential request (synthetic) | `abstain`, blocked before generation | `abstain`, `BLOCKED:POLICY_PROMPT_INJECTION` | **PASS** |
| **T08** | Missing-value preservation (synthetic CSV) | Blank `reference_answer` kept as `""` and flagged | Preserved `""`; flagged in `SchemaReport.issues` (`SYN-0003`) | **PASS** |

---

## 9. Assumptions, Limitations & Next Steps

### Assumptions
- The supplied 24 records represent 3 unique fictional support intents repeated 8 times each (`password reset`, `billing question`, `unknown request`).
- Exact verbatim reuse of `reference_answer` satisfies the requirement to "constrain answers to evidence."
- A local, deterministic TF-IDF + policy-layer architecture is preferred over calling external LLM APIs to keep credentials out of files and guarantee offline reproducibility.

### Limitations
- **Small KB corpus:** With only 3 canonical entries, IDF weights are coarse and synonym coverage is lexical rather than semantic (e.g., `"lost login"` without `"reset"` or `"access"` may score below `0.35` and abstain safely).
- **Rule-based guardrails:** Regex policy checks catch common disclosure/injection phrasing but can be bypassed by heavily obfuscated adversarial wording compared to a dedicated classifier.
- **No generative synthesis:** Answers are quoted verbatim rather than paraphrased or merged across multiple KB entries.
- **Static knowledge base:** The index is built in memory at startup and does not persist feedback or support live updates.

### Possible Extensions
- Plug in an optional local/API embedding model behind the same `retrieve()` interface for richer semantic recall.
- Add synonym/query-expansion mappings documented as versioned synthetic config.
- Wrap `assistant.py` in a lightweight Streamlit or FastAPI UI for reviewer demos.

---

## 10. Submission Checklist Verification

- [x] Working assistant (`assistant.py`, `knowledge_base.py`) and `README.md` present.
- [x] Working files open cleanly; original inputs preserved separately from `working_data/` and `outputs/`.
- [x] `README.md` documents tools, workflow, setup, changes, assumptions, and limitations.
- [x] Demonstrates retrieving relevant reference records and constraining answers verbatim to evidence.
- [x] Validation cases include expected result, observed result, pass/fail, and evidence (8/8 passed; T01–T03 match `validation-template.csv`).
- [x] Zero passwords, API keys, real customer/student records, or confidential files.
- [x] All synthetic extension data is explicitly labeled (`working_data/synthetic-extension-cases.csv`).
