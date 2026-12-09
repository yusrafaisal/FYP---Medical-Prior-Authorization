# Rule Record Pipeline v2: instructions for Claude Code

## Project context
Habib University Kaavish (capstone) project: an Intelligent Prior Authorization Assistant. Phase 1 turns a payer
drug-coverage policy PDF into a validated, source-traced rule record (JSON with ALL/ANY criteria trees).
Phase 2 matches patient charts to those trees deterministically. Phase 3 drafts packets. I (Yusra) own the
Phase 1 generic extractor. Current scope: 3 diseases (rheumatoid arthritis, asthma, atopic dermatitis), payers
UHC, Cigna, Humana, Blue Shield of California, and more later.

Relevant code: `core.py`, `extract_generic.py`, `README_GENERIC_EXTRACTOR.md`, `payer_hints/*.txt`,
`provider_templates/*.json`, PDFs in `drug-payer_policies/<Payer>/`, outputs in `rule_records/`.
Ignore `extra/` (legacy per-payer scripts).

## The problem
The current pipeline misses requirements and is not reliably complete. Known causes (from code review):
1. Silent truncation: segmentation sends only the first 40,000 characters, criteria extraction is cut at 9,000
   characters per indication, and `max_tokens` is 8192. UHC policies are 77k to 97k characters. Nothing flags a cut.
2. Hallucinated indications: `known_indication_ids` is put into the prompt. Orencia/Humana got `chronic_gvhd` and
   `checkpoint_toxicity` with zero criteria sets, and the PDF has neither.
3. Payer hints reach only the segmentation call, not criteria extraction. Result: single-tier payers got tier
   `proven`, and "plan year" durations became 12 months instead of null.
4. The LLM retypes the policy text ("verbatim_text"), so text is dropped or reworded.
5. `extract_text` joins pages with no page markers, so `source.page` cannot be trusted.
6. `verify_record` checks only codes and the drug name. `validate` does not check enums (for example
   `benefit_type: "both"` got through). Criterion types in the prompt (12) differ from the SDS (10).
7. No completeness check: nothing compares what the policy says with what the tree contains.
8. Humana "Experimental/Investigational" exclusion notes and Part B / Part D scoping are lost.

## Design principles
- ONE generic engine for all payers and diseases. No per-payer or per-disease code.
- Payer quirks live in DATA: one payer-profile file per payer (merge today's hint txt + template JSON into one
  format that the engine actually reads, and pass it to EVERY LLM call that needs it).
- The unit of work is a SECTION or INDICATION, never the whole document. Cost scales with relevant content.
- The LLM never retypes source text. It labels chunks, returns spans/ids, and produces structured output.
- Fixed pipeline with a bounded check-and-repair loop (max 2 rounds). Not a free-roaming agent. LangGraph is fine.
- Nothing is silently dropped. Anything unmodeled becomes a flagged `other` leaf for the human reviewer.
- Never invent a criterion, code, or value. If it is not in the source text it does not go in the record.
- Deterministic checks first (free), LLM checker second, human reviewer last.

## Target pipeline
0. Ingest: PDF to page-tagged blocks (PyMuPDF; pdfplumber for tables). Keep page numbers and headings.
   Compute sha256 per document and per chunk (for caching and change detection).
1. Section labelling: split at headings, drop boilerplate (Instructions for Use, References, Background...).
   LLM returns a label per chunk only (initial criteria, continuation, dosing, exclusions, codes, other).
2. Indication discovery: LLM lists indications found, referencing chunk ids. No pre-seeded ids. Map aliases to
   canonical ids afterwards. Fail loudly on an indication with zero sets.
3. Per indication and per set (initial/continuation, tier if the payer has tiers), in small calls:
   - Pass A (inventory): list every atomic requirement with its source span (high recall).
   - Pass B (structure): build the ALL/ANY tree from the inventory.
   - Reconcile: every inventory item maps to a leaf or is marked "not a criterion".
   Include shared context the indication depends on (continuation section, dosing, appendix drug lists).
4. Token guard: count tokens before each call. If a chunk is over budget, split at sub-headings or criterion
   boundaries with a small overlap. Check `finish_reason`; if the output was cut off, raise an error and never
   save a partial record.
5. Coverage ledger: every span of kept text ends up mapped to a leaf or explicitly ignored. Unaccounted spans
   are flagged for review.
6. Deterministic validators: Pydantic schema and enums, fixed criterion-type list, grounding (each leaf's wording
   and every number, drug name, age and day count in parameters appears in the source), reverse check (every
   number in the source appears in some leaf), no empty indications, tier and duration consistent with the payer
   profile (force the profile's rule where it is explicit), real page numbers from the page tags.
7. LLM gap checker (only on sections flagged by step 6 or low confidence): "what requirement in this text has no
   leaf?" Use a different prompt from the extractor, ideally a different model. It reports gaps and does not
   rewrite the tree. A repair step re-extracts only the missing parts.
8. Optional consistency run: extract twice and flag leaves that disagree.
9. Output: draft rule record plus `review.auto_flags`, ledger and gap report. Status stays `draft` until a human
   approves.
10. Cache LLM responses on disk keyed by (prompt version, model, chunk sha256), so reruns of unchanged chunks
    are free and policy updates re-extract only changed chunks.

## Schema decisions
- Source of truth for the schema is the SDS (10 criterion types). Reconcile the prompt in
  `extract_generic.py` with it, and list exactly which types the code had that the SDS does not.
- Add `criterion_type: "other"` (verbatim text and source span, always flagged) and a record-level
  `unmodeled` list. Promote a pattern to a real type only via a deliberate schema version bump after it appears in
  about three or more policies.
- TODO (Yusra to fill in): confirm the above and the final list of types.

## LLM provider and security (do this first)
- Use the OpenAI API. `core.py` currently defaults `LLM_PROVIDER` to `gemini`, which crashes when only
  `OPENAI_API_KEY` is set. Change the default to `openai` (model from `LLM_MODEL`, default `gpt-4o`), keep the
  other providers optional, and use schema-enforced JSON output where the API supports it.
- The key lives in `rule_records_generation/.env` as `OPENAI_API_KEY`. Never read, print, log or commit it.
- The repo's `.gitignore` is saved as UTF-16 (it prints as ". e n v"), which git cannot parse, so `.env` is
  probably NOT ignored (VS Code shows it as untracked "U"). Rewrite `.gitignore` as plain UTF-8 with `.env`,
  `__pycache__/`, and the LLM cache folder, then confirm with `git check-ignore -v .env` before any commit.

## Gold set and evaluation (build this BEFORE changing prompts)
- There are NO fully confirmed records yet. The best candidates are the 3 files in the repo root `rule_records/`:
  `cimzia__uhc__commercial.json`, `simponi_aria__bsca__medicaid.json`, `xolair__cigna__commercial.json`.
  STEP 0: verify each of these three line by line against its PDF (every criterion, parameter, dosing rule,
  duration, exclusion, code). Produce a discrepancy report per record (missing, wrong, extra). Yusra reviews and
  approves the corrected versions, and only then do they become gold.
- Gold coverage is UHC, Blue Shield and Cigna. Humana has no gold record. After the three are done, build and verify
  one Humana record the same way.
- Everything in `rule_records/unverified/` and `rule_records/claude-generated/` was generated by an LLM and is
  NOT gold. Treat it as a baseline to improve on, not a reference.
- After the gold set is ready: generate rule records for EVERY PDF in `drug-payer_policies/`, one payer folder at a
  time, compare against the PDF, find what is missing, fix the pipeline (not the record by hand), and rerun. Repeat
  until nothing important is missing. Keep a table of policy, indications found, leaves, flags, gaps, cost.
- Write `eval.py`: for each gold record, run the pipeline on its PDF and report leaf recall and precision,
  indication coverage, tier and phase accuracy, flag counts, token cost and latency. Matching is by
  criterion type plus normalized parameters plus description similarity, so ids need not match.
- Known mistakes found so far become the first regression tests.
  TODO (Yusra): list them (payer, drug, indication, what is wrong).

## Working rules
- Work on a new branch `pipeline-v2`. Do not touch the legacy code paths until v2 matches or beats them on eval.
- Never read, print, log, or commit `.env` or any API key. Confirm `.env` is in `.gitignore` first.
- Cost control: use the cheapest adequate model for iteration, cache everything, and run one policy per layout
  style before any full batch. Print token and cost estimates before big runs and ask before spending a lot.
- Keep the code payer- and drug-agnostic. If you are tempted to add an `if payer == ...`, put it in the
  payer profile instead.
- Small steps, each with tests (pytest). After each stage, show me what changed and the eval numbers.
- When unsure about a design choice, ask me instead of guessing. List assumptions in the PR description.
- Do not use em dashes in documents you write for me.

## First task (stop after this and report back)
1. Fix `.gitignore` (UTF-8) and switch the default provider to OpenAI, as described above. Do not print the key.
2. Read `core.py`, `extract_generic.py`, the payer hints and templates. Summarize how they work in your own words.
3. Confirm or correct the 8 problems listed above by inspecting the code and a few records vs PDFs.
4. STEP 0: verify the three root records against their PDFs and give me one discrepancy report per record.
   No LLM extraction calls are needed for this, only careful reading. Wait for my review before continuing.
5. Then build the key-free foundation with unit tests: page-tagged parser, heading-based chunker, token counter
   and size guard, `finish_reason` fail-loud wrapper, and the coverage ledger.
6. Propose the payer-profile format (merging hints and templates) and show it for UHC and Humana. Wait for my OK.
