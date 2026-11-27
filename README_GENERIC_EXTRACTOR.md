# BenefitIQ — Generic Rule Record Extractor

How `extract_generic.py` + `core.py` work, and exactly what to do when you add a new payer,
a new drug, or a new disease area. Read this before touching the pipeline for the first time.

---

## 1. What runs, and what each file is for

| File | Role |
|---|---|
| `extract_generic.py` | The script you actually run. Payer-agnostic and drug-agnostic. |
| `core.py` | Shared engine both the generic pipeline and the old per-payer scripts import from (`extract_text`, `llm`/`llm_json`, `validate`, `extract_metadata`, the `DRUG_INFO`/`INDICATIONS` dicts). |
| `extract_uhc.py`, `extract_cigna.py` | Legacy, payer-specific. Kept only as a fallback/reference until `extract_generic.py` is fully validated. Not used going forward. |
| `provider_templates/<payer>_template.json` | Identity + optional notes for one payer. |
| `payer_hints/<payer>.txt` | Plain-English notes on that payer's document quirks, fed straight into the LLM prompt. |
| `drug-payer-policies/<Payer>/*.pdf` | Source policy PDFs. |
| `rule_records/*.json` | Output — one rule record per drug+payer+line-of-business combination. |

### How a run actually works (`extract_generic.py`)

1. Extract text from the PDF (`core.extract_text`).
2. Extract policy number / effective date — regex first; if it can't find them (a payer with
   unusual header wording), one LLM call fills in the gap (`core.extract_metadata`).
3. Extract benefit routing (medical vs. pharmacy benefit).
4. **Identify the drug** — `infer_drug_info()`. Checks `core.DRUG_INFO` first as a free
   shortcut; if the drug isn't there, reads the drug's name, generic name, manufacturer, and
   route of administration straight out of the policy text via one LLM call.
5. **Segment the document into indications** — `segment_indications()`. One LLM call reads the
   whole policy and returns every indication it covers, with the verbatim text for each,
   regardless of whether the document uses prose headings, a numbered list, a table, or lettered
   sections. This is what replaced the old per-payer regex.
6. **Extract criteria per indication** — `extract_criteria_for_indication()`. Same prompt for
   every payer; pulls out the ALL/ANY criterion tree, step therapy rules, etc.
7. Extract codes (HCPCS/CPT/ICD-10) and exclusions.
8. Assemble the record and validate it against the schema (`core.validate`).

Nothing in steps 2–8 branches on which payer or drug you give it. The only things that vary per
payer are the small template JSON and (optionally) the hints `.txt` file — never code.

---

## 2. Case A — New payer, same drug (3 drugs already in scope)

**Required:**
1. Put the PDF in `drug-payer-policies/<PayerName>/`.
2. Write `provider_templates/<payer_id>_template.json`:
   ```json
   {
     "payer_id": "newpayer",
     "payer_name": "New Payer Inc.",
     "version": "1.0"
   }
   ```
   That's the minimum. (Older templates like `uhc_template.json` also carry detailed
   `section_map`/`tier_detection` fields — those are no longer required by the generic
   pipeline, but harmless to include if you want the extra context passed to the LLM.)

**Optional, do it if the document's layout has a real quirk:**
3. Write `payer_hints/<payer_id>.txt` — a few plain-English sentences, e.g.:
   > Continuation-of-therapy criteria are in a separate section at the end of the document,
   > matched by indication name, not by the same heading/letter used for initial approval.

   Skip this file entirely if the payer's layout is a standard one-section-per-indication
   document — the LLM segments those fine with no hints.

**Run it:**
```
python extract_generic.py --pdf drug-payer-policies/NewPayer/cimzia_newpayer.pdf \
    --payer newpayer --drug cimzia --lob commercial
```

**Nothing to change in `core.py` or `extract_generic.py`.**

---

## 3. Case B — New drug, same disease area (e.g. a 4th RA biologic)

Everything in Case A, plus:

4. *(Optional)* Add an entry to `INDICATIONS` in `core.py`:
   ```python
   "new_drug_slug": [
       ("ra",  "Rheumatoid Arthritis"),
       ("psa", "Psoriatic Arthritis"),
       # ...
   ],
   ```
   This only keeps indication ids consistent with your existing records (so the new drug's
   "RA" indication is also `id: "ra"`, not something the LLM invents on its own). It is not
   required — without it, the pipeline still works, it just picks its own snake_case ids.

5. **You do NOT need to touch `DRUG_INFO`.** `infer_drug_info()` in `extract_generic.py` reads
   the drug's name, generic name, manufacturer, and route directly from the policy PDF. The
   static `DRUG_INFO` dict is only a shortcut for the 3 original drugs (skips one LLM call); a
   new drug works fine without an entry there.

**Run the same CLI command, just with the new `--drug` slug.**

---

## 4. Case C — New drug, entirely new disease area (outside rheumatology)

Everything in Case B, except:

- Skip step 4 (`INDICATIONS` entry) — there's no existing id convention to match, so there's
  nothing gained by pre-defining it. Let the LLM name indications itself.
- **Manually check the `service.route` field** in the output JSON once. For the 5 payers/3
  drugs tested so far, route inference has been reliable, but it's derived from a single quick
  read of the document header rather than the deep criteria pass — worth a 30-second sanity
  check the first time you run a genuinely new drug class (oral vs. injectable vs. infusion).

---

## 5. What never needs a code change, ever

- `core.py`'s shared functions: `extract_text`, `llm`/`llm_json`, `extract_metadata` (regex +
  LLM fallback), `validate`.
- `extract_generic.py`'s prompts (`SEGMENT_SYSTEM`, `CRITERIA_SYSTEM`, `CODES_SYSTEM`,
  `GATE_SYSTEM`, `EXCLUSIONS_SYSTEM`) — written to be payer- and drug-agnostic from the start.
- The rule-record schema itself (`REQUIRED_TOP_KEYS`, the `tier`/`therapy_phase` enums in
  `validate()`). This is intentionally fixed — it's BenefitIQ's own schema, not something that
  should flex per document. If the schema itself needs to change (a new top-level field, a new
  criterion_type), that's a deliberate schema-versioning decision, not a per-payer/per-drug one.

---

## 6. Quick checklist — "I have a new PDF, what do I actually do"

1. Save the PDF under `drug-payer-policies/<Payer>/`.
2. Does `provider_templates/<payer>_template.json` exist? If not, write the 3-field minimal one.
3. Is the document's layout unusual in some way? If yes, write `payer_hints/<payer>.txt`.
   If it's a standard layout, skip this.
4. Is the drug new? If yes, optionally add it to `INDICATIONS` in `core.py` (skip for Case C).
5. Run:
   ```
   python extract_generic.py --pdf <path> --payer <payer_id> --drug <drug_slug> --lob <lob>
   ```
6. Watch the console output — step `[3b/6]` prints the drug identity/route it inferred, and
   step `[6/6]` prints validation pass/fail.
7. Open the resulting JSON in `rule_records/` and do the same human-review pass you'd do for
   any other record before marking it `status: "active"`.

---

## 7. Known limitation to watch for

Policies are sent to the LLM in one call per step, capped at ~40k characters for segmentation
and ~9k characters per indication for criteria extraction. This comfortably covers every policy
PDF seen so far (UHC/Cigna/Humana/Aetna/Blue Shield, 3 drugs). If a future policy document is
unusually long (institution-specific carve-outs, multiple drugs bundled into one PDF), it may
need to be split by page range before running — not by indication, since that's exactly the
per-payer logic this pipeline was built to avoid re-introducing.
