"""Manual, API-key-required runner: extract + gap-check + repair for every
PDF of one payer. NOT a pytest test -- costs real tokens.

Usage: py -3 scripts/run_payer.py <payer_id> [pdf_glob] [--rounds N] [--budget USD] [--fast] [--no-examples]
"""
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import agent, llm_client, orchestrate

MODEL = "gpt-5-mini"
PRICE_PER_1M_INPUT = 0.25
PRICE_PER_1M_OUTPUT = 2.00

PAYER_DIRS = {
    "blue_shield": "drug-payer_policies/Blue-Shield/*.pdf",
    "cigna": "drug-payer_policies/Cigna/*.pdf",
    "humana": "drug-payer_policies/Humana/*.pdf",
    "uhc": "drug-payer_policies/UHC/*.pdf",
}


def _flag(name: str, default):
    if name in sys.argv:
        i = sys.argv.index(name)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


def cost(prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens / 1_000_000) * PRICE_PER_1M_INPUT + (completion_tokens / 1_000_000) * PRICE_PER_1M_OUTPUT


def main():
    if "--fast" in sys.argv:
        os.environ["LLM_FAST"] = "1"
    if "--no-examples" in sys.argv:
        os.environ["USE_EXAMPLES"] = "0"
    t_start = time.monotonic()
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    payer_id = argv[0]
    pdf_glob = argv[1] if len(argv) > 1 else PAYER_DIRS[payer_id]
    rounds = int(_flag("--rounds", 2))
    budget_limit = _flag("--budget", None)
    budget = agent.Budget(float(budget_limit) if budget_limit is not None else None)
    pdfs = sorted(glob.glob(pdf_glob))
    print(f"Running payer={payer_id} on {len(pdfs)} PDF(s): {[Path(p).name for p in pdfs]}\n")

    grand_prompt = grand_completion = 0

    # Documents are fully independent (each loads its own PDF/profile and
    # makes its own LLM calls), so run them concurrently across documents --
    # extract_document already parallelizes across indications within one
    # document, so this is a second, outer layer of the same I/O-bound
    # concurrency. Results are still printed in pdfs order, not completion
    # order, so output stays deterministic to read.
    with ThreadPoolExecutor(max_workers=min(4, len(pdfs) or 1)) as pool:
        futures = {pdf_path: pool.submit(orchestrate.extract_document, pdf_path, payer_id, MODEL, True, None, rounds, budget)
                   for pdf_path in pdfs}

        for pdf_path in pdfs:
            print(f"=== {pdf_path} ===")
            try:
                doc_result = futures[pdf_path].result()
            except Exception as e:
                print(f"  FAILED: {type(e).__name__}: {e}")
                continue

            grand_prompt += doc_result.total_prompt_tokens
            grand_completion += doc_result.total_completion_tokens

            print(f"  template={doc_result.template_id} lob={doc_result.line_of_business}")
            for msg in doc_result.document_issues:
                print(f"  DOCUMENT ISSUE: {msg}")
            for ind in doc_result.indications:
                n_criteria_sets = len(ind.raw.get("criteria_sets", []))
                flags = []
                if ind.grounding_issues:
                    flags.append(f"{len(ind.grounding_issues)} grounding issue(s)")
                if ind.profile_issues:
                    flags.append(f"{len(ind.profile_issues)} profile issue(s)")
                if ind.repaired:
                    flags.append(f"REPAIRED (found {len(ind.gap_check_findings)} gap(s))")
                if ind.auto_filled:
                    flags.append(f"{len(ind.auto_filled)} field(s) auto-filled")
                flag_str = f" [{'; '.join(flags)}]" if flags else " [clean]"
                print(f"  - {ind.indication_id}: {n_criteria_sets} criteria_set(s){flag_str}")
                for af in ind.auto_filled:
                    print(f"      auto-filled: {af}")
                for gi in ind.grounding_issues:
                    print(f"      grounding: {gi.criterion_id}: {gi.message}")
                for pi in ind.profile_issues:
                    msg = pi.message if hasattr(pi, "message") else str(pi)
                    print(f"      profile: {msg}")
                for u in ind.agent_unresolved:
                    print(f"      UNRESOLVED after review: {u}")
                for gf in ind.gap_check_findings:
                    print(f"      gap found: {gf['quote']!r} ({gf.get('why_missing', '')})")

            doc_cost = cost(doc_result.total_prompt_tokens, doc_result.total_completion_tokens)
            print(f"  tokens: prompt={doc_result.total_prompt_tokens} completion={doc_result.total_completion_tokens} "
                  f"(${doc_cost:.5f})\n")

    print(f"=== GRAND TOTAL: prompt={grand_prompt} completion={grand_completion} "
          f"tokens, est. cost=${cost(grand_prompt, grand_completion):.5f} ===")
    print(f"wall-clock time: {time.monotonic() - t_start:.0f}s")
    print(llm_client.stats_report())


if __name__ == "__main__":
    main()
