"""Check a generated rule record against its policy PDF and print a review report.
Usage:  py -3 scripts/review_record.py RECORD.json POLICY.pdf [--json report.json] [--quiet-info]
No model calls, no cost. Runs the page / wording / number / completeness checks (pipeline/checks.py) and the
structure checks the pipeline already has (pipeline/validators.py: lost 'ONE of' logic, banded dosing, empty groups,
missing phase)."""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import checks, ingest, payer_profile, validators
from pipeline.schema import Indication


def _groups(node: dict):
    if node.get("node_type") == "group":
        yield node
        for c in node.get("children", []):
            yield from _groups(c)
    for branch in (node.get("branches") or {}).values():
        yield from _groups(branch)


def structure_findings(record: dict, pt: "checks.PolicyText") -> list[checks.Finding]:
    out = []
    names = [i["indication_name"] for i in record["indications"]]
    try:
        profile = payer_profile.load_profile(record["payer"]["payer_id"])
        template = profile["templates"][0]
    except Exception:
        template = {}
    for ind in record["indications"]:
        sl = checks.indication_slice(ind["indication_name"], names, pt)
        if sl == pt.full_text:  # heading not found as its own line: the ONE-of count would be over the whole PDF, so skip it
            sl = ""
        n_any = sum(1 for cs in ind["criteria_sets"] for g in _groups(cs["root"]) if g["operator"] == "ANY")
        for issue in validators.validate_structure(Indication.model_validate(ind), sl, template):
            severity, message = issue.severity, issue.message
            if issue.code == "one_of_flattened" and n_any > 0:
                # at least one ANY group exists: the extra "one of the following" is probably a nested list kept as a
                # parameter (accepted specialties, agent list). Worth a look, not an error. My choice, not from a file.
                severity, message = "warning", message + " (the tree does have an ANY group, so this may be a nested list kept as a parameter)"
            out.append(checks.Finding(ind["indication_id"], None, issue.code or "structure", severity, message))
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    record_path, pdf_path = args[0], args[1]
    record = json.loads(Path(record_path).read_text(encoding="utf-8"))
    doc = ingest.extract_pages(pdf_path)
    sha = record.get("policy_source", {}).get("document_sha256")
    if sha and sha != doc.sha256:
        print(f"WARNING: the PDF's hash differs from the one in the record ({doc.sha256[:10]} vs {sha[:10]}): wrong PDF?\n")
    pt = checks.PolicyText(doc)
    findings = structure_findings(record, pt) + checks.review(record, doc)
    order = {"error": 0, "warning": 1, "info": 2}
    findings.sort(key=lambda f: (order.get(f.severity, 3), f.indication_id, f.criterion_id or ""))
    shown = [f for f in findings if not ("--quiet-info" in sys.argv and f.severity == "info")]
    for f in shown:
        where = f"{f.indication_id}" + (f" / {f.criterion_id}" if f.criterion_id else "") + (f" / p.{f.page}" if f.page else "")
        print(f"[{f.severity.upper():7}] {f.kind:20} {where}\n          {f.message}")
        if f.evidence:
            print(f"          PDF says: {f.evidence[:200]}")
        if f.suggestion:
            print(f"          suggest : {f.suggestion}")
    c = Counter(f.severity for f in findings)
    print(f"\n{c['error']} errors, {c['warning']} warnings, {c['info']} info  ({sum(len(list(checks.criteria_of(i))) for i in record['indications'])} criteria checked)")
    if "--json" in sys.argv:
        out = sys.argv[sys.argv.index("--json") + 1]
        Path(out).write_text(json.dumps([f.to_dict() for f in findings], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
