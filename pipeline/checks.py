"""Deterministic checks of a rule record against the policy PDF's own text. No model calls, so they cost nothing,
run in well under a second, and work on any payer or drug because they only compare the record with the source.

Each check returns Finding objects. A Finding says WHICH criterion, WHAT kind of problem, HOW serious, the PDF text
that backs it up, and a suggestion. A reviewer (or a chat agent) can use these directly.

Severity:  error   = very likely wrong (page missing, closed list turned into examples, invented boundary)
           warning = worth a look (wording changed, number not in the PDF, item possibly missing)
           info    = probably fine, shown for completeness

The wording and thresholds here (0.85 / 0.6 similarity, 0.5 containment) are my choices, not from a policy file.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import asdict, dataclass

_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                 "nine": 9, "ten": 10, "twelve": 12}


def norm(text: str) -> str:
    """Lower-case, every run of non-letters/digits becomes one space. Hyphens, bullets, quotes and non-breaking
    spaces therefore never cause a false mismatch."""
    return re.sub(r"[\W_]+", " ", (text or "").lower()).strip()


@dataclass
class Finding:
    indication_id: str
    criterion_id: str | None
    kind: str
    severity: str
    message: str
    page: int | None = None
    evidence: str = ""
    suggestion: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class PolicyText:
    """The PDF text in the forms the checks need. `document` is a pipeline.ingest.Document."""

    def __init__(self, document):
        self.document = document
        self.full_text = document.full_text.replace(" ", " ")
        self.page_norm = [(p.page_number, norm(p.text)) for p in document.pages]
        self.full_norm = " " + " ".join(t for _, t in self.page_norm) + " "
        self.numbers = set(re.findall(r"\d+(?:\.\d+)?", self.full_text))
        self.words = set(self.full_norm.split())

    def pages_containing(self, text: str, n_words: int = 7) -> list[int]:
        words = norm(text).split()
        for k in (n_words, 5, 3):
            head = " ".join(words[:k])
            if len(head) < 8:
                continue
            hits = [num for num, t in self.page_norm if head in t]
            if hits:
                return hits
        return []


# ------------------------------------------------------------------ walking the record
def _walk(node: dict):
    if node.get("node_type") == "criterion":
        yield node
    for c in node.get("children", []) or []:
        yield from _walk(c)
    for branch in (node.get("branches") or {}).values():
        yield from _walk(branch)


def criteria_of(indication: dict):
    for cs in indication.get("criteria_sets", []):
        for c in _walk(cs["root"]):
            yield cs.get("therapy_phase"), c


# ------------------------------------------------------------------ 1. page lookup
def slice_pages(slice_text: str, pt: PolicyText) -> set[int]:
    """Pages the indication's slice runs over (empty set = unknown, so no restriction is applied)."""
    if slice_text == pt.full_text:
        return set()
    first, last = pt.pages_containing(slice_text, 6), pt.pages_containing(slice_text[-300:].split("\n", 1)[-1], 6)
    if not first:
        return set()
    lo, hi = min(first), max(last) if last else max(first)
    return set(range(lo, max(lo, hi) + 1))


def check_pages(indication: dict, pt: PolicyText, allowed: set[int] | None = None) -> list[Finding]:
    out = []
    iid = indication["indication_id"]
    for _phase, c in criteria_of(indication):
        page = (c.get("source") or {}).get("page")
        hits = pt.pages_containing(c["description"])
        if allowed:
            hits = [h for h in hits if h in allowed] or hits
        if page is None:
            out.append(Finding(iid, c["criterion_id"], "page_missing", "error",
                               "source.page is empty, so this criterion can't be traced to the PDF.",
                               evidence=f"description text found on page(s) {hits}" if hits else "",
                               suggestion=f"set page = {hits[0]}" if hits else "find the page manually"))
        elif hits and page not in hits:
            out.append(Finding(iid, c["criterion_id"], "page_mismatch", "warning",
                               f"source.page is {page} but this text starts on page(s) {hits}.",
                               page=page, suggestion=f"set page = {hits[0]}"))
    return out


# ------------------------------------------------------------------ 2. verbatim match
def _best_source_match(desc_norm: str, pt: PolicyText) -> tuple[float, str]:
    """Slide a window of the same length over the PDF words; return the closest stretch and its similarity."""
    d, s = desc_norm.split(), pt.full_norm.split()
    if not d or len(s) < 2:
        return 0.0, ""
    w, best, best_i = len(d), 0.0, 0
    dset = set(d)
    for i in range(0, max(1, len(s) - w + 1), 2):
        win = s[i:i + w]
        if len(dset & set(win)) < 0.4 * len(dset):  # cheap pre-filter
            continue
        r = difflib.SequenceMatcher(None, d, win).ratio()
        if r > best:
            best, best_i = r, i
    return best, " ".join(s[best_i:best_i + w])


def check_verbatim(indication: dict, pt: PolicyText) -> list[Finding]:
    out = []
    iid = indication["indication_id"]
    for _phase, c in criteria_of(indication):
        d = norm(c["description"])
        if not d or f" {d} " in pt.full_norm:
            continue
        ratio, evidence = _best_source_match(d, pt)
        flip = (" i e " in f" {evidence} " and " e g " in f" {d} ") or (" e g " in f" {evidence} " and " i e " in f" {d} ")
        page = (c.get("source") or {}).get("page")
        if flip:
            out.append(Finding(iid, c["criterion_id"], "closed_list_changed", "error",
                               "'i.e.' (a closed list) and 'e.g.' (examples) were swapped, which changes who qualifies.",
                               page=page, evidence=evidence, suggestion="restore the PDF's wording"))
        elif ratio >= 0.85:
            out.append(Finding(iid, c["criterion_id"], "wording_changed", "warning",
                               f"description differs slightly from the PDF (similarity {ratio:.2f}).",
                               page=page, evidence=evidence, suggestion="use the PDF wording unless the change is deliberate"))
        elif ratio >= 0.6:
            out.append(Finding(iid, c["criterion_id"], "paraphrased", "warning",
                               f"description is a paraphrase, not PDF text (similarity {ratio:.2f}).",
                               page=page, evidence=evidence, suggestion="check it still means the same as the PDF"))
        else:
            out.append(Finding(iid, c["criterion_id"], "no_source_match", "error",
                               f"no PDF text resembles this description (best similarity {ratio:.2f}); it may be invented or merged.",
                               page=page, evidence=evidence, suggestion="confirm it is in the PDF, or remove it"))
    return out


# ------------------------------------------------------------------ 3. numbers not in the PDF
def _numbers(value, path=""):
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        yield path, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _numbers(v, f"{path}.{k}" if path else k)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _numbers(v, f"{path}[{i}]")


def _fmt(x) -> str:
    return str(int(x)) if isinstance(x, float) and x.is_integer() else str(x)


def check_numbers(indication: dict, pt: PolicyText) -> list[Finding]:
    out = []
    iid = indication["indication_id"]
    source_numbers = {float(n) for n in pt.numbers} | {float(v) for w, v in _NUMBER_WORDS.items() if w in pt.words}
    for _phase, c in criteria_of(indication):
        page = (c.get("source") or {}).get("page")
        for path, v in _numbers(c.get("parameters", {})):
            key = path.rsplit(".", 1)[-1].lower()
            decimals = len(_fmt(v).split(".")[1]) if "." in _fmt(v) else 0
            open_ended = ("max" in key and (("weight" in key and v >= 400) or ("age" in key and v >= 110)))
            if open_ended or (decimals >= 2 and float(v) not in source_numbers):
                out.append(Finding(iid, c["criterion_id"], "invented_boundary", "error",
                                   f"{path} = {_fmt(v)} looks like a made-up bound (the PDF says '<', '>' or 'and older').",
                                   page=page, suggestion="express it as an operator (_lt / _gte / _gt / _lte) and no upper limit"))
            elif float(v) not in source_numbers and key not in ("page", "vials"):
                out.append(Finding(iid, c["criterion_id"], "number_not_in_pdf", "info",
                                   f"{path} = {_fmt(v)} does not appear in the PDF (derived or invented?).",
                                   page=page, suggestion="confirm it is derived from PDF text"))
    return out


# ------------------------------------------------------------------ 4. completeness (possible omissions)
_MARKER = re.compile(r"^\s*(?:\d{1,2}\.|[a-z]\.|[ivx]{1,4}\.|\u2022|(?:o|-)(?=\s|$)|Criteria\s*#\d+|Exclusion\s*#\d+)\s*(.*)$", re.I)
_MARKER_ONLY = re.compile(r"^\s*(?:\u2022|o|-|Criteria\s*#\d+|Exclusion\s*#\d+)\s*$", re.I)  # text is on the next line(s)
_STOP = re.compile(r"^\s*(Covered Doses|Coverage Period|Coverage Duration|ICD-10|Body Weight|Dose$|Number of Vials|Initial$|"
                   r"Reauthorization|Meets medical necessity|Approval Duration|Back to top|Does the member)", re.I)


_END_MARKER = re.compile(
    r"^\s*(References:?|Background|Applicable Codes|Coding Information|APPENDIX|Review History|Policy History.*|Revision Details|"
    r"Clinical Evidence|Benefit Considerations|Provider Claim Codes|Medical Terms|Disclaimer|Instructions for Use|"
    r"Diagnosis Code|HCPCS Code)\s*$", re.I)


def indication_slice(indication_name: str, all_names: list[str], pt: PolicyText) -> str:
    """The PDF text for one indication: from its heading to the next indication's heading or the first back-matter
    heading (References, Applicable Codes, Review History ...), whichever comes first. The heading used is the LAST
    line that is exactly the indication name before that back matter, because the first is often a list of conditions.
    Falls back to the whole document when no heading is found (then the completeness check is skipped for it)."""
    lines = pt.full_text.split("\n")
    offsets, pos = [], 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln) + 1
    strip = lambda t: norm(re.sub(r"\([^)]*\)", " ", t))  # "Rheumatoid Arthritis (RA)" == "Rheumatoid Arthritis"
    heads = {n: [offsets[i] for i, ln in enumerate(lines) if strip(ln) and strip(ln) == strip(n)] for n in all_names}
    first_head = min((h[0] for h in heads.values() if h), default=None)
    if first_head is None or not heads.get(indication_name):
        return pt.full_text
    markers = [offsets[i] for i, ln in enumerate(lines) if _END_MARKER.match(ln) and offsets[i] > first_head]
    cutoff = markers[0] if markers else len(pt.full_text)
    before = [h for h in heads[indication_name] if h < cutoff]
    if not before:
        return pt.full_text
    start = before[-1]
    later = sorted(h[-1 if False else 0] for n, hs in heads.items() if n != indication_name
                   for h in [[x for x in hs if start < x < cutoff]] if h)
    return pt.full_text[start:(later[0] if later else cutoff)]


# Lines that are about duration or routing, not criteria: durations live in auth_duration_*, routing in benefit_routing.
_NOT_A_CRITERION = re.compile(r"authorization (will be issued|is for)|approve for \d|site of care|related (commercial|community) policy", re.I)


def source_items(slice_text: str) -> list[str]:
    """Numbered / lettered / bulleted items of the PDF slice, each joined with its wrapped continuation lines."""
    items, cur = [], None
    for ln in slice_text.split("\n"):
        lead_in = ln.strip().endswith(":") and len(norm(ln).split()) <= 14  # "... all of the following:" introduces a list
        if _STOP.match(ln) or _NOT_A_CRITERION.search(ln) or lead_in:
            if cur:
                items.append(cur)
            cur = None
            continue
        m = _MARKER.match(ln)
        if m and (m.group(1).strip() or _MARKER_ONLY.match(ln)):
            if cur:
                items.append(cur)
            cur = m.group(1).strip()
        elif cur is not None and ln.strip():
            cur = (cur + " " + ln.strip()).strip()
    if cur:
        items.append(cur)
    # lead-ins such as "Meets ONE of the following:" introduce a list; they are not criteria themselves
    return [it for it in items if len(norm(it).split()) >= 4 and not (it.rstrip().endswith(":") and len(norm(it).split()) <= 10)]


def check_completeness(indication: dict, slice_text: str) -> list[Finding]:
    out = []
    iid = indication["indication_id"]
    pool = [set(norm(c["description"] + " " + str(c.get("parameters", {}))).split()) for _p, c in criteria_of(indication)]
    for item in source_items(slice_text):
        toks = set(norm(item).split())
        if not toks:
            continue
        best = max((len(toks & p) / len(toks) for p in pool), default=0.0)
        if best < 0.5:
            # heuristic: only a very low overlap is a warning, the rest is "info" (my thresholds, not from a file)
            out.append(Finding(iid, None, "possibly_missing", "warning" if best < 0.25 else "info",
                               f"a numbered/bulleted item in the PDF is not clearly represented by any criterion (best overlap {best:.2f}).",
                               evidence=item[:240], suggestion="check whether a criterion is missing"))
    return out


# ------------------------------------------------------------------ everything together
def review(record: dict, document) -> list[Finding]:
    pt = PolicyText(document)
    names = [i["indication_name"] for i in record["indications"]]
    findings: list[Finding] = []
    for ind in record["indications"]:
        sl = indication_slice(ind["indication_name"], names, pt)
        findings += check_pages(ind, pt, slice_pages(sl, pt)) + check_verbatim(ind, pt) + check_numbers(ind, pt)
        if sl != pt.full_text:  # a whole-document "slice" means the heading was not found: skip rather than guess
            findings += check_completeness(ind, sl)
    return findings
