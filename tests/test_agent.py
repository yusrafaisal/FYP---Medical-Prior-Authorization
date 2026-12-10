"""Tests for the verify-and-fix agent loop (pipeline/agent.py + orchestrate.refine_indication).
A scripted fake model, no API key, no cost."""
import copy

from pipeline import agent, llm_client, orchestrate
from tests.test_orchestrate_flow import FakeLLM, PDF, _leaf, _repaired


def _res():
    return llm_client.LLMResult(content="", model="fake", prompt_tokens=100, completion_tokens=50, finish_reason="stop")


class AgentFake(FakeLLM):
    """verify_script: list of defect-lists returned by successive agent_verify calls.
    fix_candidates: list of raw dicts returned by successive agent_fix calls."""
    def __init__(self, verify_script, fix_candidates=(), extraction=None):
        super().__init__(extraction=extraction if extraction is not None else _repaired())
        self.verify_script = list(verify_script)
        self.fix_candidates = list(fix_candidates)

    def call_json(self, system, user, model, max_tokens=4096, context="", retries=2):
        if context == "agent_verify":
            self.contexts.append(context)
            return {"defects": self.verify_script.pop(0) if self.verify_script else []}, _res()
        if context == "agent_fix":
            self.contexts.append(context)
            return copy.deepcopy(self.fix_candidates.pop(0)), _res()
        return super().call_json(system, user, model, max_tokens, context, retries)


DEFECT = {"kind": "dropped_alternative", "quote": "Unable to take NSAIDs due to history of GI bleed",
          "criterion_id": "gi_bleed", "detail": "keep the GI bleed alternative"}


def _fixed():
    fixed = _repaired()
    fixed["criteria_sets"][0]["root"]["children"][1]["children"].append(
        _leaf("nsaid_contra", "Contraindication to NSAIDs", "other", "Unable to take NSAIDs due to history of GI bleed"))
    return fixed


def _run(monkeypatch, fake, **kw):
    monkeypatch.setattr(llm_client, "call_json", fake.call_json)
    result = orchestrate.extract_document(PDF, "blue_shield", model="fake", gap_check=True, max_workers=1, **kw)
    return result.indications[0]


def test_clean_draft_costs_one_verify_and_no_fix(monkeypatch):
    fake = AgentFake(verify_script=[[]])
    ind = _run(monkeypatch, fake, agent_rounds=2)
    assert fake.contexts.count("agent_verify") == 2   # one per discovered indication in the fake
    assert "agent_fix" not in fake.contexts
    assert ind.agent_unresolved == []


def test_defect_is_fixed_then_verified_clean(monkeypatch):
    fake = AgentFake(verify_script=[[DEFECT], []], fix_candidates=[_fixed()])
    ind = _run(monkeypatch, fake, agent_rounds=2)
    assert "agent_fix" in fake.contexts
    assert any("agent fix round 1 applied" in n for n in ind.auto_filled)
    ids = [c["criterion_id"] for c in _walk(ind.raw)]
    assert "nsaid_contra" in ids
    assert ind.agent_unresolved == []
    # the new criterion got a real page from its quote
    new = [c for c in _walk(ind.raw) if c["criterion_id"] == "nsaid_contra"][0]
    assert new["source"]["page"] is not None


def _walk(raw):
    from pipeline import normalize
    for cs in raw["criteria_sets"]:
        yield from normalize._walk(cs["root"])


def test_fix_that_loses_criteria_is_rejected_and_defect_is_reported(monkeypatch):
    shrunk = _repaired()
    shrunk["criteria_sets"][0]["root"]["children"].pop(0)
    fake = AgentFake(verify_script=[[DEFECT]], fix_candidates=[shrunk])
    ind = _run(monkeypatch, fake, agent_rounds=2)
    assert any("agent fix rejected" in n for n in ind.auto_filled)
    assert len(ind.agent_unresolved) == 1 and "GI bleed" in ind.agent_unresolved[0]


def test_fix_that_makes_things_worse_is_reverted(monkeypatch):
    fake = AgentFake(verify_script=[[DEFECT], [DEFECT, dict(DEFECT, kind="missing")]], fix_candidates=[_fixed()])
    ind = _run(monkeypatch, fake, agent_rounds=2)
    assert any("reverted" in n for n in ind.auto_filled)
    assert "nsaid_contra" not in [c["criterion_id"] for c in _walk(ind.raw)]
    assert len(ind.agent_unresolved) == 1


def test_budget_stops_the_agent(monkeypatch):
    fake = AgentFake(verify_script=[[DEFECT]], fix_candidates=[_fixed()])
    budget = agent.Budget(0.0)  # already exceeded
    ind = _run(monkeypatch, fake, agent_rounds=2, budget=budget)
    assert "agent_verify" not in fake.contexts
    assert any("budget reached" in n for n in ind.auto_filled)


def test_max_fix_rounds_is_respected(monkeypatch):
    fake = AgentFake(verify_script=[[DEFECT], [DEFECT], [DEFECT]],
                     fix_candidates=[_fixed(), _fixed(), _fixed()])
    _run(monkeypatch, fake, agent_rounds=1)
    assert fake.contexts.count("agent_fix") <= 2   # 1 per indication at most (2 indications in the fake)


def test_audit_flags_missing_item_and_missing_number():
    source = "1.\nPrescribed by a rheumatologist\n2.\nDose not to exceed 450 mg every 4 weeks\n"
    raw = {"criteria_sets": [{"root": {"node_type": "group", "operator": "ALL", "label": "x", "children": [
        _leaf("p", "Prescribed by a rheumatologist", "prescriber_specialty", "x")]}}]}
    hints = agent.audit(source, raw)
    assert any("450" in h for h in hints)
    assert not any("rheumatologist" in h for h in hints)


def test_split_source_items_handles_marker_on_own_line():
    items = agent.split_source_items("Initial:\n1.\nAge 18 or older\n2.\nHas condition X\nCovered Doses:\nNot to exceed 5 mg\n")
    assert "Age 18 or older" in items and "Has condition X" in items
    assert any(i.startswith("Covered Doses") and "5 mg" in i for i in items)


def test_routing_fix_is_rejected_if_it_empties_a_field(monkeypatch):
    gate = {"routing_notes": "keep me", "billing_requirements": ["HCPCS and NDC"]}
    bad = {"defects": [{"quote": "q", "detail": "d"}], "corrected": {"routing_notes": "", "billing_requirements": ["HCPCS and NDC"]}}
    monkeypatch.setattr(llm_client, "call_json", lambda *a, **k: (bad, _res()))
    out = agent.refine_routing("text", gate, "fake", None)
    assert out.raw == gate and not out.changed and out.unresolved


def test_routing_fix_is_applied_when_safe(monkeypatch):
    gate = {"routing_notes": "keep me", "site_of_care_criteria": [{"text": "a", "one_of": []}]}
    good = {"defects": [{"quote": "q", "detail": "nesting lost"}],
            "corrected": {"routing_notes": "keep me", "site_of_care_criteria": [{"text": "a", "one_of": ["b", "c"]}]}}
    monkeypatch.setattr(llm_client, "call_json", lambda *a, **k: (good, _res()))
    out = agent.refine_routing("text", gate, "fake", None)
    assert out.changed and out.raw["site_of_care_criteria"][0]["one_of"] == ["b", "c"]


def test_budget_accumulates():
    b = agent.Budget(0.001)
    assert not b.exceeded()
    b.add(1_000_000, 0)
    assert b.exceeded()


def test_route_and_lab_vocabulary_normalized():
    from pipeline import normalize
    raw = {"criteria_sets": [{"root": {"node_type": "group", "operator": "ALL", "label": "x", "children": [
        _leaf("d", "dose", "dosing_per_fda_label", "q") | {"parameters": {"route": "subcutaneous injection"}},
        _leaf("l", "lab", "screening_or_lab", "q") | {"parameters": {"min_value": 30, "units": "IU/mL"}}]}}]}
    normalize.normalize_raw(raw)
    d, l = raw["criteria_sets"][0]["root"]["children"]
    assert d["parameters"]["route"] == "subcutaneous"
    assert l["parameters"] == {"value_min": 30, "unit": "IU/mL"}
