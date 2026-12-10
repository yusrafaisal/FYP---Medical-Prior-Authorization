"""Canonical rule-record schema.

Keeps the recursive ALL/ANY tree shape that already held up across every
sampled record (see the schema survey): every node is either a group or a
leaf criterion. Adds one new node type, SELECT_BY, for branch-and-exception
structures like Humana's Part B vs Part D step therapy -- forcing that into
a plain ANY group was losing the fact that the branches are mutually
exclusive by benefit part, not interchangeable options a reviewer picks.

criterion_type / criticality enums are the current code's values plus what
was actually observed across real records (e.g. required_concomitant_therapy).
TODO(Yusra): reconcile against the SDS's 10 types once that document is
available -- see CLAUDE.md "Schema decisions".
"""
from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, field_validator, model_validator

CRITERION_TYPES = [
    "diagnosis",
    "step_therapy",
    "prior_biologic_exposure",
    "currently_on_drug",
    "combination_exclusion",
    "prescriber_specialty",
    "attestation",
    "dosing_per_fda_label",
    "positive_clinical_response",
    "age_requirement",
    "screening_or_lab",
    "procedure_requirement",
    "required_concomitant_therapy",
    "other",  # verbatim text + source span, always flagged for human review
]

CRITICALITY_VALUES = ["critical", "supporting"]

TIER_VALUES = ["proven", "medically_necessary"]
PHASE_VALUES = ["initial", "continuation"]


class SourceRef(BaseModel):
    page: int | None = None
    section: str | None = None
    policy: str | None = None


class IcdCodeEntry(BaseModel):
    code: str
    description: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_plain_string(cls, v):
        # Real generated records use both {"code": "...", "description": "..."}
        # and a plain string -- accept either rather than rejecting the
        # richer shape some extractions already produce.
        if isinstance(v, str):
            return {"code": v}
        return v


class CriterionNode(BaseModel):
    node_type: Literal["criterion"] = "criterion"
    criterion_id: str
    criterion_type: str
    description: str
    criticality: Literal["critical", "supporting"]
    parameters: dict = Field(default_factory=dict)
    chart_fact_key: str | None = None
    fhir_resource_hint: str | None = None
    documentation_examples: list[str] = Field(default_factory=list)
    source: SourceRef = Field(default_factory=SourceRef)

    @field_validator("parameters", mode="before")
    @classmethod
    def _null_parameters_to_empty_dict(cls, v):
        return {} if v is None else v

    @field_validator("criterion_type")
    @classmethod
    def _check_criterion_type(cls, v: str) -> str:
        if v not in CRITERION_TYPES:
            raise ValueError(
                f"criterion_type {v!r} is not in the canonical enum {CRITERION_TYPES}. "
                "If this is a genuinely new pattern, use 'other' and flag it for review "
                "rather than inventing a new type inline."
            )
        return v


class GroupNode(BaseModel):
    node_type: Literal["group"] = "group"
    operator: Literal["ALL", "ANY"]
    label: str | None = None
    children: list["TreeNode"]


class SelectByNode(BaseModel):
    """A branch selector: exactly one branch applies, chosen by the value of
    selector_key (e.g. benefit_part = "part_b" vs "part_d"), not an ANY-group
    where a reviewer could pick whichever branch is more convenient."""
    node_type: Literal["select_by"] = "select_by"
    selector_key: str
    branches: dict[str, "TreeNode"]
    default_branch: str | None = None
    notes: str | None = None


TreeNode = Annotated[
    Union[CriterionNode, GroupNode, SelectByNode],
    Field(discriminator="node_type"),
]
GroupNode.model_rebuild()
SelectByNode.model_rebuild()


class CriteriaSet(BaseModel):
    tier: str | None
    therapy_phase: str | None
    auth_duration_months: int | None = None
    auth_duration_unit: Literal["months", "plan_year", "dose_count", "weeks"] | None = None
    auth_duration_doses: int | None = None
    auth_duration_weeks: int | None = None
    root: TreeNode


class Indication(BaseModel):
    indication_id: str
    indication_name: str
    coverage_status: str
    icd10_codes: list[IcdCodeEntry] = Field(default_factory=list)
    prescriber_specialties_accepted: list[str] = Field(default_factory=list)
    criteria_sets: list[CriteriaSet] = Field(default_factory=list)

    @field_validator("icd10_codes", "prescriber_specialties_accepted", mode="before")
    @classmethod
    def _null_list_to_empty(cls, v):
        return [] if v is None else v


def iter_criterion_nodes(node: "TreeNode"):
    """Depth-first walk yielding every CriterionNode under node (inclusive)."""
    if isinstance(node, CriterionNode):
        yield node
    elif isinstance(node, GroupNode):
        for child in node.children:
            yield from iter_criterion_nodes(child)
    elif isinstance(node, SelectByNode):
        for branch in node.branches.values():
            yield from iter_criterion_nodes(branch)


def iter_group_nodes(node: "TreeNode"):
    """Depth-first walk yielding every GroupNode under node (inclusive)."""
    if isinstance(node, GroupNode):
        yield node
        for child in node.children:
            yield from iter_group_nodes(child)
    elif isinstance(node, SelectByNode):
        for branch in node.branches.values():
            yield from iter_group_nodes(branch)
