import pytest
from pydantic import ValidationError

from pipeline.schema import (
    CriteriaSet,
    CriterionNode,
    GroupNode,
    Indication,
    SelectByNode,
    iter_criterion_nodes,
)


def _leaf(criterion_id="c1", criterion_type="diagnosis", criticality="critical"):
    return CriterionNode(
        criterion_id=criterion_id,
        criterion_type=criterion_type,
        description="Patient has condition X.",
        criticality=criticality,
    )


def test_criterion_node_accepts_canonical_type():
    node = _leaf()
    assert node.node_type == "criterion"


def test_criterion_node_rejects_unknown_type():
    with pytest.raises(ValidationError):
        _leaf(criterion_type="made_up_type")


def test_group_node_nests_criteria():
    group = GroupNode(operator="ALL", children=[_leaf("c1"), _leaf("c2")])
    assert len(group.children) == 2
    assert all(isinstance(c, CriterionNode) for c in group.children)


def test_group_node_nests_groups_recursively():
    inner = GroupNode(operator="ANY", children=[_leaf("c1"), _leaf("c2")])
    outer = GroupNode(operator="ALL", children=[inner, _leaf("c3")])
    assert isinstance(outer.children[0], GroupNode)
    assert isinstance(outer.children[1], CriterionNode)


def test_select_by_node_branches():
    node = SelectByNode(
        selector_key="benefit_part",
        branches={
            "part_b": _leaf("b1"),
            "part_d": GroupNode(operator="ANY", children=[_leaf("d1"), _leaf("d2")]),
        },
    )
    assert node.node_type == "select_by"
    assert isinstance(node.branches["part_d"], GroupNode)


def test_iter_criterion_nodes_walks_groups():
    group = GroupNode(operator="ALL", children=[_leaf("c1"), _leaf("c2")])
    ids = [c.criterion_id for c in iter_criterion_nodes(group)]
    assert ids == ["c1", "c2"]


def test_iter_criterion_nodes_walks_select_by():
    node = SelectByNode(
        selector_key="benefit_part",
        branches={"part_b": _leaf("b1"), "part_d": _leaf("d1")},
    )
    ids = {c.criterion_id for c in iter_criterion_nodes(node)}
    assert ids == {"b1", "d1"}


def test_iter_criterion_nodes_walks_nested_mixed_tree():
    tree = GroupNode(
        operator="ALL",
        children=[
            _leaf("top1"),
            SelectByNode(
                selector_key="benefit_part",
                branches={
                    "part_b": _leaf("b1"),
                    "part_d": GroupNode(operator="ANY", children=[_leaf("d1"), _leaf("d2")]),
                },
            ),
        ],
    )
    ids = {c.criterion_id for c in iter_criterion_nodes(tree)}
    assert ids == {"top1", "b1", "d1", "d2"}


def test_criteria_set_requires_root():
    with pytest.raises(ValidationError):
        CriteriaSet(tier="medically_necessary", therapy_phase="initial")


def test_criteria_set_valid():
    cs = CriteriaSet(
        tier="medically_necessary",
        therapy_phase="initial",
        auth_duration_unit="plan_year",
        root=_leaf(),
    )
    assert cs.auth_duration_months is None


def test_indication_defaults():
    ind = Indication(indication_id="ra", indication_name="Rheumatoid Arthritis", coverage_status="addressed")
    assert ind.criteria_sets == []
    assert ind.icd10_codes == []
