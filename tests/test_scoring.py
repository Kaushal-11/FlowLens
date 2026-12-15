import pytest

from src.agent.scoring import check_weights, quadrant, rank, sensitivity

W = {"business_impact": 0.35, "feasibility": 0.30, "user_value": 0.20, "scalability": 0.15}


def _uc(i, title):
    return {"id": i, "title": title}


def _score(i, bi, fe, sc, uv):
    return {"id": i, "business_impact": bi, "feasibility": fe, "scalability": sc,
            "user_value": uv, "rationale": {}}


def test_weights_must_sum_to_one():
    with pytest.raises(ValueError):
        check_weights({**W, "feasibility": 0.5})


def test_rank_orders_by_weighted_score():
    df = rank([_uc("A", "a"), _uc("B", "b")],
              [_score("A", 2, 2, 2, 2), _score("B", 5, 4, 3, 4)], W)
    assert list(df["id"]) == ["B", "A"]
    assert df.loc[0, "weighted_score"] == round(5 * .35 + 4 * .30 + 3 * .15 + 4 * .20, 2)
    assert df.loc[0, "quadrant"] == "Quick win"


def test_quadrants():
    assert quadrant(5, 2) == "Strategic bet"
    assert quadrant(2, 5) == "Fill-in"
    assert quadrant(3, 3) == "Deprioritise"


def test_sensitivity_runs():
    df = rank([_uc("A", "a"), _uc("B", "b")],
              [_score("A", 5, 1, 1, 1), _score("B", 1, 5, 5, 5)], W)
    s = sensitivity(df, W)
    assert len(s) == 8 and set(s["top_use_case"]) <= {"a", "b"}
