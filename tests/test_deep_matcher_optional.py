import pytest

pytest.importorskip("torch", reason="deep matcher optional; torch not installed")


def test_deep_matcher_lears_separable_features() -> None:
    from entity_resolution.deep_matcher import DeepMatcher

    X = [[1.0, 1.0] if y == 1 else [0.0, 0.0] for y in [1, 0] * 30]
    y = [1, 0] * 30
    m = DeepMatcher(in_features=2, epochs=600, lr=5e-3).fit(X, y)
    preds = m.predict_proba([[1.0, 1.0], [0.0, 0.0]])
    assert preds[0] > 0.6 and preds[1] < 0.4
