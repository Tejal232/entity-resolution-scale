"""Optional learned embedding matcher (stretch goal).

Torch is intentionally NOT a hard dependency: the core pipeline is NumPy-only.
This module fails loudly at construction time when torch is missing so CI on a
torch-less box can ``pytest.importorskip("torch")`` and skip cleanly.
"""

from __future__ import annotations

from collections.abc import Sequence

from entity_resolution.features import FEATURE_NAMES
from entity_resolution.schema import Record


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


class DeepMatcher:
    """Small MLP over the engineered similarity features, trained with torch.

    Rationale (docs/architecture.md): captures non-linear feature interactions
    (e.g. high Jaro + equal numeric but different tokens) that the linear
    matcher cannot; only worth the complexity once labelled data > ~2k pairs.
    """

    def __init__(self, in_features: int = len(FEATURE_NAMES), hidden: int = 32, lr: float = 1e-3,
                 epochs: int = 50, seed: int = 0):
        import torch  # noqa: PLC0415 - guarded import is the whole point

        torch.manual_seed(seed)
        self._torch = torch
        self.model = torch.nn.Sequential(
            torch.nn.Linear(in_features, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, 1),
        )
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.epochs = epochs

    def fit(self, X: "Sequence[Sequence[float]]", y: "Sequence[int]") -> "DeepMatcher":  # noqa: F821
        torch = self._torch
        Xt = torch.tensor(list(X), dtype=torch.float32)
        yt = torch.tensor(list(y), dtype=torch.float32).unsqueeze(1)
        self.model.train()
        for _ in range(self.epochs):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(self.model(Xt), yt)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        return self

    def predict_proba(self, X: "Sequence[Sequence[float]]") -> list[float]:  # noqa: F821
        torch = self._torch
        self.model.eval()
        with torch.no_grad():
            out = torch.sigmoid(self.model(torch.tensor(list(X), dtype=torch.float32)))
        return [float(v) for v in out.squeeze(1)]


def pair_to_vector(left: Record, right: Record, text_field: str = "name") -> list[float]:
    from entity_resolution.features import feature_matrix

    return feature_matrix([(left, right)], text_field=text_field)[0].tolist()
