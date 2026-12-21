from pathlib import Path
import numpy as np


class BoostedTrees:
    """Evaluate all numeric XGBoost trees in parallel."""
    def __init__(self, folder, features):
        with np.load(Path(folder) / "xgb.npz") as data:
            if data["features"].tolist() != list(features):
                raise ValueError("Urutan fitur XGBoost berbeda")
            self.left, self.right, self.feature, self.value, self.bias, self.depth = (
                data[k] for k in ("left", "right", "feature", "value", "bias", "depth")
            )

    def predict(self, rows):
        x = np.asarray(rows, dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError("Fitur XGBoost tidak lengkap")
        tree = np.arange(len(self.left))
        node = np.zeros((len(x), len(tree)), dtype=np.int32)
        for _ in range(int(self.depth)):
            below = x[np.arange(len(x))[:, None], self.feature[tree, node]] < self.value[tree, node]
            node = np.where(below, self.left[tree, node], self.right[tree, node])
        leaves = self.value[tree, node].reshape(len(x), -1, 3)
        scores = np.broadcast_to(self.bias, (len(x), 3)).copy()
        for group in leaves.transpose(1, 0, 2):
            scores += group
        return scores.argmax(axis=1)
