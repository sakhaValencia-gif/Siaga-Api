from pathlib import Path
import json
import numpy as np

class ForestInference:
    def __init__(self, directory):
        directory=Path(directory)
        self.meta=json.loads((directory/"metadata.json").read_text(encoding="utf8"))
        self.features=self.meta["features"]
        with np.load(directory/"rf_refit.npz",allow_pickle=False) as z:
            self.offsets=z["offsets"]
            self.arrays={k:z[k] for k in ("fitur","ambang","kiri","kanan","kelas")}

    def predict(self, matrix):
        X=np.asarray(matrix,dtype=float)
        if X.ndim!=2 or X.shape[1]!=len(self.features) or not np.isfinite(X).all():
            raise ValueError("Input harus 13 fitur numerik dan terbatas.")
        votes=np.zeros((len(X),len(self.meta["classes"])),dtype=int)
        rows=np.arange(len(X))
        for a,b in zip(self.offsets[:-1],self.offsets[1:]):
            t={k:v[a:b] for k,v in self.arrays.items()}
            node=np.zeros(len(X),dtype=int)
            active=t["fitur"][node]>=0
            while active.any():
                n=node[active]
                left=X[active,t["fitur"][n]]<=t["ambang"][n]
                node[active]=np.where(left,t["kiri"][n],t["kanan"][n])
                active=t["fitur"][node]>=0
            votes[rows,t["kelas"][node]]+=1
        return votes.argmax(axis=1), votes
