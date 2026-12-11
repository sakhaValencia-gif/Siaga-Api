import numpy as np
from joblib import Parallel, delayed
K = 3

def pemisah_terbaik(X, C, bobot, fitur, min_daun):
    terbaik = None
    for j in fitur:
        urut = np.argsort(X[:, j], kind="stable")
        xs = X[urut, j]
        kum = np.cumsum(C[urut], axis=0)
        kiri = kum[:-1]
        kanan = kum[-1] - kiri

        sah = (xs[:-1] < xs[1:]) & (kiri.sum(1) >= min_daun) & (kanan.sum(1) >= min_daun)
        if not sah.any():
            continue
        wk, wr = kiri * bobot, kanan * bobot
        sk, sr = wk.sum(1), wr.sum(1)
        impurity = np.full(len(kiri), np.inf)
        impurity[sah] = (sk - (wk ** 2).sum(1) / np.where(sah, sk, 1))[sah] + (sr - (wr ** 2).sum(1) / np.where(sah, sr, 1))[sah]

        i = int(impurity.argmin())
        if terbaik is None or impurity[i] < terbaik[0]:
            ambang = (xs[i] + xs[i + 1]) / 2
            if ambang >= xs[i + 1]:
                ambang = xs[i]
            terbaik = (float(impurity[i]), int(j), float(ambang))
    return terbaik

class PohonKeputusan:

    def __init__(self, bobot, max_depth=None, min_daun=1, m=None, rng=None):
        self.bobot, self.max_depth, self.min_daun, self.m = bobot, max_depth, min_daun, m
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def latih(self, X, C):
        self.m = self.m or X.shape[1]
        self.penting = np.zeros(X.shape[1])
        self.dalam = 0
        self._f, self._a, self._ki, self._ka, self._kelas = [], [], [], [], []
        self._bangun(X, C, 0)
        self.fitur, self.ambang, self.kiri, self.kanan, self.kelas = (
            np.array(a) for a in (self._f, self._a, self._ki, self._ka, self._kelas))
        del self._f, self._a, self._ki, self._ka, self._kelas
        return self

    def _bangun(self, X, C, kedalaman):
        nilai = C.sum(0) * self.bobot
        simpul = len(self._f)
        self._f.append(-1)
        self._a.append(0.0)
        self._ki.append(-1)
        self._ka.append(-1)
        self._kelas.append(int(nilai.argmax()))
        self.dalam = max(self.dalam, kedalaman)

        basis = ((nilai > 0).sum() == 1
                 or (self.max_depth is not None and kedalaman >= self.max_depth)
                 or C.sum() < 2 * self.min_daun)
        if basis:
            return simpul

        acak = self.rng.permutation(X.shape[1])
        pisah = (pemisah_terbaik(X, C, self.bobot, acak[:self.m], self.min_daun)
                 or pemisah_terbaik(X, C, self.bobot, acak[self.m:], self.min_daun))
        if pisah is None:
            return simpul
        impurity, j, ambang = pisah

        ke_kiri = X[:, j] <= ambang
        total = nilai.sum()
        self.penting[j] += (total - (nilai ** 2).sum() / total) - impurity
        self._f[simpul], self._a[simpul] = j, ambang

        self._ki[simpul] = self._bangun(X[ke_kiri], C[ke_kiri], kedalaman + 1)
        self._ka[simpul] = self._bangun(X[~ke_kiri], C[~ke_kiri], kedalaman + 1)
        return simpul

    def prediksi(self, X):
        node = np.zeros(len(X), dtype=int)
        aktif = self.fitur[node] >= 0
        while aktif.any():
            n = node[aktif]
            ke_kiri = X[aktif, self.fitur[n]] <= self.ambang[n]
            node[aktif] = np.where(ke_kiri, self.kiri[n], self.kanan[n])
            aktif = self.fitur[node] >= 0
        return self.kelas[node]

def _latih_satu_pohon(X, y, bobot, max_depth, min_daun, m, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    muncul = np.bincount(rng.integers(0, n, n), minlength=n)
    pakai = np.flatnonzero(muncul)
    C = np.eye(K)[y[pakai]] * muncul[pakai, None]
    return PohonKeputusan(bobot, max_depth, min_daun, m, rng).latih(X[pakai], C)


class RandomForestSendiri:
    def __init__(self, n_pohon=100, max_depth=None, min_daun=1, seed=42, n_jobs=-1):
        self.n_pohon, self.max_depth, self.min_daun = n_pohon, max_depth, min_daun
        self.seed, self.n_jobs = seed, n_jobs

    def latih(self, X, y):
        X = np.ascontiguousarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        m = int(np.sqrt(X.shape[1]))
        bobot = len(y) / (K * np.maximum(np.bincount(y, minlength=K), 1))
        benih = np.random.SeedSequence(self.seed).generate_state(self.n_pohon)
        self.pohon = Parallel(n_jobs=self.n_jobs)(
            delayed(_latih_satu_pohon)(X, y, bobot, self.max_depth, self.min_daun, m, int(s)) for s in benih)
        penting = np.array([p.penting / max(p.penting.sum(), 1e-12) for p in self.pohon])
        self.feature_importances_ = penting.mean(0)
        return self

    def prediksi(self, X):
        X = np.ascontiguousarray(X, dtype=float)
        suara = np.zeros((len(X), K), dtype=int)
        baris = np.arange(len(X))
        for p in self.pohon:
            suara[baris, p.prediksi(X)] += 1
        return suara.argmax(1)
