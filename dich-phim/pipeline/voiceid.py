"""Nhan dang giong nhan vat (chay tren may, mien phi).
- Moi cau thoai -> "van tay giong" 192 chieu bang model CAM++ (3D-Speaker, tieng Trung + Anh) qua onnxruntime.
- Gom cac cau co giong giong nhau thanh nhom G1, G2... (cung nhom = rat co the cung mot nguoi).
- Ho so giong cho ca bo phim: luu van tay trung binh cua tung nhan vat -> tap sau tu nhan ra.
Khong co model / onnxruntime bi chan -> available() = False, app quay ve cach cu."""
import json
import wave
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parent.parent / "models" / "speaker_campplus.onnx"
SR = 16000
MIN_DUR = 0.5          # cau ngan hon -> van tay khong dang tin, bo qua
MERGE_SIM = 0.40      # gop 2 nhom khi do giong trung binh (cosine) >= nguong nay
PROFILE_SIM = 0.50     # nhom khop ho so giong cua bo phim khi do giong >= nguong nay
_sess = None


def available() -> bool:
    if not MODEL.exists():
        return False
    try:
        _session()
        return True
    except Exception:
        return False


def _session():
    global _sess
    if _sess is None:
        import onnxruntime as ort
        _sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    return _sess


def _mel_banks(n_fft=512, n_mels=80, low=20.0, high=SR / 2):
    """Bo loc mel kieu Kaldi (tam giac tren thang mel)."""
    mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    lo, hi = mel(low), mel(high)
    centers = np.linspace(lo, hi, n_mels + 2)
    freqs = np.arange(n_fft // 2) * SR / n_fft
    m = mel(freqs)
    banks = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for k in range(n_mels):
        l, c, r = centers[k], centers[k + 1], centers[k + 2]
        up = (m - l) / (c - l)
        down = (r - m) / (r - c)
        banks[k, :n_fft // 2] = np.maximum(0.0, np.minimum(up, down))
    return banks


_BANKS = None
_WIN = None


def fbank(x: np.ndarray) -> np.ndarray:
    """Fbank 80 chieu giong torchaudio.compliance.kaldi.fbank (25 ms / 10 ms, povey, dither=0)."""
    global _BANKS, _WIN
    if _BANKS is None:
        _BANKS = _mel_banks()
        _WIN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 399)) ** 0.85
    n = 1 + (len(x) - 400) // 160
    if n < 1:
        return np.zeros((0, 80), dtype=np.float32)
    idx = np.arange(400)[None, :] + 160 * np.arange(n)[:, None]
    fr = x[idx].astype(np.float64)
    fr = fr - fr.mean(axis=1, keepdims=True)
    fr = np.concatenate([fr[:, :1] * (1 - 0.97), fr[:, 1:] - 0.97 * fr[:, :-1]], axis=1)
    fr = fr * _WIN
    spec = np.abs(np.fft.rfft(fr, 512)) ** 2
    feat = np.log(np.maximum(spec @ _BANKS.T, np.finfo(np.float32).eps))
    return feat.astype(np.float32)


def _load(wav16):
    with wave.open(str(wav16), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def embed(x: np.ndarray):
    f = fbank(x)
    if len(f) < 20:
        return None
    f = f - f.mean(axis=0, keepdims=True)  # global-mean
    e = _session().run(None, {"x": f[None]})[0][0]
    return e / (np.linalg.norm(e) + 1e-9)


def embed_segments(wav16, segs, cb=None):
    """Tra ve {chi_so_cau: van_tay} cho cac cau du dai."""
    x = _load(wav16)
    out = {}
    for i, s in enumerate(segs):
        if s["end"] - s["start"] >= MIN_DUR:
            e = embed(x[int(s["start"] * SR):int(s["end"] * SR)])
            if e is not None:
                out[i] = e
        if cb and i % 20 == 0:
            cb(i / len(segs), f"Lấy vân tay giọng {i}/{len(segs)} câu...")
    return out


def cluster(embs: dict):
    """Gom nhom kieu agglomerative (lien ket trung binh, cosine). Tra ve {i: "G1"...} xep theo so cau giam dan."""
    keys = list(embs)
    if not keys:
        return {}
    E = np.stack([embs[k] for k in keys])
    groups = [[n] for n in range(len(keys))]
    S = E @ E.T
    while len(groups) > 1:
        best, pair = -1.0, None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                sim = S[np.ix_(groups[a], groups[b])].mean()
                if sim > best:
                    best, pair = sim, (a, b)
        if best < MERGE_SIM:
            break
        a, b = pair
        groups[a] += groups.pop(b)
    groups.sort(key=len, reverse=True)
    return {keys[n]: f"G{g + 1}" for g, grp in enumerate(groups) for n in grp}


def centroids(embs: dict, labels: dict):
    out = {}
    for i, lab in labels.items():
        out.setdefault(lab, []).append(embs[i])
    return {lab: (lambda m: m / (np.linalg.norm(m) + 1e-9))(np.mean(v, axis=0)) for lab, v in out.items()}


# ---------------- Ho so giong cho ca bo phim ----------------
def load_profiles(path):
    p = Path(path)
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return {k: {**v, "emb": np.array(v["emb"], dtype=np.float32)} for k, v in d.items()}


def match_profiles(cents: dict, profiles: dict):
    """{nhom: (ten_nhan_vat, do_giong)} cho cac nhom khop ho so da luu."""
    out = {}
    for lab, c in cents.items():
        best = max(((name, float(c @ p["emb"])) for name, p in profiles.items()), key=lambda t: t[1], default=None)
        if best and best[1] >= PROFILE_SIM:
            out[lab] = best
    return out


def save_profiles(path, segs, embs: dict, genders: dict):
    """Cap nhat ho so: van tay trung binh cua moi nhan vat (>= 3 cau), tron voi ho so cu theo so cau."""
    profiles = load_profiles(path)
    per = {}
    for i, e in embs.items():
        sp = (segs[i].get("speaker") or "").strip()
        if sp and segs[i].get("speaker_ok") and not sp.startswith("Người khác"):
            per.setdefault(sp, []).append(e)
    for sp, v in per.items():
        if len(v) < 3:
            continue
        m, n = np.mean(v, axis=0), len(v)
        old = profiles.get(sp)
        if old:
            m = (old["emb"] * old["n"] + m * n) / (old["n"] + n)
            n += old["n"]
        profiles[sp] = {"emb": m / (np.linalg.norm(m) + 1e-9), "n": int(n),
                        "gender": genders.get(sp) or (old or {}).get("gender", "")}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({k: {**v, "emb": [round(float(x), 5) for x in v["emb"]]}
                                      for k, v in profiles.items()}, ensure_ascii=False), encoding="utf-8")
    return profiles
