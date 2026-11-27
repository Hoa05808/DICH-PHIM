"""Nhan vat & giong long tieng.
- Gioi tinh: uoc luong tu cao do giong (F0) trong audio goc, mien phi, chay tren may.
- Ten nhan vat: Claude doan khi dich (truong "speaker").
- Moi nhan vat duoc gan 1 giong rieng (2 giong edge-tts tieng Viet x nhieu muc cao do)."""
import wave

import numpy as np

# ten hien thi -> (giong edge-tts, doi cao do (nua cung), he so toc do)
# Cao do/toc do duoc xu ly TREN MAY bang ffmpeg: may chu edge-tts hay tu choi khi doi pitch,
# con giong goc thi on dinh; cac nhan vat noi cung 1 cau con dung chung file giong goc.
VOICE_PRESETS = {
    "Nữ 1 · HoaiMy": ("vi-VN-HoaiMyNeural", 0.0, 1.0),
    "Nữ 2 · trong, cao": ("vi-VN-HoaiMyNeural", 2.0, 1.0),
    "Nữ 3 · trầm": ("vi-VN-HoaiMyNeural", -2.0, 1.0),
    "Nữ 4 · bé gái": ("vi-VN-HoaiMyNeural", 4.0, 1.05),
    "Nam 1 · NamMinh": ("vi-VN-NamMinhNeural", 0.0, 1.0),
    "Nam 2 · trẻ": ("vi-VN-NamMinhNeural", 1.5, 1.0),
    "Nam 3 · trầm": ("vi-VN-NamMinhNeural", -2.0, 1.0),
    "Nam 4 · lớn tuổi": ("vi-VN-NamMinhNeural", -3.0, 0.95),
}
FEMALE = [k for k in VOICE_PRESETS if k.startswith("Nữ")]
MALE = [k for k in VOICE_PRESETS if k.startswith("Nam")]
SR = 16000


def _f0(x: np.ndarray):
    """Cao do trung vi cua 1 doan (Hz) bang tu tuong quan; None neu khong ro."""
    frame, hop = int(0.04 * SR), int(0.02 * SR)
    lo, hi = SR // 400, SR // 70  # 70-400 Hz
    vals = []
    thr = max(0.02, np.sqrt(np.mean(x ** 2)) * 0.6) if len(x) else 1
    for a in range(0, len(x) - frame, hop):
        f = x[a:a + frame]
        if np.sqrt(np.mean(f ** 2)) < thr:
            continue
        f = f - f.mean()
        spec = np.fft.rfft(f, 2 * frame)  # tu tuong quan qua FFT, nhanh hon np.correlate nhieu
        ac = np.fft.irfft(spec * np.conj(spec))[:frame]
        if ac[0] <= 0:
            continue
        seg = ac[lo:hi]
        k = int(np.argmax(seg))
        if seg[k] / ac[0] > 0.45:  # du "co thanh"
            vals.append(SR / (lo + k))
    return float(np.median(vals)) if len(vals) >= 3 else None


def estimate_gender(wav16k, segs):
    """Gan s['pitch'] va s['gender_audio'] ('nam'/'nữ'/'') cho moi cau, tu audio 16 kHz mono."""
    with wave.open(str(wav16k), "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    for s in segs:
        a, b = int(s["start"] * SR), int(s["end"] * SR)
        f0 = _f0(x[a:b]) if b - a > SR // 5 else None
        s["pitch"] = round(f0) if f0 else 0
        # nguong ~165 Hz; vung 150-185 Hz coi la khong chac
        s["gender_audio"] = "" if not f0 or 150 <= f0 <= 185 else ("nữ" if f0 > 185 else "nam")
    return segs


def gender_of(s):
    """Uu tien: gioi tinh do tay > gioi tinh cua NHAN VAT da xac dinh (noi dung + giong)
    > audio (neu chac) > Claude doan > nam."""
    if s.get("gender_fix"):
        return s["gender_fix"]
    if s.get("speaker_ok") and s.get("gender") in ("nam", "nữ"):
        return s["gender"]
    return s.get("gender_audio") or s.get("gender") or "nam"


def speaker_of(s):
    name = (s.get("speaker") or "").strip()
    return name or ("Nữ (chưa rõ tên)" if gender_of(s) == "nữ" else "Nam (chưa rõ tên)")


def assign_voices(segs, saved=None, merge=False):
    """merge=True: chi 1 giong nam + 1 giong nu (moi vai nam dung giong cua vai nam chinh, tuong tu nu)."""
    out = _assign(segs, saved)
    if merge:
        for g in ("nam", "nữ"):
            same = [k for k, v in out.items() if v["gender"] == g]
            if same:
                main = max(same, key=lambda k: out[k]["lines"])
                for k in same:
                    out[k]["voice"] = out[main]["voice"]
    return out


def _assign(segs, saved=None):
    """Tra ve {nhan_vat: {"gender", "voice", "lines"}}. Giu lua chon da luu; nhan vat moi duoc
    gan giong theo thu tu so cau nhieu -> it, xoay vong cac giong cung gioi tinh."""
    saved = saved or {}
    stats = {}
    for s in segs:
        if not (s.get("vi") or "").strip():
            continue
        sp = speaker_of(s)
        st = stats.setdefault(sp, {"lines": 0, "nữ": 0, "nam": 0})
        st["lines"] += 1
        st[gender_of(s)] += 1
    out, used = {}, {"nữ": 0, "nam": 0}
    for sp, st in sorted(stats.items(), key=lambda kv: -kv[1]["lines"]):
        g = "nữ" if st["nữ"] > st["nam"] else "nam"
        prev = saved.get(sp, {})
        pool = FEMALE if g == "nữ" else MALE
        if prev.get("voice") in pool:  # giong da chon tay, nhung KHONG cho giong nu doc vai nam va nguoc lai
            voice = prev["voice"]
        else:
            voice = pool[used[g] % len(pool)]
            used[g] += 1
        out[sp] = {"gender": g, "voice": voice, "lines": st["lines"]}
    return out


def voice_for(segs, mapping, default_voice):
    """Ham i -> (giong, pitch, rate) dung cho long tieng."""
    def f(i):
        m = mapping.get(speaker_of(segs[i]))
        return VOICE_PRESETS[m["voice"]] if m else default_voice
    return f
