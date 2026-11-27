"""Buoc 3: Nhan dang giong noi bang faster-whisper (tu dong chon GPU/CPU)."""
import wave
from pathlib import Path

import numpy as np


BLOCKED_MSG = ("Windows (Smart App Control / Application Control) đang chặn thư viện ctranslate2 "
               "nên không nhận dạng trên máy được. Hãy chọn 'Groq API' hoặc 'OpenAI API' ở thanh bên, "
               "hoặc tắt Smart App Control trong Windows Security.")


_PROBE = ("import sys, ctypes\n"
          "ctypes.windll.kernel32.SetErrorMode(0x8003) if sys.platform == 'win32' else None\n"
          "import ctranslate2\n")


def local_available() -> bool:
    """Kiem tra ctranslate2 co nap duoc khong (bi Application Control chan -> False).
    Chay trong tien trinh rieng va tat hop thoai 'Bad Image' cua Windows
    (SEM_FAILCRITICALERRORS), de khong hien popup va khong lam treo app."""
    import subprocess
    import sys
    try:
        r = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, timeout=60,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return r.returncode == 0
    except Exception:
        return False


def _has_cuda() -> bool:
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def _load_wav(path):
    """Doc wav 16kHz mono thanh mang float32 (khong can thu vien av)."""
    with wave.open(str(path), "rb") as w:
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _run(wav, language, size, device, ctype, duration, cb):
    from pipeline.compat import stub_av_if_blocked
    stub_av_if_blocked()
    from faster_whisper import WhisperModel
    import os
    model = WhisperModel(size, device=device, compute_type=ctype,
                         cpu_threads=(os.cpu_count() or 4) if device == "cpu" else 0)
    # CPU: beam 1 nhanh gap ~2 lan, chat luong giam rat it; GPU du nhanh nen giu beam 5
    it, info = model.transcribe(
        _load_wav(wav), language=language, vad_filter=True, beam_size=5 if device == "cuda" else 1,
        condition_on_previous_text=False,
    )
    segs = []
    for s in it:
        t = s.text.strip()
        if t:
            segs.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": t, "vi": ""})
        if cb and duration:
            cb(min(s.end / duration, 1.0), f"Đang nhận dạng... {s.end:.0f}s/{duration:.0f}s")
    return segs, info.language


def transcribe(wav, language=None, model_choice="auto", duration=None, cb=None):
    if not local_available():
        raise RuntimeError(BLOCKED_MSG)
    cuda = _has_cuda()
    size = model_choice
    if model_choice == "auto":
        size = "large-v3" if cuda else "small"
    if cuda:
        try:
            if cb:
                cb(0.0, f"Dung GPU, model {size} (lan dau se tai model, hoi lau)...")
            return _run(wav, language, size, "cuda", "float16", duration, cb)
        except Exception as e:  # thieu thu vien CUDA -> quay ve CPU
            if cb:
                cb(0.0, f"GPU loi ({str(e)[:80]}), chuyen sang CPU...")
            if model_choice == "auto":
                size = "small"
    if cb:
        cb(0.0, f"Dung CPU, model {size}...")
    return _run(wav, language, size, "cpu", "int8", duration, cb)
