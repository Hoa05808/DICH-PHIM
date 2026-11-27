"""Nhan dang giong noi qua API (Groq / OpenAI Whisper).
Khong can DLL ctranslate2 nen khong bi Windows Application Control chan."""
import subprocess
import tempfile
import time
from pathlib import Path

import requests

PROVIDERS = {
    "groq": {"url": "https://api.groq.com/openai/v1/audio/transcriptions",
             "model": "whisper-large-v3", "env": "GROQ_API_KEY"},
    "openai": {"url": "https://api.openai.com/v1/audio/transcriptions",
               "model": "whisper-1", "env": "OPENAI_API_KEY"},
}
CHUNK_SEC = 600  # 10 phut/doan, mp3 32kbps ~ 2.4MB (duoi gioi han 25MB)


def _encode_chunk(wav, start, length, out):
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", str(start), "-t", str(length), "-i", str(wav),
           "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "32k", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg loi khi cat doan am thanh:\n{r.stderr[-800:]}")


def _post(client, cfg, api_key, path, language):
    data = {"model": cfg["model"], "response_format": "verbose_json",
            "timestamp_granularities[]": "segment", "temperature": "0"}
    if language:
        data["language"] = language
    last = None
    for attempt in range(4):
        with open(path, "rb") as f:
            try:
                r = client.post(cfg["url"], headers={"Authorization": f"Bearer {api_key}"},
                                data=data, files={"file": (Path(path).name, f, "audio/mpeg")},
                                timeout=300)
            except requests.RequestException as e:
                last = e
                time.sleep(3 * (attempt + 1))
                continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (401, 403):
            raise RuntimeError("API key nhận dạng không hợp lệ (kiểm tra lại key Groq/OpenAI).")
        last = RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        if r.status_code in (429, 500, 502, 503, 504):
            wait = float(r.headers.get("retry-after", 0) or 0) or 5 * (attempt + 1)
            time.sleep(min(wait, 60))
            continue
        break
    raise RuntimeError(f"Nhận dạng qua API thất bại: {last}")


def transcribe(wav, language=None, provider="groq", api_key="", duration=None, cb=None):
    if not api_key:
        raise RuntimeError(f"Chưa có API key cho {provider} (nhập ở thanh bên hoặc file .env).")
    cfg = PROVIDERS[provider]
    total = duration or 0
    n_chunks = max(1, int(-(-total // CHUNK_SEC))) if total else 1
    segs, detected = [], None
    with tempfile.TemporaryDirectory() as tmp, requests.Session() as client:
        for k in range(n_chunks):
            off = k * CHUNK_SEC
            if cb:
                cb(k / n_chunks, f"Đang nhận dạng qua API... đoạn {k + 1}/{n_chunks}")
            part = Path(tmp) / f"c{k}.mp3"
            _encode_chunk(wav, off, CHUNK_SEC if total else 10 ** 6, part)
            res = _post(client, cfg, api_key, part, language)
            detected = detected or res.get("language")
            for s in res.get("segments") or []:
                t = (s.get("text") or "").strip()
                if not t or s.get("no_speech_prob", 0) > 0.7:
                    continue
                segs.append({"start": round(off + s["start"], 2), "end": round(off + s["end"], 2),
                             "text": t, "vi": ""})
    if cb:
        cb(1.0, "Nhận dạng xong")
    return segs, _lang_code(detected)


_NAMES = {"chinese": "zh", "english": "en", "korean": "ko", "japanese": "ja", "thai": "th",
          "french": "fr", "russian": "ru", "spanish": "es", "german": "de", "vietnamese": "vi"}


def _lang_code(name):
    if not name:
        return None
    n = name.lower()
    return _NAMES.get(n, n if len(n) <= 3 else None)
