"""Buoc 2: Tach am thanh (va tuy chon tach giong khoi nhac nen)."""
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path


def _run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Lenh loi: {' '.join(map(str, cmd))}\n{r.stderr[-1500:]}")
    return r.stdout


def get_duration(path) -> float:
    out = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "csv=p=0", str(path)])
    return float(out.strip())


def has_stream(path, kind: str) -> bool:
    """kind = 'v' (hinh) hoac 'a' (tieng). Bo qua anh bia (attached_pic) cua file mp3."""
    out = _run(["ffprobe", "-v", "error", "-select_streams", kind,
                "-show_entries", "stream=codec_type:stream_disposition=attached_pic",
                "-of", "csv=p=0", str(path)])
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if parts and parts[0] and not (kind == "v" and parts[-1] == "1"):
            return True
    return False


def demucs_available() -> bool:
    return importlib.util.find_spec("demucs") is not None


def extract_audio(video, out_wav):
    """Tach audio 16kHz mono (chuan cho Whisper)."""
    _run(["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(out_wav)])
    return Path(out_wav)


def to_16k_mono(src, dst):
    _run(["ffmpeg", "-y", "-i", str(src), "-ac", "1", "-ar", "16000", str(dst)])
    return Path(dst)


def separate_vocals(video, pdir):
    """Dung Demucs tach giong noi / nhac nen. Tra ve (vocals, background)."""
    pdir = Path(pdir)
    stereo = pdir / "audio44k.wav"
    _run(["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "2", "-ar", "44100", str(stereo)])
    r = subprocess.run([sys.executable, "-m", "demucs", "--two-stems=vocals",
                        "-o", str(pdir / "demucs"), str(stereo)])
    if r.returncode != 0:
        raise RuntimeError("Demucs lỗi. Hãy cài: venv\\Scripts\\python -m pip install demucs "
                           "(hoặc bỏ tick tách giọng). Nếu Windows chặn thư viện torch thì không dùng được Demucs.")
    base = pdir / "demucs" / "htdemucs" / "audio44k"
    bg = pdir / "background.wav"
    shutil.copy(base / "no_vocals.wav", bg)
    return base / "vocals.wav", bg
