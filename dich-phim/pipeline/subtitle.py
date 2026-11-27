"""Buoc 6-7: Tao file SRT va ghep cung vao video."""
import subprocess
import textwrap
from pathlib import Path


def _ts(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def _wrap(text: str, width=42) -> str:
    lines = textwrap.wrap(text, width=width)
    if len(lines) > 2:  # gop lai thanh 2 dong can bang
        half = len(text) // 2
        cut = text.rfind(" ", 0, half + 8)
        cut = cut if cut > 0 else half
        lines = [text[:cut].strip(), text[cut:].strip()]
    return "\n".join(lines)


def write_srt(segs, path, field="vi"):
    out = []
    n = 0
    for s in segs:
        txt = (s.get(field) or "").strip()
        if not txt:
            continue
        n += 1
        out.append(f"{n}\n{_ts(s['start'])} --> {_ts(s['end'])}\n{_wrap(txt)}\n")
    Path(path).write_text("\n".join(out), encoding="utf-8")
    return Path(path)


def burn_in(video, srt, out_video, font_size=22):
    """Ghep cung phu de. Chay trong thu muc cua srt de tranh loi duong dan Windows."""
    srt, video, out_video = Path(srt).resolve(), Path(video).resolve(), Path(out_video).resolve()
    style = f"FontName=Arial,FontSize={font_size},Outline=2,Shadow=0,MarginV=25"
    cmd = ["ffmpeg", "-y", "-i", str(video),
           "-vf", f"subtitles={srt.name}:force_style='{style}'",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",  # nhanh, chat luong tot
           "-c:a", "copy", str(out_video)]
    r = subprocess.run(cmd, cwd=str(srt.parent), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-1500:])
    return out_video
