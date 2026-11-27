"""Buoc 8: Long tieng bang edge-tts, can khop thoi gian va tron vao video."""
import asyncio
import re
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
import edge_tts

SR = 24000
VOICES = {"Nữ - HoaiMy": "vi-VN-HoaiMyNeural", "Nam - NamMinh": "vi-VN-NamMinhNeural"}
FADE = int(0.08 * SR)


def speakable(text: str) -> bool:
    """Cau chi co dau cau / ky hieu (... ♪ !!) -> edge-tts khong tra ve am thanh."""
    return bool(re.search(r"[^\W_]", text or ""))


def _say(text, voice_name):
    """Chi xin giong goc tu edge-tts (khong doi pitch/rate o may chu: hay bi tu choi)."""
    return edge_tts.Communicate(text, voice_name)


async def _save(text, voice_name, path):
    """Ghi ra file tam roi moi doi ten -> bi huy giua chung cung khong de lai file hong trong cache."""
    import os
    part = str(path) + ".part"
    await _say(text, voice_name).save(part)
    os.replace(part, path)


async def _synth_all(items, cb):
    """items = [(khoa, text, path, ten_giong)] - moi file chi tong hop 1 lan."""
    sem = asyncio.Semaphore(3)  # gui qua nhieu cung luc -> edge-tts hay tra "No audio was received"
    done = 0
    failed = {}

    async def one(k, text, path, v):
        nonlocal done
        err = None
        async with sem:
            for a in range(2):
                try:
                    await asyncio.wait_for(_save(text, v, path), LINE_TIMEOUT)
                    err = None
                    break
                except Exception as e:
                    err = e if not isinstance(e, asyncio.TimeoutError) else RuntimeError("máy chủ phản hồi quá chậm")
                    await asyncio.sleep(1 + a)
        if err or not Path(path).exists() or Path(path).stat().st_size == 0:
            failed[k] = str(err or "không có âm thanh")
        done += 1
        if cb:
            cb(done / len(items) * 0.7, f"Tạo giọng đọc {done}/{len(items)}")

    await asyncio.gather(*(one(*it) for it in items))

    # Vong 2: may chu Microsoft hay tu choi ngau nhien ("No audio was received") -> thu lai, cho lau dan
    retry = [it for it in items if it[0] in failed]
    if retry and cb:
        cb(0.7, f"Thử lại {len(retry)} câu edge-tts bị lỗi...")
    sem2 = asyncio.Semaphore(2)

    async def again(k, text, path, v):
        async with sem2:
            for wait in (0.5, 1, 2, 3, 4, 6):
                await asyncio.sleep(wait)
                try:
                    await asyncio.wait_for(_save(text, v, path), LINE_TIMEOUT)
                    if Path(path).exists() and Path(path).stat().st_size > 0:
                        failed.pop(k, None)
                        return
                except Exception as e:
                    failed[k] = str(e)

    await asyncio.gather(*(again(*it) for it in retry))
    return failed


# cat khoang lang dau/cuoi file edge-tts (thuong 0.1-0.4 s) -> cau ngan khong bi tinh la "qua dai"
TRIM_SILENCE = ("silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.03,"
                "areverse,silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05,areverse")
OVERLAP_OK = 0.12  # cho phep de len cau sau toi 0.12 s (khong nghe ra)


def _decode(path, tempo=1.0, semitones=0.0, rate=1.0):
    """Giai ma + cat lang + doi cao do (nua cung) + doi toc do, tat ca tren may bang ffmpeg."""
    af = [TRIM_SILENCE]
    speed = rate * tempo
    if abs(semitones) > 0.01:
        f = 2 ** (semitones / 12)
        af.append(f"asetrate={int(SR * f)},aresample={SR}")  # doi cao do (kem toc do)
        speed /= f                                            # bu lai toc do
    while speed > 2.0:  # atempo chi nhan 0.5-2.0 moi tang
        af.append("atempo=2.0")
        speed /= 2.0
    while speed < 0.5:
        af.append("atempo=0.5")
        speed /= 0.5
    if abs(speed - 1) > 0.001:
        af.append(f"atempo={speed:.4f}")
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-filter:a", ",".join(af),
           "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.int32)


def _cache_name(voice_name, text):
    import hashlib
    return hashlib.md5(f"{voice_name}|{text}".encode("utf-8")).hexdigest() + ".mp3"


def _legacy_name(voice_name, text):
    """Ten cache cua phien ban truoc (giong goc) -> dung lai, khoi doc lai."""
    import hashlib
    old_key = str((voice_name, "+0Hz", "+0%"))
    return hashlib.md5(f"{old_key}|{text}".encode("utf-8")).hexdigest() + ".mp3"


def _as_voice(v):
    """-> (ten_giong, nua_cung, he_so_toc_do)."""
    if isinstance(v, str):
        return (v, 0.0, 1.0)
    name, pitch, rate = v
    return (name, float(pitch), float(rate))


BATCH = 20        # so cau gui trong 1 yeu cau edge-tts
BATCH_TIMEOUT = 15  # may chu doi khi "treo" 50-110 s; binh thuong 1-5 s -> qua 15 s thi huy, gui lai
LINE_TIMEOUT = 10


def _one_sentence(t: str) -> str:
    """Moi dong thanh dung 1 cau (cham giua cau -> phay) de edge-tts tra 1 moc thoi gian / dong."""
    t = re.sub(r"[.!?…。！？]+(?=.)", ",", t.strip())
    return t if re.search(r"[.!?]$", t) else t.rstrip(",;: ") + "."


def _mp3_to_pcm(data: bytes) -> np.ndarray:
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                       input=data, capture_output=True, check=True)
    return np.frombuffer(r.stdout, dtype=np.int16)


async def _synth_batch(chunk, voice_name):
    """chunk = [(text, path_wav)]. 1 yeu cau cho ca lo, cat theo moc SentenceBoundary.
    Tra ve True neu luu duoc tat ca."""
    text = "\n".join(_one_sentence(t) for t, _ in chunk)
    audio, bounds = bytearray(), []
    async for ch in edge_tts.Communicate(text, voice_name, boundary="SentenceBoundary").stream():
        if ch["type"] == "audio":
            audio += ch["data"]
        elif ch["type"] == "SentenceBoundary":
            bounds.append((ch["offset"] / 1e7, ch["duration"] / 1e7))
    if len(bounds) != len(chunk):
        return False  # khong khop so cau -> de vong sau doc tung cau
    pcm = _mp3_to_pcm(bytes(audio))
    for k, ((_t, path), (off, dur)) in enumerate(zip(chunk, bounds)):
        a = max(0, int((off - 0.05) * SR))
        end = bounds[k + 1][0] if k + 1 < len(bounds) else off + dur + 0.3
        b = min(len(pcm), int(end * SR))
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(pcm[a:b].tobytes())
    return True


async def _synth_batches(todo, cb):
    """todo = [(text, path_wav, voice_name)]. Tra ve danh sach muc chua tao duoc."""
    groups = {}
    for text, path, v in todo:
        groups.setdefault(v, []).append((text, path))
    chunks = [(v, items[k:k + BATCH]) for v, items in groups.items() for k in range(0, len(items), BATCH)]
    sem = asyncio.Semaphore(4)
    done, left = 0, []

    async def run(v, chunk):
        nonlocal done
        ok = False
        async with sem:
            for a in range(4):
                try:
                    ok = await asyncio.wait_for(_synth_batch(chunk, v), BATCH_TIMEOUT)
                    if ok:
                        break
                    if a >= 1:
                        break  # lech so cau 2 lan -> doc tung cau
                except Exception:  # loi / qua cham -> gui lai
                    await asyncio.sleep(0.5 + a)
        if not ok:
            left.extend((t, p, v) for t, p in chunk)
        done += len(chunk)
        if cb:
            cb(done / max(len(todo), 1) * 0.6, f"Tạo giọng đọc {done}/{len(todo)} câu")

    await asyncio.gather(*(run(v, c) for v, c in chunks))
    return left


def build_dub(segs, voice, out_wav, total_dur, max_speed=1.5, cb=None, cache_dir=None):
    """Tra ve (duong_dan_wav, report). report = {"skipped": {so_dong: ly_do}, "trimmed": [so_dong]}
    (so dong dem tu 1, khop voi o chinh sua o buoc 2).
    voice: ten giong edge-tts, hoac ham i -> (giong, nua_cung, toc_do) de moi nhan vat mot giong.
    cache_dir: luu file giong doc theo noi dung -> lan sau chi doc lai cau da sua."""
    voice_of = voice if callable(voice) else (lambda i, _v=voice: _v)
    report = {"skipped": {}, "trimmed": []}
    items_idx = []
    for i, s in enumerate(segs):
        t = (s.get("vi") or "").strip()
        if not t:
            continue
        if not speakable(t):
            report["skipped"][i + 1] = "chỉ có ký hiệu, không đọc được"
            continue
        if re.search(r"[぀-ヿ㐀-鿿가-힯]", t):
            report["skipped"][i + 1] = "chưa được dịch (còn chữ gốc), bấm Dịch tiếp ở bước 2"
            continue
        items_idx.append(i)
    if not items_idx:
        raise RuntimeError("Không có câu tiếng Việt nào đọc được.")

    starts = sorted(s["start"] for s in segs)
    buf = np.zeros(int((total_dur + 5) * SR), dtype=np.int32)

    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(cache_dir) if cache_dir else Path(tmpd)
        tmp.mkdir(parents=True, exist_ok=True)
        vs = {i: _as_voice(voice_of(i)) for i in items_idx}
        paths, todo = {}, {}
        for i in items_idx:
            text, name = segs[i]["vi"].strip(), vs[i][0]
            stem = (tmp / _cache_name(name, text)).with_suffix("")
            wav_p, mp3_p = stem.with_suffix(".wav"), stem.with_suffix(".mp3")
            old = tmp / _legacy_name(name, text)
            if not mp3_p.exists() and old.exists() and old.stat().st_size > 0:
                old.replace(mp3_p)
            paths[i] = (wav_p, mp3_p)
            if not any(x.exists() and x.stat().st_size > 0 for x in (wav_p, mp3_p)):
                todo.setdefault(str(stem), (text, wav_p, name))  # 1 file / (giong, cau)
        # Vong chinh: gui ca lo 20 cau / yeu cau (nhanh, it bi may chu tu choi)
        left = asyncio.run(_synth_batches(list(todo.values()), cb)) if todo else []
        # Lo nao loi -> doc tung cau (co thu lai)
        single = [(str(w.with_suffix(".mp3")), t, str(w.with_suffix(".mp3")), v) for t, w, v in left]
        failed_files = asyncio.run(_synth_all(single, cb)) if single else {}

        def found(i):
            return next((x for x in paths[i] if x.exists() and x.stat().st_size > 0), None)

        failed = {}
        for i in items_idx:
            f_ = found(i)
            if f_:
                paths[i] = f_
            else:
                failed[i] = failed_files.get(str(paths[i][1]), "không có âm thanh")
        for i, why in failed.items():
            report["skipped"][i + 1] = f"edge-tts lỗi: {why[:80]}"
        ok_idx = [i for i in items_idx if i not in failed]
        if not ok_idx:
            raise RuntimeError("edge-tts không tạo được câu nào (kiểm tra kết nối internet). "
                               f"Lỗi đầu tiên: {next(iter(failed.values()), '')}")

        for n, i in enumerate(ok_idx):
            s = segs[i]
            _name, semi, rate = vs[i]
            clip = _decode(paths[i], 1.0, semi, rate)
            # cho phep dung ca khoang lang toi cau tiep theo, khong de len cau sau
            nxt = next((t for t in starts if t > s["start"] + 0.01), s["end"] + 1.0)
            avail = max(min(nxt, total_dur + 5) - s["start"], s["end"] - s["start"], 0.3)
            dur = len(clip) / SR
            if dur > avail + OVERLAP_OK:
                clip = _decode(paths[i], min(dur / avail, max_speed), semi, rate)
            limit = int((avail + OVERLAP_OK) * SR)
            if len(clip) > limit:  # da tang toc toi da van dai -> cat va giam dan am
                clip = clip[:limit].copy()
                f = min(FADE, len(clip))
                clip[-f:] = (clip[-f:] * np.linspace(1, 0, f)).astype(np.int32)
                report["trimmed"].append(i + 1)
            pos = int(s["start"] * SR)
            end = pos + len(clip)
            if end > len(buf):
                buf = np.pad(buf, (0, end - len(buf)))
            buf[pos:end] += clip
            if cb:
                cb(0.7 + (n + 1) / len(ok_idx) * 0.28, f"Căn khớp thời gian {n + 1}/{len(ok_idx)}")

    buf = np.clip(buf, -32768, 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(buf.tobytes())
    return Path(out_wav), report


def mix_into_video(video, dub_wav, out_path, original_volume=0.08, background=None,
                   bg_volume=0.9, has_video=True, has_audio=True):
    """Tron long tieng. Co background (nhac nen da tach) thi dung no thay am thanh goc.
    File chi co am thanh -> xuat .m4a; video khong co tieng -> chi dung giong long."""
    cmd = ["ffmpeg", "-y", "-i", str(video), "-i", str(dub_wav)]
    if background:
        cmd += ["-i", str(background), "-filter_complex",
                f"[2:a]volume={bg_volume}[b];[1:a]volume=1.2[d];"
                "[b][d]amix=inputs=2:duration=longest:normalize=0[a]"]
    elif has_audio and original_volume > 0:
        cmd += ["-filter_complex",
                f"[0:a]volume={original_volume}[o];[1:a]volume=1.2[d];"
                "[o][d]amix=inputs=2:duration=longest:normalize=0[a]"]
    else:
        cmd += ["-filter_complex", "[1:a]volume=1.2[a]"]
    if has_video:
        cmd += ["-map", "0:v:0", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-shortest"]
    else:
        cmd += ["-map", "[a]", "-c:a", "aac"]
    cmd.append(str(out_path))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-1500:])
    return Path(out_path)
