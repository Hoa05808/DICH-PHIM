"""Agent 5: Kiem duyet thanh pham (ban dich + long tieng + video).
- Kiem tra ky thuat tren may (mien phi): video xuat ra, thoi luong, cau chua dich,
  cau long tieng bi bo / bi cat / bi cam.
- Kiem tra ban dich bang Claude: sai nghia, thieu y, xung ho, ten rieng, nhan dang loi.
- Moi loi duoc gan "quay lai buoc" theo muc do:
    1 = nhan dang (loi ngu nguon nang)   2 = dich lai cac cau sai
    3 = ghep lai phu de                  4 = long tieng lai cac cau loi"""
import json
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic
import numpy as np

from . import audio, translate

SYSTEM = """Bạn là biên tập viên KIỂM DUYỆT phim lồng tiếng Việt. Với mỗi dòng bạn nhận: câu gốc ("src")
và bản dịch tiếng Việt ("vi"). Chấm theo BỐI CẢNH PHIM (nhân vật, xưng hô) nếu có.
Chỉ báo các dòng CÓ LỖI THẬT SỰ, bỏ qua lỗi văn phong nhỏ. Các loại lỗi:
- "sai_nghia": dịch sai ý / ngược nghĩa (nặng)
- "thieu": bỏ sót ý quan trọng (nặng)
- "chua_dich": còn chữ gốc hoặc không phải tiếng Việt (nặng)
- "xung_ho": xưng hô sai quan hệ nhân vật, không nhất quán (nhẹ)
- "ten_rieng": tên riêng dịch không nhất quán / sai bảng thuật ngữ (nhẹ)
- "nhan_dang": chính câu gốc vô nghĩa / bị nhận dạng giọng nói sai, không thể đoán được nghĩa
KHÔNG báo lỗi độ dài (đã có bước kiểm tra riêng). Câu gốc có thể sai chữ đồng âm: nếu có "src_sua" thì đó là
câu gốc đã sửa, hãy chấm theo nó. "sua" phải KHÁC bản dịch hiện tại.
Chỉ trả về JSON thuần: mảng các object {"id": số, "loai": "...", "muc_do": "nang" hoặc "nhe",
"sua": "bản dịch tiếng Việt đã sửa (bỏ trống nếu loai là nhan_dang)"}. Không có lỗi thì trả về [].
Không giải thích, không markdown."""

# Nguong duyet
PASS_SCORE = 95.0         # dat khi >= 95% so cau khong co loi
MAX_LIGHT_RATIO = 0.10    # toi da 10% cau loi nhe (xung ho, ten rieng...)
MAX_TRIM_RATIO = 0.05     # toi da 5% cau long tieng bi cat cuoi
MAX_ASR_RATIO = 0.30      # > 30% cau goc vo nghia -> quay lai nhan dang
SILENT_RMS = 80           # bien do trung binh (int16) duoi muc nay coi la cam


def _call(client, model, user):
    extra = translate._effort_kwargs(model)
    last = None
    for attempt in range(3):
        try:
            resp = client.messages.create(model=model, max_tokens=16000, system=SYSTEM,
                                          messages=[{"role": "user", "content": user}], **extra)
            text = "".join(getattr(c, "text", "") for c in resp.content)
            a, b = text.find("["), text.rfind("]")
            if a == -1 or b == -1:
                raise ValueError("Không tìm thấy JSON")
            return [d for d in json.loads(text[a:b + 1]) if isinstance(d, dict) and "id" in d]
        except anthropic.AuthenticationError as e:
            raise RuntimeError("Claude API key không hợp lệ (401).") from e
        except anthropic.BadRequestError as e:
            msg = str(e).lower()
            if "credit" in msg or "balance" in msg:
                raise RuntimeError("Tài khoản Claude hết tiền.") from e
            if extra and ("effort" in msg or "output_config" in msg):
                extra = {}
            last = e
        except Exception as e:
            last = e
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Kiểm duyệt bản dịch lỗi: {last}")


def ai_review(segs, idx, src_lang, glossary, api_key, model, cb=None, batch=60, bible=None):
    """Claude kiem tra cac dong idx. Tra ve {i: {"loai","muc_do","sua"}}."""
    idx = [i for i in idx if (segs[i].get("vi") or "").strip()]
    if not idx:
        return {}
    client = anthropic.Anthropic(api_key=api_key, max_retries=3)
    lang = translate.LANG_NAMES.get(src_lang or "", "ngôn ngữ gốc")
    gloss = translate.parse_glossary(glossary or "")
    jobs = []
    for b in range(0, len(idx), batch):
        part = idx[b:b + batch]
        rows = [{"id": i, "src": segs[i]["text"], **({"src_sua": segs[i]["src_sua"]} if segs[i].get("src_sua") else {}),
                 "vi": segs[i]["vi"]} for i in part]
        user = f"Ngôn ngữ gốc: {lang}.\n" + translate.bible_text(bible)
        if gloss:
            user += f"Bảng thuật ngữ:\n{gloss}\n"
        user += "Kiểm duyệt các dòng sau (theo thứ tự thời gian, dùng làm ngữ cảnh cho nhau):\n"
        user += json.dumps(rows, ensure_ascii=False)
        jobs.append((part, user))
    out, done = {}, 0
    with ThreadPoolExecutor(max_workers=translate.WORKERS) as ex:
        futs = {ex.submit(_call, client, model, u): p for p, u in jobs}
        for fut in as_completed(futs):
            part = futs[fut]
            for d in fut.result():
                try:
                    i = int(d["id"])
                except (TypeError, ValueError):
                    continue
                if i not in part:
                    continue
                fix = str(d.get("sua") or "").strip()
                if str(d.get("loai")) == "qua_dai" or (fix and fix == (segs[i].get("vi") or "").strip()):
                    continue  # bo bao loi do dai / "sua" giong het ban hien tai (bao nham)
                out[i] = {"loai": str(d.get("loai", "")), "muc_do": str(d.get("muc_do", "nhe")), "sua": fix}
            done += len(part)
            if cb:
                cb(done / len(idx), f"Kiểm duyệt bản dịch {done}/{len(idx)} câu")
    return out


def silent_lines(segs, dub_wav, sr=24000):
    """Cac cau co ban dich nhung trong file long tieng gan nhu khong co tieng."""
    p = Path(dub_wav)
    if not p.exists():
        return []
    with wave.open(str(p), "rb") as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
    bad = []
    for i, s in enumerate(segs):
        if not (s.get("vi") or "").strip():
            continue
        a = int(s["start"] * sr)
        b = int(min(s["end"], s["start"] + 2.0) * sr)
        if b - a < sr // 10:
            continue
        if np.sqrt(np.mean(x[a:b] ** 2)) < SILENT_RMS:
            bad.append(i)
    return bad


def technical(segs, out_video, src_duration, dub_wav, dub_rep, need_video):
    """Kiem tra ky thuat. Tra ve danh sach van de {"buoc", "mo_ta", "dong": [...]}."""
    issues = []
    out_video = Path(out_video)
    if not out_video.exists() or out_video.stat().st_size == 0:
        issues.append({"buoc": 3 if need_video else 4, "mo_ta": "Chưa có video thành phẩm.", "dong": []})
    else:
        try:
            d = audio.get_duration(out_video)
            if abs(d - src_duration) > max(2.0, src_duration * 0.01):
                issues.append({"buoc": 3 if need_video else 4,
                               "mo_ta": f"Thời lượng video ra ({d:.0f}s) lệch video gốc ({src_duration:.0f}s).",
                               "dong": []})
            if not audio.has_stream(out_video, "a"):
                issues.append({"buoc": 4, "mo_ta": "Video thành phẩm không có tiếng.", "dong": []})
            if need_video and not audio.has_stream(out_video, "v"):
                issues.append({"buoc": 3, "mo_ta": "Video thành phẩm không có hình.", "dong": []})
        except Exception as e:
            issues.append({"buoc": 3 if need_video else 4, "mo_ta": f"Không đọc được video ra: {e}", "dong": []})

    untrans = [i for i, s in enumerate(segs) if translate.needs_translation(s)]
    if untrans:
        issues.append({"buoc": 2, "mo_ta": f"{len(untrans)} câu chưa dịch.", "dong": untrans})

    n_lines = max(1, sum(1 for s in segs if (s.get("vi") or "").strip()))
    skipped = [int(k) - 1 for k, why in (dub_rep or {}).get("skipped", {}).items() if "edge-tts" in why]
    if skipped:
        issues.append({"buoc": 4, "mo_ta": f"{len(skipped)} câu chưa tạo được giọng đọc.", "dong": skipped})
    silent = [i for i in silent_lines(segs, dub_wav) if i not in skipped]
    if silent:
        issues.append({"buoc": 4, "mo_ta": f"{len(silent)} câu lồng tiếng bị câm.", "dong": silent})
    trimmed = [int(k) - 1 for k in (dub_rep or {}).get("trimmed", [])]
    if len(trimmed) / n_lines > MAX_TRIM_RATIO:
        issues.append({"buoc": 4, "mo_ta": f"{len(trimmed)} câu đọc không kịp, bị cắt cuối.",
                       "dong": trimmed, "rut_gon": True})
    return issues


def decide(segs, tech, ai):
    """Gop ket qua -> {"approved", "back_to", "issues", "score", ...}."""
    issues = list(tech)
    n = max(1, sum(1 for s in segs if (s.get("vi") or "").strip()))
    asr_bad = [i for i, d in ai.items() if d["loai"] == "nhan_dang"]
    heavy = [i for i, d in ai.items() if d["muc_do"] == "nang" and d["loai"] != "nhan_dang"]
    light = [i for i, d in ai.items() if d["muc_do"] != "nang" and d["loai"] != "nhan_dang"]
    if len(asr_bad) / n > MAX_ASR_RATIO:
        issues.append({"buoc": 1, "mo_ta": f"{len(asr_bad)} câu gốc bị nhận dạng sai (quá nhiều).",
                       "dong": asr_bad})
    if heavy:  # sai nghia luon phai sua (da co ban sua san, sua re)
        issues.append({"buoc": 2, "mo_ta": f"{len(heavy)} câu dịch sai nghĩa / thiếu ý.", "dong": heavy})
    if light:  # loi nhe chi chan khi qua nhieu
        issues.append({"buoc": 2, "mo_ta": f"{len(light)} câu lỗi nhẹ (xưng hô, tên riêng, quá dài).",
                       "dong": light, "nang": len(light) / n > MAX_LIGHT_RATIO})
    bad_lines = {i for x in issues for i in x["dong"]}
    score = round(100 * (1 - min(len(bad_lines), n) / n), 1)
    # Loi ca video (khong co file, lech thoi luong, mat tieng/hinh) luon chan; con lai dat khi diem >= PASS_SCORE
    video_bad = [x for x in issues if not x["dong"]]
    blocking = video_bad or (issues if score < PASS_SCORE else [])
    for x in issues:
        x["nang"] = x in blocking
    return {"approved": not blocking, "back_to": min((x["buoc"] for x in blocking), default=None),
            "issues": issues, "score": score, "ai": {str(k): v for k, v in ai.items()}}
