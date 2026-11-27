"""Phan vai (ai noi cau nao) ket hop 4 can cu:
1. Nhom giong (van tay giong, chay tren may)     2. Ho so giong cua bo phim (tu cac tap truoc)
3. Noi dung + mach hoi thoai + cao do (Claude)   4. Khung hinh video cho cac cau CHUA CHAC (Claude xem anh)
Sau khi xong, luu ho so giong de tap sau tu nhan ra nhan vat."""
import base64
import json
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

from . import translate, voiceid

VIS_SYSTEM = """Bạn kiểm tra lại NGƯỜI NÓI của các câu thoại CHƯA CHẮC trong phim, có kèm khung hình chụp giữa câu.
Bạn nhận: ẢNH THAM KHẢO của từng nhân vật (để nhận mặt, trang phục), rồi từng câu cần kiểm tra với ảnh của câu đó,
câu trước/sau và phán đoán hiện tại ("hien_tai").
Lưu ý: người xuất hiện trong hình CHƯA CHẮC là người nói (có thể là cảnh quay người nghe, hoặc giọng từ ngoài khung
hình). Hãy xem ai đang mở miệng, được lấy nét, quay cận mặt; kết hợp với nội dung và mạch hội thoại.
Nếu hình không giúp được thì GIỮ phán đoán hiện tại. Chỉ dùng tên trong danh sách nhân vật.
Chỉ trả về JSON thuần: mảng {"id": số, "speaker": "tên"} cho mọi câu được hỏi, không giải thích, không markdown."""


def frame_jpeg(video, t, width=384):
    """Chup 1 khung hinh tai giay t (JPEG nho) bang ffmpeg."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(t, 0):.2f}", "-i", str(video), "-frames:v", "1",
                        "-vf", f"scale={width}:-2", "-q:v", "6", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
                       capture_output=True)
    return r.stdout if r.returncode == 0 and r.stdout else None


def _img(data):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.b64encode(data).decode()}}


def uncertain_lines(segs, groups):
    """Cau chua chac: trai voi da so cua nhom giong, hoac khong co nhom ma cao do trai gioi tinh."""
    major = {}
    for g in set(groups.values()):
        c = Counter(segs[i].get("speaker") for i in groups if groups[i] == g)
        major[g] = c.most_common(1)[0][0] if c else None
    out = []
    for i, s in enumerate(segs):
        sp, hz, g = s.get("speaker"), s.get("pitch", 0) or 0, groups.get(i)
        if g and major.get(g) and major[g] != sp:
            out.append(i)
        elif not g and hz and ((s.get("gender") == "nam" and hz > 220) or (s.get("gender") == "nữ" and hz < 135)):
            out.append(i)
    return out


def refine_with_frames(segs, video, groups, bible, api_key, model, cb=None, batch=25, limit=200):
    """Claude xem khung hinh de chot nguoi noi cho cac cau chua chac. Tra ve so cau duoc doi."""
    todo = uncertain_lines(segs, groups)[:limit]
    if not todo:
        return 0
    roles = translate.cast(bible)
    for s in segs:  # them cac ten da dung (vd. tu ho so giong)
        if s.get("speaker") and s.get("gender") in ("nam", "nữ"):
            roles.setdefault(s["speaker"], s["gender"])
    # anh tham khao: 2 cau dai nhat, nhat quan voi nhom giong, cho moi nhan vat chinh
    count = Counter(s.get("speaker") for s in segs if s.get("speaker"))
    refs = []
    bad = set(todo)
    for name, _n in count.most_common(5):
        cand = sorted((i for i, s in enumerate(segs) if s.get("speaker") == name and i not in bad),
                      key=lambda i: segs[i]["start"] - segs[i]["end"])[:2]
        refs += [(name, i) for i in cand]
    if cb:
        cb(0.0, f"Chụp khung hình cho {len(todo)} câu chưa chắc...")
    times = {i: (segs[i]["start"] + segs[i]["end"]) / 2 for i in set(todo) | {i for _, i in refs}}
    with ThreadPoolExecutor(max_workers=4) as ex:
        frames = dict(zip(times, ex.map(lambda i: frame_jpeg(video, times[i]), times)))
    ref_blocks = [{"type": "text", "text": "ẢNH THAM KHẢO NHÂN VẬT:"}]
    for name, i in refs:
        if frames.get(i):
            ref_blocks += [{"type": "text", "text": f"{name} (đang nói: \"{segs[i]['text']}\")"}, _img(frames[i])]

    client = anthropic.Anthropic(api_key=api_key, max_retries=3)
    extra = translate._effort_kwargs(model)
    changed = 0
    for b in range(0, len(todo), batch):
        part = todo[b:b + batch]
        content = [{"type": "text", "text": translate.bible_text(bible) +
                    "NHÂN VẬT: " + "; ".join(f"{k} ({v})" for k, v in roles.items())}] + ref_blocks
        content.append({"type": "text", "text": "CÁC CÂU CẦN KIỂM TRA:"})
        for i in part:
            near = lambda j: (f"{segs[j].get('speaker', '?')}: {segs[j]['text']}" if 0 <= j < len(segs) else "")
            content.append({"type": "text", "text": json.dumps(
                {"id": i, "src": segs[i]["text"], "hien_tai": segs[i].get("speaker", ""), "hz": segs[i].get("pitch", 0),
                 "giong": groups.get(i, ""), "cau_truoc": near(i - 1), "cau_sau": near(i + 1)}, ensure_ascii=False)})
            if frames.get(i):
                content.append(_img(frames[i]))
        got = {}
        for attempt in range(3):
            try:
                resp = client.messages.create(model=model, max_tokens=4000, system=VIS_SYSTEM,
                                              messages=[{"role": "user", "content": content}], **extra)
                for d in translate._parse_json("".join(getattr(c, "text", "") for c in resp.content)):
                    if isinstance(d, dict) and "id" in d:
                        got[int(d["id"])] = str(d.get("speaker") or "").strip()
                break
            except anthropic.AuthenticationError as e:
                raise RuntimeError("Claude API key không hợp lệ hoặc đã bị xoá (lỗi 401).") from e
            except anthropic.BadRequestError as e:
                if extra and ("effort" in str(e).lower() or "output_config" in str(e).lower()):
                    extra = {}
                    continue
                break  # vd. anh loi -> bo qua lo nay, giu phan doan cu
            except Exception:
                time.sleep(2 * (attempt + 1))
        for i in part:
            name = got.get(i)
            if name and name != segs[i].get("speaker") and name in roles:
                segs[i]["speaker"], segs[i]["gender"], segs[i]["speaker_ok"] = name, roles[name], True
                changed += 1
        if cb:
            cb(min(1.0, (b + batch) / len(todo)), f"Claude xem hình {min(b + batch, len(todo))}/{len(todo)} câu chưa chắc")
    return changed


def cast_speakers(segs, wav16, video, bible, api_key, model, profile_path=None, use_frames=True, cb=None, log=None):
    """Toan bo buoc phan vai. Tra ve bao cao ngan (dict)."""
    say = log or (lambda m: None)
    rep = {"groups": 0, "known": {}, "frames_changed": 0, "voiceid": False}
    groups, embs, known, profiles = {}, {}, {}, {}
    if voiceid.available():
        rep["voiceid"] = True
        embs = voiceid.embed_segments(wav16, segs, cb)
        groups = voiceid.cluster(embs)
        rep["groups"] = len(set(groups.values()))
        if profile_path:
            profiles = voiceid.load_profiles(profile_path)
            known = voiceid.match_profiles(voiceid.centroids(embs, groups), profiles)
            rep["known"] = {g: n for g, (n, _s) in known.items()}
        say(f"Nhận dạng giọng: {rep['groups']} nhóm giọng"
            + (f", nhận ra từ tập trước: {', '.join(sorted(set(rep['known'].values())))}" if rep["known"] else ""))
    else:
        say("Chưa dùng được nhận dạng giọng (thiếu model hoặc bị Windows chặn): phân vai theo nội dung + cao độ.")
    translate.assign_speakers(segs, bible, api_key, model, cb, groups=groups, known=known, profiles=profiles)
    if use_frames and video and groups:
        rep["frames_changed"] = refine_with_frames(segs, video, groups, bible, api_key, model, cb)
        say(f"Xem hình: chỉnh lại người nói cho {rep['frames_changed']} câu chưa chắc")
    for i, g in groups.items():
        segs[i]["voice_group"] = g
    if profile_path and embs:
        genders = {s["speaker"]: s.get("gender") for s in segs if s.get("speaker")}
        voiceid.save_profiles(profile_path, segs, embs, genders)
    return rep
