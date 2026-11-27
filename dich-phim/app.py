import json
import os
os.environ.setdefault("CT2_USE_MKL", "0")  # tranh loi "mkl_malloc: failed to allocate memory" (xem pipeline/asr.py)
import re
import shutil
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from pipeline import asr, asr_api, audio, casting, dub, review, speakers, subtitle, translate

load_dotenv()
st.set_page_config(page_title="Dịch phim AI", page_icon="🎬", layout="wide")
WORK = Path("workspace")
WORK.mkdir(exist_ok=True)

LANGS = {"Tự nhận diện": None, "Tiếng Trung": "zh", "Tiếng Anh": "en", "Tiếng Hàn": "ko",
         "Tiếng Nhật": "ja", "Tiếng Thái": "th", "Tiếng Pháp": "fr", "Tiếng Nga": "ru"}
ASR_MODES = {"Trên máy (faster-whisper, miễn phí)": "local", "Groq API (có gói miễn phí)": "groq",
             "OpenAI API (tốn phí)": "openai"}


def fmt_t(t):
    m, sec = divmod(int(t), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{sec:02d}"


def src_text(ss):
    return "\n".join(f"{i + 1}. [{fmt_t(s['start'])}] {s['text']}" for i, s in enumerate(ss))


def safe(name: str) -> str:
    return re.sub(r"[^\w\-]+", "_", name)[:60] or "video"


@st.cache_resource
def local_asr_ok():
    return asr.local_available()


@st.cache_data
def probe(path: str, mtime: float):
    return audio.get_duration(path), audio.has_stream(path, "v"), audio.has_stream(path, "a")


def flash(msg):
    """Thong bao hien sau st.rerun()."""
    st.session_state["flash"] = msg


def bump():
    st.session_state["ver"] = st.session_state.get("ver", 0) + 1


# ---------------- Sidebar: cấu hình ----------------
with st.sidebar:
    st.header("⚙️ Cấu hình")
    api_key = st.text_input("Claude API key", value=os.getenv("ANTHROPIC_API_KEY", ""), type="password")
    model = translate.MODELS[st.selectbox("Model dịch", list(translate.MODELS), key="model_label",
                                          help="Haiku rẻ hơn Sonnet khoảng 20 lần, đủ tốt cho phụ đề/lồng tiếng.")]
    src_code = LANGS[st.selectbox("Ngôn ngữ gốc", list(LANGS), index=1, key="lang_label")]
    st.divider()
    local_ok = local_asr_ok()
    asr_mode = ASR_MODES[st.selectbox("Cách nhận dạng giọng nói", list(ASR_MODES),
                                      index=0 if local_ok else 1, key="asr_label")]
    asr_key, whisper_choice = "", "auto"
    if asr_mode == "local":
        if not local_ok:
            st.error(asr.BLOCKED_MSG)
        whisper_choice = st.selectbox("Model nhận dạng", ["auto", "large-v3", "medium", "small", "base"],
                                      help="auto = large-v3 nếu có GPU NVIDIA, còn lại dùng small. "
                                           "medium chính xác hơn nhưng chậm hơn ~3 lần.")
    else:
        env = asr_api.PROVIDERS[asr_mode]["env"]
        asr_key = st.text_input(f"API key nhận dạng ({env})", value=os.getenv(env, ""), type="password",
                                help="Groq: lấy key miễn phí tại console.groq.com" if asr_mode == "groq" else None)
    has_demucs = audio.demucs_available()
    use_demucs = st.checkbox("Tách giọng khỏi nhạc nền (Demucs)", value=False, disabled=not has_demucs,
                             help="Chưa cài Demucs. Cài bằng: venv\\Scripts\\python -m pip install demucs"
                             if not has_demucs else "Chậm hơn nhưng nhận dạng chính xác hơn, giữ được nhạc nền khi lồng tiếng.")
    st.divider()
    default_voice = speakers.VOICE_PRESETS[st.selectbox(
        "Giọng mặc định (khi không lồng theo nhân vật)", list(speakers.VOICE_PRESETS), key="default_voice")]
    orig_vol = st.slider("Âm lượng âm thanh gốc (khi không tách giọng)", 0.0, 0.5, 0.08, 0.01)
    max_speed = st.slider("Tăng tốc giọng tối đa", 1.0, 1.8, 1.5, 0.05)
    st.divider()
    glossary = st.text_area("Bảng thuật ngữ / tên nhân vật", key="glossary",
                            placeholder="李明 = Lý Minh\n小红 = Tiểu Hồng", height=120)
    st.divider()
    two_voices = st.toggle("🎭 Chỉ dùng 1 giọng nam + 1 giọng nữ", value=True, key="two_voices",
                           help="Bật: mọi câu của vai nam đọc cùng 1 giọng nam, mọi câu vai nữ cùng 1 giọng nữ "
                                "(hợp với phim 2 vai chính). Tắt: mỗi nhân vật một giọng riêng (vẫn đúng giới tính).")
    auto_start = st.toggle("🤖 Tự chạy ngay khi chọn video", value=True, key="auto_start",
                           help="Chọn video xong là 5 agent tự chạy nối tiếp nhau, không cần bấm gì. "
                                "Trong lúc chạy đừng bấm/đổi ô nào trên trang (sẽ làm dừng giữa chừng).")
    max_rounds = st.slider("Số lần kiểm duyệt - sửa tối đa", 1, 5, 3, key="max_rounds",
                           help="Agent 5 chưa duyệt thì quay lại bước bị lỗi để sửa, tối đa số lần này.")

st.title("🎬 Hệ thống dịch phim AI")
if "flash" in st.session_state:
    st.success(st.session_state.pop("flash"))

# ---------------- Chọn video (+ dọn dẹp khi người dùng xoá) ----------------
CLEAN_FILES = ["meta.json", "audio16k.wav", "audio44k.wav", "background.wav", "vi.srt", "dub.wav", "preview.wav"]
CLEAN_DIRS = ["demucs", "tts_cache"]


def clean_project(d: Path, delete_source: bool):
    """Xoa ket qua nhan dang/dich cua 1 du an. Giu lai video da xuat (output_*).
    segments.json duoc doi ten thanh segments_backup.json de lo tay con khoi phuc duoc."""
    seg = d / "segments.json"
    if seg.exists():
        seg.replace(d / "segments_backup.json")
    for name in CLEAN_FILES:
        (d / name).unlink(missing_ok=True)
    for name in CLEAN_DIRS:
        shutil.rmtree(d / name, ignore_errors=True)
    if delete_source:
        for f in d.glob("source.*"):
            f.unlink(missing_ok=True)


def new_episode():
    """Nut 'Lam tap moi': bo chon video hien tai, GIU NGUYEN moi ket qua da lam (khong xoa gi)."""
    cur = st.session_state.get("cur_project")
    if cur:  # nho ten bo phim cua tap vua lam -> tap sau dung chung ho so giong (giu nguyen nhan vat)
        st.session_state["last_series"] = st.session_state.get(f"series_{Path(cur['pdir']).name}") or ""
    st.session_state["src_path"] = ""
    st.session_state["up_n"] = st.session_state.get("up_n", 0) + 1  # doi key -> o tai len trong lai
    st.session_state.pop("cur_project", None)
    bump()
    flash("Sẵn sàng làm tập mới: tải video lên hoặc dán đường dẫn. Kết quả các tập trước vẫn được giữ nguyên.")


UP_KEY = f"src_up_{st.session_state.get('up_n', 0)}"


def on_source_change(key: str, mode: str):
    """Chi chay khi NGUOI DUNG xoa file tai len / xoa duong dan."""
    val = st.session_state.get(key)
    empty = val is None if mode == "upload" else not (val or "").strip()
    cur = st.session_state.get("cur_project")
    if empty and cur and cur["mode"] == mode:
        d = Path(cur["pdir"])
        clean_project(d, delete_source=mode == "upload" and cur.get("own_source", False))
        st.session_state.pop("cur_project")
        bump()
        flash(f"Đã xoá kết quả nhận dạng của '{d.name}' (bản sao lưu: segments_backup.json). "
              "Các video đã xuất (output_...) vẫn được giữ.")


up = st.file_uploader("Tải video lên", type=["mp4", "mkv", "avi", "mov", "webm", "mp3", "wav"],
                      key=UP_KEY, on_change=on_source_change, args=(UP_KEY, "upload"))
path_in = st.text_input("Hoặc dán đường dẫn file trên máy (khuyên dùng với phim lớn)",
                        placeholder=r"D:\Phim\phim1.mp4",
                        key="src_path", on_change=on_source_change, args=("src_path", "path"))

video, pdir = None, None
if up:
    pdir = WORK / safe(Path(up.name).stem)
    pdir.mkdir(exist_ok=True)
    video = pdir / ("source" + Path(up.name).suffix.lower())
    if not video.exists() or video.stat().st_size != up.size:
        video.write_bytes(up.getbuffer())
elif path_in.strip():
    p = Path(path_in.strip().strip('"'))
    if p.is_file():
        # file nam san trong workspace (vd. workspace\p1\source.mp4) -> dung lai thu muc do
        in_work = p.resolve().parent.parent == WORK.resolve()
        pdir = p.resolve().parent if in_work else WORK / safe(p.stem)
        pdir.mkdir(exist_ok=True)
        video = p
    else:
        st.error("Không tìm thấy file này.")

if not video:
    st.info("Hãy tải video lên hoặc dán đường dẫn để bắt đầu.")
    st.stop()

st.session_state["cur_project"] = {"pdir": str(pdir), "mode": "upload" if up else "path",
                                   "own_source": bool(up) and video.parent == pdir}
st.button("🆕 Làm tập mới", key="btn_new_top", on_click=new_episode,
          help="Bỏ chọn video này để làm tập khác. Không xoá gì: kết quả tập này vẫn giữ, mở lại là có.")

seg_file = pdir / "segments.json"
meta_file = pdir / "meta.json"
wav16 = pdir / "audio16k.wav"
segs = json.loads(seg_file.read_text(encoding="utf-8")) if seg_file.exists() else []
meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}


def save(s):
    seg_file.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")


def save_meta():
    meta_file.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def progress():
    bar = st.progress(0.0, text="Bắt đầu...")
    return lambda p, msg="": bar.progress(min(max(p, 0.0), 1.0), text=msg)


try:
    duration, has_video, has_audio = probe(str(video), video.stat().st_mtime)
except Exception as e:
    st.error(f"Không đọc được file (ffprobe): {e}")
    st.stop()

st.caption(f"📁 {video.name} · {duration / 60:.1f} phút · thư mục làm việc: {pdir}"
           + ("" if has_video else " · chỉ có âm thanh") + ("" if has_audio else " · ⚠️ không có tiếng"))
out_sub = pdir / "output_sub.mp4"
out_dub = pdir / ("output_dub.mp4" if has_video else "output_dub.m4a")
out_dub_sub = pdir / "output_dub_sub.mp4"  # ban long tieng + phu de tieng Viet
bg_file = pdir / "background.wav"


# ---------------- Các bước (dùng chung cho từng tab và chế độ tự động) ----------------
def ensure_gender(ss):
    """Uoc luong gioi tinh tu cao do giong (mien phi, < 1 giay) neu chua co."""
    if not ss or all("gender_audio" in s for s in ss) or not has_audio:
        return
    if not wav16.exists():
        audio.extract_audio(video, wav16)
    speakers.estimate_gender(wav16, ss)
    save(ss)


def step_asr(cb, whisper=None):
    if not has_audio:
        raise RuntimeError("File này không có âm thanh nên không nhận dạng được.")
    if use_demucs:
        cb(0.0, "Đang tách giọng khỏi nhạc nền (chậm)...")
        vocals, _bg = audio.separate_vocals(video, pdir)
        audio.to_16k_mono(vocals, wav16)
    else:
        cb(0.0, "Đang tách âm thanh...")
        audio.extract_audio(video, wav16)
    if asr_mode == "local":
        new, detected = asr.transcribe(wav16, src_code, whisper or whisper_choice, duration, cb)
    else:
        new, detected = asr_api.transcribe(wav16, src_code, asr_mode, asr_key, duration, cb)
    if not new:
        raise RuntimeError("Không nhận dạng được câu thoại nào.")
    speakers.estimate_gender(wav16, new)
    save(new)
    meta.clear()
    meta["lang"] = detected
    meta["whisper"] = whisper or whisper_choice
    save_meta()
    return new, detected


def need_key():
    if not api_key:
        raise RuntimeError("Chưa có Claude API key (nhập ở thanh bên hoặc trong file .env).")


def default_series(name: str) -> str:
    """'Hôn_nhân_T3' / 'Phim tập 12' / 'abc_P2' -> ten bo phim (bo so tap / phan)."""
    s = name
    while True:  # bo lan luot tu cuoi: "_T1_P2" -> "_T1" -> ""
        t = re.sub(r"[_\s-]*(T|Tập|Tap|EP|E|P|Phần|Part)\s*\d+\s*$", "", s, flags=re.I)
        if t == s:
            break
        s = t
    return re.sub(r"[_\s-]+$", "", s).replace("_", " ").strip() or name


def series_file():
    return WORK / "_series" / f"{safe(series_name or pdir.name)}.json"


def known_names():
    """Ten nhan vat da co ho so giong (cac tap truoc) -> giu ten nhat quan giua cac tap."""
    try:
        d = json.loads(series_file().read_text(encoding="utf-8"))
        return {k: v.get("gender", "") for k, v in d.items()}
    except Exception:
        return {}


def ensure_bible(ss, cb):
    """Agent 2 doc ca tap truoc: nhan vat, xung ho, thuat ngu, sua chu nhan dang sai."""
    if not meta.get("bible"):
        meta["bible"] = translate.build_bible(ss, src_code or meta.get("lang"), glossary, api_key, model, cb,
                                              known=known_names())
        save(ss)
        save_meta()
    return meta["bible"]


def step_translate(ss, cb, redo=False):
    need_key()
    if meta.get("trans_ver") != translate.TRANS_VERSION:
        redo = True  # ban dich theo cach cu (khong co boi canh) -> dich lai
    bible = ensure_bible(ss, cb)
    if redo or not all(s.get("speaker_ok") for s in ss):
        ensure_gender(ss)  # do cao do giong tung cau (mien phi) + tao audio16k.wav
        # phan vai: nhom giong + ho so giong bo phim + noi dung + khung hinh.
        # Can suy luan nhieu nhung tra ve rat it chu -> dung Sonnet tru khi da chon Opus
        rep = casting.cast_speakers(ss, wav16, video if has_video and cast_frames else None, bible, api_key,
                                    model if "opus" in model else "claude-sonnet-5-5",
                                    profile_path=series_file(), cb=cb, log=st.write)
        meta["cast"] = rep
        save(ss)
    translate.translate_segments(ss, src_code or meta.get("lang"), glossary, api_key, model, cb=cb,
                                 on_batch=save, only_missing=not redo, bible=bible)
    meta["trans_ver"] = translate.TRANS_VERSION
    save_meta()
    return ss


def step_speakers(ss, cb):
    """Doan ten nhan vat cho ban dich cu (truoc day chua co). Rat re voi Haiku."""
    need_key()
    translate.translate_segments(ss, src_code or meta.get("lang"), glossary, api_key, model, cb=cb,
                                 on_batch=save, speakers_only=True)


def text_hash(ss):
    import hashlib
    raw = json.dumps([(s["start"], s["end"], (s.get("vi") or "").strip()) for s in ss], ensure_ascii=False)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def sub_fresh(ss):
    """Video phu de (Agent 3) da khop voi ban dich hien tai."""
    return out_sub.exists() and meta.get("sub_hash") == text_hash(ss)


def step_burn(ss):
    """Agent 3: ghep phu de tieng Viet vao video goc (file phu de chi dung noi bo)."""
    srt = subtitle.write_srt(ss, pdir / "vi.srt")
    if not has_video:
        return None
    out = subtitle.burn_in(video, srt, out_sub)
    meta["sub_hash"] = text_hash(ss)
    save_meta()
    return out


def series_voices_file():
    return series_file().with_suffix(".voices.json")


def voice_map(ss):
    """Giong da chon cho tung nhan vat: uu tien chon tay o tap nay > giong da dung o cac tap truoc."""
    try:
        prev = json.loads(series_voices_file().read_text(encoding="utf-8"))
    except Exception:
        prev = {}
    saved = {**{k: {"voice": v} for k, v in prev.items()}, **(meta.get("voices") or {})}
    return speakers.assign_voices(ss, saved, merge=two_voices)


def remember_voices(ss):
    """Luu giong cua tung nhan vat cho ca bo phim -> tap sau moi vai van giu dung giong."""
    try:
        prev = json.loads(series_voices_file().read_text(encoding="utf-8"))
    except Exception:
        prev = {}
    for k, v in voice_map(ss).items():
        if not k.startswith("Người khác") and "chưa rõ" not in k:
            prev[k] = v["voice"]
    series_voices_file().parent.mkdir(parents=True, exist_ok=True)
    series_voices_file().write_text(json.dumps(prev, ensure_ascii=False), encoding="utf-8")


def voice_fn(ss, by_char):
    return speakers.voice_for(ss, voice_map(ss), default_voice) if by_char else default_voice


def drop_tts_cache(ss, lines, by_char):
    """Xoa file giong doc da luu cua cac cau loi (bi cam) -> Agent 4 doc lai cau do."""
    v = voice_fn(ss, by_char)
    for i in lines:
        text = (ss[i].get("vi") or "").strip()
        name = dub._as_voice(v(i) if callable(v) else v)[0]
        stem = (pdir / "tts_cache" / dub._cache_name(name, text)).with_suffix("")
        for ext in (".wav", ".mp3"):
            stem.with_suffix(ext).unlink(missing_ok=True)


def step_dub(ss, cb, use_bg, with_sub=True, auto_shorten=False, by_char=True):
    """Agent 4: tao giong doc roi tron vao video DA CO PHU DE cua Agent 3 (khong ma hoa hinh lai)."""
    if by_char:
        ensure_gender(ss)

    def build():
        return dub.build_dub(ss, voice_fn(ss, by_char), pdir / "dub.wav", duration, max_speed=max_speed,
                             cb=cb, cache_dir=pdir / "tts_cache")

    wav, rep = build()
    if auto_shorten and rep["trimmed"] and api_key:
        n = len(rep["trimmed"])
        cb(0.75, f"Đang nhờ Claude rút gọn {n} dòng quá dài...")
        try:
            translate.translate_segments(ss, src_code or meta.get("lang"), glossary, api_key, model,
                                         on_batch=save, shorten=[k - 1 for k in rep["trimmed"]],
                                         bible=meta.get("bible"))
            bump()
            cb(0.8, "Tạo lại giọng cho các dòng đã rút gọn...")
            wav, rep = build()  # nho cache, chi doc lai cac dong vua sua
            rep["shortened"] = n
        except Exception as e:  # rut gon loi (vd. key sai) -> van xuat ban long tieng hien co
            rep["shorten_error"] = str(e)
    meta["trimmed"] = rep["trimmed"]
    meta["dub_rep"] = rep
    save_meta()
    burn = with_sub and has_video
    if burn and not sub_fresh(ss):  # co cau vua rut gon -> nho Agent 3 ghep lai phu de cho khop
        cb(0.85, "Ghép lại phụ đề cho khớp các câu vừa sửa...")
        step_burn(ss)
    cb(0.9, "Đang trộn giọng lồng tiếng vào video...")
    target = out_dub_sub if burn else out_dub
    dub.mix_into_video(out_sub if burn else video, wav, target, orig_vol,
                       background=bg_file if use_bg else None, has_video=has_video, has_audio=has_audio)
    (out_dub if burn else out_dub_sub).unlink(missing_ok=True)  # tranh hien ban cu khong khop
    cb(1.0, "Hoàn tất")
    return rep


def dub_result():
    """Ban long tieng moi nhat de hien thi: uu tien ban co phu de neu no moi hon."""
    if out_dub_sub.exists() and (not out_dub.exists() or out_dub_sub.stat().st_mtime >= out_dub.stat().st_mtime):
        return out_dub_sub
    return out_dub if out_dub.exists() else None


def show_dub_report(rep):
    if rep.get("shorten_error"):
        st.warning(f"Không rút gọn được các dòng quá dài: {rep['shorten_error']}")
    if rep.get("shortened"):
        st.info(f"✂️ Claude đã rút gọn {rep['shortened']} dòng quá dài và tạo lại giọng đọc cho các dòng đó.")
    if rep["skipped"]:
        st.warning("Bỏ qua các dòng: " + "; ".join(f"{k} ({v})" for k, v in rep["skipped"].items()))
    if rep["trimmed"]:
        st.warning(f"{len(rep['trimmed'])} dòng vẫn quá dài nên bị cắt bớt cuối: "
                   + ", ".join(map(str, rep["trimmed"])) + ". Có thể sửa tay ở bước 2 rồi tạo lại.")


SAVE_AS_CODE = r"""
import sys, tkinter as t, tkinter.filedialog as f
r = t.Tk(); r.withdraw(); r.attributes("-topmost", True)
ext = sys.argv[3]
p = f.asksaveasfilename(title="Lưu video", initialdir=sys.argv[1], initialfile=sys.argv[2],
                        defaultextension=ext, filetypes=[("Video", "*" + ext), ("Tất cả", "*.*")])
sys.stdout.buffer.write((p or "").encode("utf-8"))
"""


def save_as_dialog(default_name: str, ext: str) -> str:
    """Mo cua so 'Save As' cua Windows: chon thu muc + sua ten. Tra ve duong dan hoac ''."""
    import subprocess
    import sys
    start = st.session_state.get("last_save_dir") or str(Path.home() / "Videos")
    try:
        out = subprocess.run([sys.executable, "-c", SAVE_AS_CODE, start, default_name, ext],
                             capture_output=True, timeout=1800).stdout.decode("utf-8").strip()
    except Exception:
        out = ""
    if out:
        st.session_state["last_save_dir"] = str(Path(out).parent)
    return out


def save_box(res: Path, default_name: str, kp: str):
    """Nut luu video: mo cua so chon noi luu + dat ten, kem tai qua trinh duyet."""
    with st.container(border=True):
        st.markdown("**💾 Lưu video**")
        c1, c2 = st.columns(2)
        if c1.button("💾 Lưu video... (chọn thư mục & đặt tên)", type="primary", key=f"{kp}_save",
                     width="stretch", help="Mở cửa sổ Lưu của Windows (có thể nằm sau trình duyệt, xem thanh tác vụ)."):
            with st.spinner("Đang mở cửa sổ Lưu của Windows... chọn thư mục, sửa tên rồi bấm Save."):
                target = save_as_dialog(default_name, res.suffix)
            if not target:
                st.info("Đã huỷ, chưa lưu.")
            else:
                try:
                    target = Path(target)
                    if target.suffix.lower() != res.suffix.lower():
                        target = target.with_name(target.name + res.suffix)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with st.spinner("Đang sao chép video..."):
                        shutil.copy2(res, target)
                    st.success(f"Đã lưu: {target}")
                except Exception as e:
                    st.error(f"Không lưu được: {e}")
        big = res.stat().st_size >= 300_000_000
        c2.download_button("⬇️ Tải qua trình duyệt", b"" if big else res.read_bytes(),
                           file_name=f"{default_name}{res.suffix}", key=f"{kp}_dl", width="stretch",
                           disabled=big, help="Trình duyệt lưu vào thư mục Tải xuống, hoặc hỏi nơi lưu nếu bạn đã bật "
                                              "'Hỏi nơi lưu tệp' trong cài đặt trình duyệt.")


# ---------------- Điều phối 5 agent (tự động hoàn toàn) ----------------
AGENTS = {1: "🎧 Agent 1 · Nhận dạng giọng nói", 2: "🌐 Agent 2 · Dịch sang tiếng Việt",
          3: "💬 Agent 3 · Ghép phụ đề vào video", 4: "🎙️ Agent 4 · Lồng tiếng",
          5: "🔍 Agent 5 · Kiểm duyệt"}
UPGRADE = {"base": "small", "small": "medium", "medium": "large-v3"}


class Stop(Exception):
    pass


def agent(n, fn, suffix=""):
    """Chay 1 agent trong khung trang thai. Loi -> dung ca day chuyen."""
    name = AGENTS[n] + suffix
    with st.status(name, expanded=True) as stt:
        try:
            msg = fn() or "xong"
        except Exception as e:
            stt.update(label=f"{name} · ❌ {e}", state="error", expanded=True)
            raise Stop(str(e)) from e
        warn = msg.startswith("⚠️")
        stt.update(label=f"{name} · {'' if warn else '✅ '}{msg}", state="error" if warn else "complete",
                   expanded=warn)
    return msg


def final_target(o):
    return out_dub_sub if o["burn"] else out_dub


def dub_key(ss, o):
    """Dau van tay cua ban long tieng: doi cau dich / giong / cai dat -> phai long lai."""
    import hashlib
    if o["char"]:
        ensure_gender(ss)
    v = voice_fn(ss, o["char"])
    voices = [list(v(i)) if callable(v) else v for i in range(len(ss))]
    raw = json.dumps([text_hash(ss), voices, orig_vol, max_speed, o], ensure_ascii=False, default=str)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def review_ok():
    """Video hien tai da duoc Agent 5 duyet (hoac nguoi dung chap nhan) va chua bi doi sau do."""
    r = meta.get("review") or {}
    res = dub_result()
    return bool(res and (r.get("approved") or r.get("forced")) and abs(r.get("mtime", 0) - res.stat().st_mtime) < 1)


def show_review(r, ss):
    st.write(f"Điểm chất lượng: **{r['score']}%** câu không có lỗi.")
    ai = {int(k): v for k, v in r.get("ai", {}).items()}
    for x in r["issues"]:
        icon = "🔴" if x.get("nang", True) else "🟡"
        st.markdown(f"{icon} **{x['mo_ta']}** → xử lý ở Agent {x['buoc']}")
        for i in x["dong"][:5]:
            s = ss[i]
            d = ai.get(i, {})
            line = f"- #{i + 1} [{fmt_t(s['start'])}] {s['text']} → _{s.get('vi', '')}_"
            if d.get("sua"):
                line += f"  ✏️ sửa: **{d['sua']}** ({d.get('loai', '')})"
            st.markdown(line)
        if len(x["dong"]) > 5:
            st.caption(f"... và {len(x['dong']) - 5} câu khác")


def run_stages(ss, start, o, whisper=None, force_asr=False):
    box = [ss]

    def a1():
        if box[0] and not force_asr:
            return f"đã có {len(box[0])} câu, dùng lại"
        box[0], det = step_asr(progress(), whisper)
        return f"{len(box[0])} câu, ngôn ngữ {det}"

    def a2():
        todo = sum(1 for s in box[0] if translate.needs_translation(s))
        if meta.get("trans_ver") != translate.TRANS_VERSION:
            st.write("Đọc cả tập để nắm nhân vật, xưng hô và sửa chữ nghe sai, rồi dịch lại toàn bộ...")
            todo = len(box[0])
        if todo:
            step_translate(box[0], progress())
        if o["char"] and any("speaker" not in s for s in box[0] if s.get("vi")):
            st.write("Nhận diện nhân vật...")
            step_speakers(box[0], progress())
        return f"đã dịch {todo} câu" if todo else "đã dịch đủ, dùng lại"

    def a3():
        if not has_video:
            return "bỏ qua (file chỉ có âm thanh)"
        if not o["burn"]:
            return "bỏ qua (đã tắt ghép phụ đề)"
        if sub_fresh(box[0]):
            return "phụ đề đã khớp, dùng lại"
        st.write("Đang ghép phụ đề tiếng Việt vào hình (có thể mất vài phút)...")
        step_burn(box[0])
        return "đã ghép phụ đề vào video"

    def a4():
        key = dub_key(box[0], o)
        if final_target(o).exists() and meta.get("dub_key") == key:
            return "bản lồng tiếng đã khớp, dùng lại"
        rep = step_dub(box[0], progress(), o["bg"], with_sub=o["burn"], auto_shorten=o["short"], by_char=o["char"])
        show_dub_report(rep)
        meta["dub_key"] = dub_key(box[0], o)
        save_meta()
        if o["char"]:
            remember_voices(box[0])
        return "đã lồng tiếng xong"

    steps = {1: a1, 2: a2, 3: a3, 4: a4}
    for n in range(start, 5):
        agent(n, steps[n])
    return box[0]


def run_review(ss, o, rnd):
    """Agent 5. Claude chi kiem tra cac cau moi / vua sua (cau da duyet ma khong doi thi dung lai)."""
    out = {}

    def a5():
        old = meta.get("review") or {}
        checked = {int(k): v for k, v in old.get("checked", {}).items()}
        ai_all = {int(k): v for k, v in old.get("ai", {}).items()}
        cur = {i: (s.get("vi") or "").strip() for i, s in enumerate(ss) if (s.get("vi") or "").strip()}
        to_check = [i for i, v in cur.items() if checked.get(i) != v]
        ai_all = {i: v for i, v in ai_all.items() if i in cur and i not in to_check}
        st.write("Kiểm tra kỹ thuật: video, thời lượng, câu chưa dịch, giọng bị câm / bị cắt...")
        tech = review.technical(ss, dub_result() or final_target(o), duration, pdir / "dub.wav",
                                meta.get("dub_rep"), o["burn"])
        if to_check and api_key:
            st.write(f"Claude kiểm tra bản dịch {len(to_check)} câu (sai nghĩa, thiếu ý, xưng hô, tên riêng)...")
            ai_all.update(review.ai_review(ss, to_check, src_code or meta.get("lang"), glossary,
                                           api_key, model, progress(), bible=meta.get("bible")))
            checked.update({i: cur[i] for i in to_check})
        elif not api_key:
            st.warning("Chưa có Claude API key nên chỉ kiểm tra kỹ thuật, không kiểm tra bản dịch.")
        r = review.decide(ss, tech, ai_all)
        show_review(r, ss)
        res = dub_result()
        meta["review"] = {**r, "checked": {str(k): v for k, v in checked.items()}, "round": rnd,
                          "mtime": res.stat().st_mtime if res else 0}
        save_meta()
        out["r"] = r
        if r["approved"]:
            return f"ĐẠT ({r['score']}%) · được phép tải video"
        return f"⚠️ chưa đạt ({r['score']}%) → quay lại Agent {r['back_to']}"

    agent(5, a5, f" (lần {rnd})")
    return out["r"]


def apply_fixes(ss, r, o, state):
    """Sua theo muc do loi. Tra ve (buoc bat dau chay lai, model nhan dang) hoac (None, None) neu khong tu sua duoc."""
    back = r["back_to"]
    ai = {int(k): v for k, v in r.get("ai", {}).items()}
    if back == 1:
        cur = meta.get("whisper") or whisper_choice
        if cur == "auto":
            cur = "large-v3" if asr._has_cuda() else "small"
        nxt = UPGRADE.get(cur)
        if asr_mode == "local" and nxt and not state.get("asr_up"):
            state["asr_up"] = nxt
            st.info(f"↩️ Agent 5 → Agent 1: nhận dạng lại bằng model **{nxt}** (chính xác hơn, chậm hơn).")
            return 1, nxt
        st.error("Agent 5: lời thoại gốc bị nhận dạng sai quá nhiều mà không thể tự nâng cấp thêm. "
                 "Hãy bật tách giọng (Demucs) hoặc đổi cách nhận dạng ở thanh bên rồi chạy lại.")
        return None, None
    changed = 0
    if back <= 2:
        for x in r["issues"]:
            if x["buoc"] != 2:
                continue
            for i in x["dong"]:
                fix = ai.get(i, {}).get("sua", "")
                ss[i]["vi"] = fix if fix and not translate.needs_translation({"vi": fix}) else ""  # "" -> dich lai
                changed += 1
        st.info(f"↩️ Agent 5 → Agent 2: sửa {changed} câu dịch lỗi, sau đó ghép phụ đề và lồng tiếng lại.")
    if back <= 3:
        meta["sub_hash"] = None
    for x in r["issues"]:
        if x["buoc"] != 4:
            continue
        if x.get("rut_gon") and api_key:
            st.write(f"Nhờ Claude rút gọn {len(x['dong'])} câu đọc không kịp...")
            translate.translate_segments(ss, src_code or meta.get("lang"), glossary, api_key, model,
                                         on_batch=save, shorten=x["dong"], bible=meta.get("bible"))
        elif "câm" in x["mo_ta"]:
            drop_tts_cache(ss, x["dong"], o["char"])
    if back == 4:
        st.info("↩️ Agent 5 → Agent 4: lồng tiếng lại các câu bị lỗi.")
    meta["dub_key"] = None
    save(ss)
    save_meta()
    return back, None


def run_all(ss, o):
    state, start, whisper, force_asr = {}, 1, None, False
    for rnd in range(1, max_rounds + 1):
        ss = run_stages(ss, start, o, whisper, force_asr)
        r = run_review(ss, o, rnd)
        if r["approved"]:
            return ss, True
        if rnd == max_rounds:
            break
        start, whisper = apply_fixes(ss, r, o, state)
        if start is None:
            break
        force_asr = start == 1
    return ss, False


with st.container(border=True):
    st.markdown("**🤖 Dây chuyền tự động:** Agent 1 nhận dạng → Agent 2 dịch → Agent 3 ghép phụ đề → "
                "Agent 4 lồng tiếng → Agent 5 kiểm duyệt (chưa đạt thì tự quay lại bước bị lỗi để sửa)")
    a1c, a2c, a3c = st.columns(3)
    auto_char = a1c.checkbox("Lồng tiếng theo nhân vật", value=True, key="auto_char")
    auto_burn = a2c.checkbox("Ghép phụ đề vào video", value=True, key="auto_burn", disabled=not has_video)
    auto_short = a3c.checkbox("Tự rút gọn dòng quá dài", value=True, key="auto_short",
                              help="Dòng nào đọc không kịp sẽ được Claude viết ngắn lại rồi đọc lại (rất ít phí).")
    auto_bg = a1c.checkbox("Dùng nhạc nền đã tách", value=True, key="auto_bg",
                           disabled=not use_demucs and not bg_file.exists())
    cast_frames = a2c.checkbox("Dùng hình ảnh video để phân vai", value=True, key="cast_frames",
                               disabled=not has_video,
                               help="Câu nào chưa chắc ai nói, Claude xem khung hình (ai đang mở miệng, cận mặt) "
                                    "để chốt. Tốn thêm rất ít phí.")
    _guess = default_series(pdir.name)
    if not (WORK / "_series" / f"{safe(_guess)}.json").exists() and st.session_state.get("last_series"):
        _guess = st.session_state["last_series"]  # ten file khac kieu -> dung bo phim cua tap vua lam
    series_name = a3c.text_input("Tên bộ phim (nhớ giọng nhân vật qua các tập)",
                                 value=_guess, key=f"series_{pdir.name}",
                                 help="Các tập cùng tên bộ phim dùng chung hồ sơ giọng: tập sau tự nhận ra nhân vật "
                                      "và giữ đúng giọng lồng tiếng của từng vai.")
    _known = known_names()
    a3c.caption(("🎙️ Đã nhớ giọng: " + ", ".join(f"{k} ({v})" for k, v in _known.items())) if _known
                else "🎙️ Bộ phim mới: giọng nhân vật sẽ được ghi nhớ sau tập này.")
    o = {"char": auto_char, "burn": auto_burn and has_video, "short": auto_short,
         "bg": auto_bg and (use_demucs or bg_file.exists())}
    run_key = str(pdir.resolve())
    ran = st.session_state.setdefault("auto_ran", set())
    clicked = st.button("🚀 Chạy / tiếp tục 5 agent" if not review_ok() else "🔁 Chạy lại & kiểm duyệt lại",
                        type="primary", key="btn_auto",
                        help="Bước nào đã xong và không đổi sẽ được dùng lại (không tốn thêm tiền API).")
    if clicked or (auto_start and run_key not in ran and not review_ok() and has_audio):
        ran.add(run_key)
        try:
            segs, ok = run_all(segs, o)
            if ok:
                st.success("🎉 Agent 5 đã DUYỆT. Video sẵn sàng tải xuống ngay bên dưới.")
            else:
                st.error(f"Sau {max_rounds} lần sửa vẫn chưa đạt yêu cầu. Xem lỗi ở Agent 5 phía trên, sửa tay ở "
                         "tab 2 rồi bấm Chạy / tiếp tục, hoặc tăng số lần sửa ở thanh bên.")
        except Stop:
            st.error("Dây chuyền dừng lại vì có lỗi (xem agent màu đỏ). Sửa xong bấm Chạy / tiếp tục: "
                     "các bước đã xong sẽ được dùng lại.")
        bump()

    # ----- Kết quả cuối: chỉ cho tải khi Agent 5 duyệt -----
    res = dub_result()
    rv = meta.get("review") or {}
    if res and review_ok():
        st.markdown(f"### ✅ Thành phẩm đã duyệt ({rv.get('score', '?')}%)"
                    + (" · _bạn chọn bỏ qua kiểm duyệt_" if rv.get("forced") and not rv.get("approved") else ""))
        (st.video if res.suffix == ".mp4" else st.audio)(str(res))
        save_box(res, f"{pdir.name}_long_tieng", "save_final")
        st.button("🆕 Lưu xong rồi? Làm tập mới", key="btn_new_final", type="primary", on_click=new_episode,
                  help="Bỏ chọn tập này để chọn video tập tiếp theo. Kết quả tập này vẫn được giữ.")
    elif res:
        if rv and abs(rv.get("mtime", 0) - res.stat().st_mtime) < 1:
            st.warning(f"🔒 Agent 5 chưa duyệt video này ({rv.get('score', '?')}%). Chưa cho tải xuống.")
            if st.button("⚠️ Vẫn cho tải (tôi tự chịu, bỏ qua kiểm duyệt)", key="btn_force"):
                meta["review"] = {**rv, "forced": True}
                save_meta()
                st.rerun()
        else:
            st.info("🔒 Video có thay đổi sau lần kiểm duyệt gần nhất. Bấm **Chạy / tiếp tục** để Agent 5 duyệt lại "
                    "rồi mới tải được.")

t1, t2, t3, t4 = st.tabs(["1️⃣ Nhận dạng", "2️⃣ Dịch & chỉnh sửa", "3️⃣ Phụ đề", "4️⃣ Lồng tiếng"])

# ---------------- Tab 1 ----------------
with t1:
    st.write("Tách âm thanh và chuyển lời thoại thành văn bản có mốc thời gian.")
    if not has_audio:
        st.error("File này không có âm thanh nên không nhận dạng được.")
    elif st.button("▶️ Bắt đầu nhận dạng" if not segs else "▶️ Nhận dạng lại (sẽ xoá bản dịch hiện có)",
                   type="primary", key="btn_asr"):
        try:
            segs, detected = step_asr(progress())
            bump()
            flash(f"Nhận dạng xong: {len(segs)} câu, ngôn ngữ phát hiện: {detected}")
            st.rerun()
        except Exception as e:
            st.error(f"Lỗi: {e}")
    if segs:
        st.text_area("Kết quả nhận dạng", src_text(segs), height=350, disabled=True,
                     key=f"asr_{pdir.name}_{st.session_state.get('ver', 0)}")

# ---------------- Tab 2 ----------------
with t2:
    if not segs:
        st.warning("Hãy chạy bước 1 trước.")
    else:
        n_done = sum(1 for s in segs if not translate.needs_translation(s))
        trans_lang = src_code or meta.get("lang")
        st.caption(f"Đã dịch {n_done}/{len(segs)} câu · ngôn ngữ gốc: "
                   f"{translate.LANG_NAMES.get(trans_lang or '', 'tự nhận biết')} · model: {model}")
        redo = st.checkbox("Dịch lại toàn bộ (mặc định chỉ dịch câu còn trống)", value=False, key="redo")
        label = "🌐 Dịch sang tiếng Việt bằng Claude" if n_done == 0 or redo else "🌐 Dịch tiếp các câu còn trống"
        if st.button(label, type="primary", key="btn_translate", disabled=n_done == len(segs) and not redo):
            try:
                step_translate(segs, progress(), redo=redo)
                bump()
                flash("Đã dịch xong. Bạn có thể sửa trong bảng rồi bấm Lưu.")
                st.rerun()
            except Exception as e:
                bump()
                st.error(f"Lỗi dịch: {e}")
        st.caption("Sửa trực tiếp cột **Tiếng Việt** và **Nhân vật** trong bảng rồi bấm Lưu. "
                   "Cột **Tối đa** là số ký tự nên có để giọng đọc kịp.")
        df = pd.DataFrame([{"#": i + 1, "Lúc": fmt_t(s["start"]),
                            "Gốc": s["text"] + (f"  ✏️ {s['src_sua']}" if s.get("src_sua") else ""),
                            "Nhân vật": s.get("speaker", ""), "Tiếng Việt": s.get("vi", ""),
                            "Tối đa": translate.max_chars(segs, i)} for i, s in enumerate(segs)])
        edited = st.data_editor(
            df, key=f"ed_{pdir.name}_{st.session_state.get('ver', 0)}", hide_index=True, height=480,
            disabled=["#", "Lúc", "Gốc", "Tối đa"], num_rows="fixed", width="stretch",
            column_config={"#": st.column_config.NumberColumn(width="small"),
                           "Lúc": st.column_config.TextColumn(width="small"),
                           "Tối đa": st.column_config.NumberColumn(width="small"),
                           "Gốc": st.column_config.TextColumn(width="medium"),
                           "Nhân vật": st.column_config.TextColumn(width="small"),
                           "Tiếng Việt": st.column_config.TextColumn(width="large")})
        if st.button("💾 Lưu chỉnh sửa", key="btn_save"):
            roles = translate.cast(meta.get("bible"))
            for i, row in enumerate(edited.to_dict("records")):
                segs[i]["vi"] = str(row["Tiếng Việt"] or "").strip()
                new_sp = str(row["Nhân vật"] or "").strip()
                if new_sp != segs[i].get("speaker", ""):  # doi nguoi noi -> gioi tinh theo nhan vat moi
                    segs[i]["speaker"] = new_sp
                    g = roles.get(new_sp) or ("nữ" if "nữ" in new_sp.lower() else "nam" if "nam" in new_sp.lower() else "")
                    if g:
                        segs[i]["gender"], segs[i]["speaker_ok"] = g, True
                    else:
                        segs[i].pop("speaker_ok", None)
            save(segs)
            bump()
            flash("Đã lưu chỉnh sửa.")
            st.rerun()

# ---------------- Tab 3 ----------------
with t3:
    if not any(s.get("vi") for s in segs):
        st.warning("Hãy dịch xong ở bước 2 trước.")
    else:
        if not has_video:
            st.info("File chỉ có âm thanh nên không ghép phụ đề vào hình được.")
        elif st.button("🔥 Ghép lại phụ đề vào video", key="btn_burn"):
            with st.spinner("Đang ghép (có thể mất vài phút)..."):
                try:
                    st.success(f"Xong: {step_burn(segs)}")
                except Exception as e:
                    st.error(f"Lỗi: {e}")
        if out_sub.exists():
            st.caption("Bản xem trước (chưa lồng tiếng). Video tải xuống chỉ mở sau khi Agent 5 duyệt.")
            st.video(str(out_sub))

# ---------------- Tab 4 ----------------
with t4:
    if not any(s.get("vi") for s in segs):
        st.warning("Hãy dịch xong ở bước 2 trước.")
    else:
        st.write("Tạo giọng đọc tiếng Việt, căn theo thời gian câu gốc rồi trộn vào video (cần internet cho edge-tts).")
        by_char = st.checkbox("🎭 Lồng tiếng theo nhân vật (mỗi nhân vật một giọng)", value=True, key="by_char")
        if by_char:
            ensure_gender(segs)
            missing = sum(1 for s in segs if s.get("vi") and "speaker" not in s)
            if missing:
                c1, c2 = st.columns([3, 1])
                c1.info(f"{missing} câu chưa có tên nhân vật (bản dịch cũ). Hiện đang chia giọng theo "
                        "giới tính đoán từ cao độ giọng nói. Bấm nút bên cạnh để Claude đoán tên nhân vật (rất rẻ).")
                if c2.button("🧑‍🤝‍🧑 Nhận diện nhân vật", key="btn_spk"):
                    try:
                        step_speakers(segs, progress())
                        bump()
                        st.rerun()
                    except Exception as e:
                        st.error(f"Lỗi: {e}")
            vm = voice_map(segs)
            vdf = pd.DataFrame([{"Nhân vật": k, "Giới": v["gender"], "Số câu": v["lines"], "Giọng": v["voice"]}
                                for k, v in vm.items()])
            st.caption("Đổi giọng cho từng nhân vật ở cột **Giọng** (tên nhân vật sửa ở bảng bước 2). "
                       "Vai nam chỉ nhận giọng Nam, vai nữ chỉ nhận giọng Nữ: chọn sai giới sẽ không được áp dụng.")
            vedit = st.data_editor(
                vdf, key=f"voices_{pdir.name}_{st.session_state.get('ver', 0)}", hide_index=True,
                disabled=["Nhân vật", "Giới", "Số câu"], num_rows="fixed", width="stretch",
                column_config={"Giọng": st.column_config.SelectboxColumn(
                    options=list(speakers.VOICE_PRESETS), required=True)})
            new_voices = {r["Nhân vật"]: {"voice": r["Giọng"]} for r in vedit.to_dict("records")}
            if new_voices != {k: {"voice": v["voice"]} for k, v in vm.items()}:
                meta["voices"] = {**meta.get("voices", {}), **new_voices}
                save_meta()
            with st.expander("🔊 Nghe thử giọng"):
                pv = st.selectbox("Giọng", list(speakers.VOICE_PRESETS), key="preview_voice")
                if st.button("Nghe thử", key="btn_preview"):
                    try:
                        _w, _r = dub.build_dub([{"start": 0, "end": 3, "vi": "Xin chào, đây là giọng lồng tiếng thử."}],
                                               speakers.VOICE_PRESETS[pv], pdir / "preview.wav", 4,
                                               cache_dir=pdir / "tts_cache")
                        st.audio(str(_w))
                    except Exception as e:
                        st.error(f"Lỗi: {e}")
        use_bg = False
        if bg_file.exists():
            use_bg = st.checkbox("Dùng nhạc nền đã tách (Demucs) thay cho âm thanh gốc", value=True, key="use_bg")
        dub_sub = st.checkbox("Ghép phụ đề tiếng Việt vào bản lồng tiếng", value=True, key="dub_sub",
                              disabled=not has_video)
        dub_short = st.checkbox("Tự rút gọn dòng quá dài bằng Claude (rất ít phí)", value=True,
                                key="dub_short", disabled=not api_key)
        n_lines = sum(1 for s in segs if (s.get("vi") or "").strip())
        cache_dir = pdir / "tts_cache"
        n_cached = len(list(cache_dir.glob("*.mp3"))) if cache_dir.exists() else 0
        if dub_result() is None and n_cached:
            st.info(f"Lần lồng tiếng trước **chưa xong** (đã có giọng cho khoảng {min(n_cached, n_lines)}/{n_lines} câu). "
                    "Bấm Tạo bản lồng tiếng để chạy tiếp từ chỗ dừng, các câu đã có không phải đọc lại.")
        st.caption(f"⏱️ {n_lines} câu: tạo giọng có thể mất vài phút (máy chủ Microsoft hay bắt chờ). "
                   "**Trong lúc chạy đừng bấm nút hay thay đổi ô nào trên trang**, vì như vậy sẽ huỷ việc "
                   "đang làm (nếu lỡ bấm, bấm Tạo lại sẽ chạy tiếp từ chỗ dừng).")
        if st.button("🎙️ Tạo bản lồng tiếng", type="primary", key="btn_dub"):
            try:
                show_dub_report(step_dub(segs, progress(), use_bg, with_sub=dub_sub and has_video,
                                         auto_shorten=dub_short, by_char=by_char))
                st.success("Xong!")
            except Exception as e:
                st.error(f"Lỗi: {e}")
        res = dub_result()
        if res:
            st.caption("🎬 Bản lồng tiếng có phụ đề" if res == out_dub_sub else "🎬 Bản lồng tiếng (không phụ đề)")
            (st.video if res.suffix == ".mp4" else st.audio)(str(res))
            if review_ok():
                save_box(res, f"{pdir.name}_long_tieng", "save_dub")
            else:
                st.info("🔒 Chưa được tải: video cần Agent 5 duyệt. Bấm **🚀 Chạy / tiếp tục 5 agent** ở trên.")
        else:
            st.info("🎬 Chưa có video lồng tiếng. Dây chuyền tự động ở trên sẽ tạo, hoặc bấm **🎙️ Tạo bản lồng tiếng**.")
