import json
import os
import re
import shutil
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from pipeline import asr, asr_api, audio, dub, speakers, subtitle, translate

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


def on_source_change(key: str, mode: str):
    """Chi chay khi NGUOI DUNG xoa file tai len / xoa duong dan."""
    val = st.session_state.get(key)
    empty = val is None if key == "src_up" else not (val or "").strip()
    cur = st.session_state.get("cur_project")
    if empty and cur and cur["mode"] == mode:
        d = Path(cur["pdir"])
        clean_project(d, delete_source=mode == "upload" and cur.get("own_source", False))
        st.session_state.pop("cur_project")
        bump()
        flash(f"Đã xoá kết quả nhận dạng của '{d.name}' (bản sao lưu: segments_backup.json). "
              "Các video đã xuất (output_...) vẫn được giữ.")


up = st.file_uploader("Tải video lên", type=["mp4", "mkv", "avi", "mov", "webm", "mp3", "wav"],
                      key="src_up", on_change=on_source_change, args=("src_up", "upload"))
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


def step_asr(cb):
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
        new, detected = asr.transcribe(wav16, src_code, whisper_choice, duration, cb)
    else:
        new, detected = asr_api.transcribe(wav16, src_code, asr_mode, asr_key, duration, cb)
    if not new:
        raise RuntimeError("Không nhận dạng được câu thoại nào.")
    speakers.estimate_gender(wav16, new)
    save(new)
    meta.clear()
    meta["lang"] = detected
    save_meta()
    return new, detected


def need_key():
    if not api_key:
        raise RuntimeError("Chưa có Claude API key (nhập ở thanh bên hoặc trong file .env).")


def step_translate(ss, cb, redo=False):
    need_key()
    translate.translate_segments(ss, src_code or meta.get("lang"), glossary, api_key, model, cb=cb,
                                 on_batch=save, only_missing=not redo)
    return ss


def step_speakers(ss, cb):
    """Doan ten nhan vat cho ban dich cu (truoc day chua co). Rat re voi Haiku."""
    need_key()
    translate.translate_segments(ss, src_code or meta.get("lang"), glossary, api_key, model, cb=cb,
                                 on_batch=save, speakers_only=True)


def step_burn(ss):
    srt = subtitle.write_srt(ss, pdir / "vi.srt")
    if not has_video:
        return None
    return subtitle.burn_in(video, srt, out_sub)


def voice_map(ss):
    return speakers.assign_voices(ss, meta.get("voices"))


def step_dub(ss, cb, use_bg, with_sub=True, auto_shorten=False, by_char=True):
    if by_char:
        ensure_gender(ss)

    def build():
        v = speakers.voice_for(ss, voice_map(ss), default_voice) if by_char else default_voice
        return dub.build_dub(ss, v, pdir / "dub.wav", duration, max_speed=max_speed, cb=cb,
                             cache_dir=pdir / "tts_cache")

    wav, rep = build()
    if auto_shorten and rep["trimmed"] and api_key:
        n = len(rep["trimmed"])
        cb(0.75, f"Đang nhờ Claude rút gọn {n} dòng quá dài...")
        try:
            translate.translate_segments(ss, src_code or meta.get("lang"), glossary, api_key, model,
                                         on_batch=save, shorten=[k - 1 for k in rep["trimmed"]])
            bump()
            cb(0.8, "Tạo lại giọng cho các dòng đã rút gọn...")
            wav, rep = build()  # nho cache, chi doc lai cac dong vua sua
            rep["shortened"] = n
        except Exception as e:  # rut gon loi (vd. key sai) -> van xuat ban long tieng hien co
            rep["shorten_error"] = str(e)
    meta["trimmed"] = rep["trimmed"]
    save_meta()
    cb(0.9, "Đang trộn vào video...")
    dub.mix_into_video(video, wav, out_dub, orig_vol, background=bg_file if use_bg else None,
                       has_video=has_video, has_audio=has_audio)
    if with_sub and has_video:
        cb(0.93, "Đang ghép phụ đề tiếng Việt vào bản lồng tiếng...")
        subtitle.burn_in(out_dub, subtitle.write_srt(ss, pdir / "vi.srt"), out_dub_sub)
    else:
        out_dub_sub.unlink(missing_ok=True)  # tranh hien ban phu de cu khong khop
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
        with_srt = st.checkbox("Lưu kèm file phụ đề .srt cùng tên", value=False, key=f"{kp}_srt")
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
                        if with_srt and (pdir / "vi.srt").exists():
                            shutil.copy2(pdir / "vi.srt", target.with_suffix(".srt"))
                    st.success(f"Đã lưu: {target}")
                except Exception as e:
                    st.error(f"Không lưu được: {e}")
        big = res.stat().st_size >= 300_000_000
        c2.download_button("⬇️ Tải qua trình duyệt", b"" if big else res.read_bytes(),
                           file_name=f"{default_name}{res.suffix}", key=f"{kp}_dl", width="stretch",
                           disabled=big, help="Trình duyệt lưu vào thư mục Tải xuống, hoặc hỏi nơi lưu nếu bạn đã bật "
                                              "'Hỏi nơi lưu tệp' trong cài đặt trình duyệt.")


# ---------------- Chạy tự động 1 → 4 ----------------
with st.container(border=True):
    st.markdown("**🚀 Chạy tự động:** Agent 1 nhận dạng → Agent 2 dịch → Agent 3 phụ đề → Agent 4 lồng tiếng")
    a1, a2, a3 = st.columns(3)
    auto_skip = a1.checkbox("Bỏ qua bước đã làm xong", value=True, key="auto_skip",
                            help="Đã có kết quả nhận dạng / bản dịch thì dùng lại (tiết kiệm tiền API).")
    auto_short = a1.checkbox("Tự rút gọn dòng quá dài", value=True, key="auto_short",
                             help="Dòng nào đọc không kịp sẽ được Claude viết ngắn lại rồi đọc lại (rất ít phí).")
    auto_char = a2.checkbox("Lồng tiếng theo nhân vật", value=True, key="auto_char")
    auto_burn = a2.checkbox("Ghép phụ đề vào bản lồng tiếng", value=True, key="auto_burn", disabled=not has_video)
    auto_subonly = a3.checkbox("Xuất thêm bản chỉ có phụ đề", value=False, key="auto_subonly",
                               disabled=not has_video,
                               help="Thêm 1 lần mã hoá video nữa (chậm). Mặc định chỉ xuất bản lồng tiếng + phụ đề.")
    auto_bg = a3.checkbox("Dùng nhạc nền đã tách", value=True, key="auto_bg",
                          disabled=not use_demucs and not bg_file.exists())
    if st.button("🚀 Tự động chạy 1 → 4", type="primary", key="btn_auto"):
        ok = True
        with st.status("Agent 1 · Nhận dạng giọng nói", expanded=True) as stt:
            try:
                if auto_skip and segs:
                    st.write(f"Đã có {len(segs)} câu, dùng lại.")
                else:
                    segs, det = step_asr(progress())
                    st.write(f"Nhận dạng được {len(segs)} câu (ngôn ngữ: {det}).")
                stt.update(label="Agent 1 · Nhận dạng xong", state="complete", expanded=False)
            except Exception as e:
                stt.update(label=f"Agent 1 · Lỗi: {e}", state="error")
                ok = False
        if ok:
            with st.status("Agent 2 · Dịch sang tiếng Việt", expanded=True) as stt:
                try:
                    todo = sum(1 for s in segs if translate.needs_translation(s))
                    if auto_skip and todo == 0:
                        st.write("Đã dịch đủ, dùng lại.")
                    else:
                        step_translate(segs, progress(), redo=not auto_skip)
                        st.write("Dịch xong.")
                    if auto_char and any("speaker" not in s for s in segs if s.get("vi")):
                        st.write("Nhận diện nhân vật cho bản dịch cũ...")
                        step_speakers(segs, progress())
                    stt.update(label="Agent 2 · Dịch xong", state="complete", expanded=False)
                except Exception as e:
                    stt.update(label=f"Agent 2 · Lỗi: {e}", state="error")
                    ok = False
        if ok:
            with st.status("Agent 3 · Phụ đề", expanded=True) as stt:
                try:
                    subtitle.write_srt(segs, pdir / "vi.srt")
                    if auto_subonly and has_video:
                        st.write("Đang xuất bản chỉ có phụ đề...")
                        step_burn(segs)
                    st.write("Đã tạo file phụ đề vi.srt.")
                    stt.update(label="Agent 3 · Phụ đề xong", state="complete", expanded=False)
                except Exception as e:
                    stt.update(label=f"Agent 3 · Lỗi: {e}", state="error")
                    ok = False
        if ok:
            with st.status("Agent 4 · Lồng tiếng", expanded=True) as stt:
                try:
                    rep = step_dub(segs, progress(), auto_bg and bg_file.exists(), with_sub=auto_burn,
                                   auto_shorten=auto_short, by_char=auto_char)
                    show_dub_report(rep)
                    stt.update(label="Agent 4 · Lồng tiếng xong", state="complete", expanded=False)
                except Exception as e:
                    stt.update(label=f"Agent 4 · Lỗi: {e}", state="error")
                    ok = False
        bump()
        if ok:
            st.success(f"🎉 Hoàn tất cả 4 bước! Kết quả ở tab 4 bên dưới, thư mục: {pdir.resolve()}")
        else:
            st.error("Dừng lại vì có lỗi. Sửa xong bấm chạy lại: các bước đã xong sẽ được bỏ qua.")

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
        df = pd.DataFrame([{"#": i + 1, "Lúc": fmt_t(s["start"]), "Gốc": s["text"],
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
            for i, row in enumerate(edited.to_dict("records")):
                segs[i]["vi"] = str(row["Tiếng Việt"] or "").strip()
                segs[i]["speaker"] = str(row["Nhân vật"] or "").strip()
            save(segs)
            bump()
            flash("Đã lưu chỉnh sửa.")
            st.rerun()

# ---------------- Tab 3 ----------------
with t3:
    if not any(s.get("vi") for s in segs):
        st.warning("Hãy dịch xong ở bước 2 trước.")
    else:
        srt = subtitle.write_srt(segs, pdir / "vi.srt")
        st.download_button("⬇️ Tải file phụ đề .srt", srt.read_bytes(), file_name=f"{pdir.name}_vi.srt")
        if not has_video:
            st.info("File chỉ có âm thanh nên không ghép phụ đề vào hình được; hãy dùng file .srt.")
        elif st.button("🔥 Xuất video chỉ có phụ đề (không lồng tiếng)", key="btn_burn"):
            with st.spinner("Đang ghép (có thể mất vài phút)..."):
                try:
                    st.success(f"Xong: {step_burn(segs)}")
                except Exception as e:
                    st.error(f"Lỗi: {e}")
        if out_sub.exists():
            st.video(str(out_sub))
            save_box(out_sub, f"{pdir.name}_phu_de", "save_sub")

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
            vdf = pd.DataFrame([{"Nhân vật": k, "Số câu": v["lines"], "Giọng": v["voice"]} for k, v in vm.items()])
            st.caption("Đổi giọng cho từng nhân vật ở cột **Giọng** (tên nhân vật sửa ở bảng bước 2).")
            vedit = st.data_editor(
                vdf, key=f"voices_{pdir.name}_{st.session_state.get('ver', 0)}", hide_index=True,
                disabled=["Nhân vật", "Số câu"], num_rows="fixed", width="stretch",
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
        srt4 = subtitle.write_srt(segs, pdir / "vi.srt")
        st.download_button("⬇️ Tải file phụ đề .srt", srt4.read_bytes(), file_name=f"{pdir.name}_vi.srt",
                           key="dl_srt4")
        res = dub_result()
        if res:
            st.caption("🎬 Bản lồng tiếng có phụ đề" if res == out_dub_sub else "🎬 Bản lồng tiếng (không phụ đề)")
            (st.video if res.suffix == ".mp4" else st.audio)(str(res))
            st.caption(f"File gốc: {res.resolve()}")
            save_box(res, f"{pdir.name}_long_tieng", "save_dub")
        else:
            st.info("🎬 Chưa có video lồng tiếng. Bấm **🎙️ Tạo bản lồng tiếng** ở trên, xong video (lồng tiếng + "
                    "phụ đề) sẽ hiện ở đây, kèm nút lưu và tải xuống giống phần 3.")
