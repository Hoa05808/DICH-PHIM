"""Buoc 5: Dich bang Claude API, theo lo, co ngu canh va bang thuat ngu.
- Toi uu chi phi: mac dinh Claude Haiku 5.5 (re nhat), effort "low" (it token suy nghi).
- Toi uu toc do: cac lo chay song song.
- Luu sau moi lo, bo qua cau da dich -> loi giua chung chay lai khong mat tien dich lai.
- Kem ten nhan vat + gioi tinh cho tung cau de long tieng theo nhan vat."""
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import anthropic

MODELS = {"Haiku 5.5 · rẻ nhất, nhanh nhất": "claude-haiku-5-5",
          "Sonnet 5.5 · dịch hay hơn, ~20 lần giá": "claude-sonnet-5-5",
          "Opus 5.5 · tốt nhất, đắt nhất": "claude-opus-5-5"}

LANG_NAMES = {"zh": "tiếng Trung", "en": "tiếng Anh", "ko": "tiếng Hàn", "ja": "tiếng Nhật",
              "th": "tiếng Thái", "fr": "tiếng Pháp", "es": "tiếng Tây Ban Nha",
              "ru": "tiếng Nga", "de": "tiếng Đức"}

SYSTEM = """Bạn là dịch giả phim chuyên nghiệp, dịch lời thoại sang tiếng Việt tự nhiên để LỒNG TIẾNG.
Thứ tự ưu tiên: (1) ĐÚNG NGHĨA, đủ ý  (2) xưng hô đúng quan hệ  (3) tự nhiên như người Việt nói  (4) ngắn gọn.
Quy tắc:
- Dịch đúng và ĐỦ ý của câu gốc. Không được bỏ ý chính, không đổi nghĩa chỉ để câu ngắn hơn.
- Xưng hô theo "BỐI CẢNH PHIM" bên dưới (nếu có) và giữ NHẤT QUÁN suốt phim, không lúc "anh" lúc "cậu",
  lúc "ta" lúc "tôi". Lời dẫn / độc thoại nội tâm của nhân vật chính dùng một ngôi thống nhất.
- "max_chars" là độ dài NÊN CÓ để đọc kịp: hãy cố gắng gọn (bỏ từ đệm, chủ ngữ thừa: "Cậu tâm trạng không
  tốt à?" -> "Cậu buồn à?"), nhưng nếu gọn hơn sẽ mất ý thì được phép dài hơn max_chars khoảng 30%.
- Tên riêng dịch nhất quán theo bảng thuật ngữ / bối cảnh phim. Tên người Trung dùng âm Hán Việt.
- Câu gốc là kết quả nhận dạng giọng nói nên có thể sai chữ đồng âm (vd. 训面 thực ra là 训练,
  不对的事情 trong quân đội có thể là 部队的事情). Nếu có "src_sua" thì dùng nó; nếu không, hãy tự suy
  luận chữ đúng theo ngữ cảnh rồi mới dịch, đừng dịch máy móc chữ sai.
- Nếu dòng có "nguoi_noi" thì ĐÓ LÀ NGƯỜI NÓI ĐÃ XÁC ĐỊNH: dùng nó để chọn xưng hô (người nói xưng gì, gọi người
  nghe là gì) và trả lại đúng tên đó trong "speaker".
- Nếu không có "nguoi_noi", đoán người nói mỗi câu theo ngữ cảnh: "speaker" = tên nhân vật bằng tiếng Việt (giữ nhất quán giữa các câu,
  để "" nếu không đoán được), "gender" = "nam" hoặc "nữ" (để "" nếu không rõ).
- Chỉ trả về JSON thuần: một mảng các object {"id": số, "vi": "bản dịch", "speaker": "...", "gender": "..."},
  đủ mọi id, không giải thích, không markdown."""

TTS_CPS = 11.0     # giong edge-tts tieng Viet doc ~11 ky tu/giay (do thuc te)
SPEED_ROOM = 1.5   # long tieng duoc tang toc toi 1.5 lan -> cho phep cau dai hon, it bi cat y
TRANS_VERSION = 4  # doi cach dich -> tu dich lai ban cu (4: phan vai bang nhom giong + hinh anh)

SPK_SYSTEM = """Bạn xác định NGƯỜI NÓI cho từng dòng thoại phim để lồng tiếng đúng vai.
Mỗi dòng: "id", "t" (giây bắt đầu), "src" (lời thoại gốc), "hz" (cao độ giọng đo từ âm thanh, 0 = không đo được),
"giong" (nhóm giọng G1, G2... do máy so vân tay giọng; không có = câu quá ngắn).
Cách xác định, theo thứ tự:
0. NHÓM GIỌNG là căn cứ mạnh nhất: các câu cùng nhóm gần như chắc chắn cùng một người, hai nhóm khác nhau thường là
   hai người (nhưng một người có thể bị tách thành vài nhóm khi khóc, hét, thì thầm hoặc lời dẫn có hiệu ứng).
   Hãy gán mỗi nhóm cho một nhân vật dựa trên nội dung các câu trong nhóm, rồi giữ nhất quán. Nếu có "GIỌNG ĐÃ BIẾT"
   (khớp hồ sơ giọng từ các tập trước) thì ưu tiên gán theo đó.
1. Nội dung và mạch hội thoại: hỏi - đáp thường luân phiên giữa hai người; ai gọi ai, ai xưng gì, ai đang được nhắc tới.
2. Cao độ giọng: trên 200 Hz thường là NỮ, dưới 150 Hz thường là NAM. Có thể sai khi có nhạc nền, nói chồng tiếng,
   hoặc đo nhầm quãng tám (giọng nữ đôi khi đo ra 90-110 Hz). Nhiều dòng liền nhau có cao độ ổn định và cùng mạch
   thường là cùng một người. Khi nội dung và cao độ mâu thuẫn, cân nhắc cả hai theo mạch hội thoại.
3. Lời dẫn / độc thoại nội tâm (kể ở ngôi thứ nhất) thuộc về nhân vật kể chuyện.
CHỈ dùng tên trong "NHÂN VẬT". Người phụ không có trong danh sách: "Người khác (nam)" hoặc "Người khác (nữ)".
Chỉ trả về JSON thuần: mảng {"id": số, "speaker": "tên"} đủ mọi id, không giải thích, không markdown."""

BIBLE_SYSTEM = """Bạn là biên kịch đọc toàn bộ lời thoại một tập phim (kết quả nhận dạng giọng nói, có thể sai chữ đồng âm)
để chuẩn bị BỐI CẢNH cho dịch giả lồng tiếng Việt. Chỉ trả về JSON thuần (không markdown):
{"tom_tat": "tóm tắt nội dung 2-4 câu",
 "nhan_vat": [{"goc": "tên gốc", "vi": "tên tiếng Việt (Hán Việt)", "gioi": "nam|nữ", "vai": "vai trò / quan hệ"}],
 "xung_ho": ["Lục Trạch nói với Khương Ninh (vợ chồng mới cưới): xưng 'anh', gọi 'em'",
             "Khương Ninh nói với Lục Trạch: xưng 'em' (khi giận: 'tôi'), gọi 'anh'",
             "lời dẫn / độc thoại nội tâm của Khương Ninh: xưng 'tôi'"],
 "thuat_ngu": ["từ gốc = cách dịch", ...],
 "sua_nhan_dang": [{"id": số dòng, "dung": "câu gốc đã sửa chữ bị nghe sai"}]}
"xung_ho" PHẢI dùng đại từ TIẾNG VIỆT cụ thể (anh/em, tôi/cô, ta/ngươi, chị dâu...) theo quan hệ, tuổi tác, thời đại,
không ghi 我/你. Ví dụ trên chỉ minh hoạ định dạng, tên thật lấy từ lời thoại.
Xác định đúng ai là người kể chuyện (lời dẫn ở ngôi thứ nhất) dựa vào nội dung, đừng đoán bừa.
"sua_nhan_dang" chỉ gồm các dòng chắc chắn bị nghe sai chữ (đồng âm, vô nghĩa so với ngữ cảnh)."""
WORKERS = 4        # so lo dich chay cung luc


def max_chars(segs, i, room=SPEED_ROOM):
    """So ky tu toi da de giong doc kip truoc cau tiep theo."""
    s = segs[i]
    nxt = segs[i + 1]["start"] if i + 1 < len(segs) else s["end"] + 1.0
    avail = max(nxt - s["start"], s["end"] - s["start"], 0.3)
    return max(6, int(avail * TTS_CPS * room))


import re as _re
_CJK = _re.compile(r"[぀-ヿ㐀-鿿가-힯]")


def needs_translation(s) -> bool:
    """Cau chua dich: trong, hoac ban dich con chu Han/Nhat/Han Quoc (model bo sot)."""
    vi = (s.get("vi") or "").strip()
    return not vi or bool(_CJK.search(vi))


def parse_glossary(text: str) -> str:
    lines = [l.strip() for l in text.splitlines() if "=" in l]
    return "\n".join(lines)


def _parse_json(text: str):
    a, b = text.find("["), text.rfind("]")
    if a == -1 or b == -1:
        raise ValueError("Không tìm thấy JSON trong câu trả lời")
    return json.loads(text[a:b + 1])


def _effort_kwargs(model: str) -> dict:
    """Effort thap -> it token suy nghi (tinh tien nhu token dau ra). Chi cac model ho tro."""
    if any(model.startswith(p) for p in ("claude-haiku-5", "claude-sonnet-5", "claude-opus-5",
                                         "claude-opus-4-6", "claude-opus-4-7", "claude-opus-4-8",
                                         "claude-sonnet-4-6", "claude-fable")):
        return {"output_config": {"effort": "low"}}
    return {}


def _call(client, model, user, idx):
    """Goi Claude cho 1 lo, thu lai toi da 3 lan. Tra ve {id: object}."""
    mapping, last_err = {}, None
    extra = _effort_kwargs(model)
    for attempt in range(3):
        try:
            resp = client.messages.create(model=model, max_tokens=16000, system=SYSTEM,
                                          messages=[{"role": "user", "content": user}], **extra)
            text = "".join(getattr(c, "text", "") for c in resp.content)
            for d in _parse_json(text):
                if isinstance(d, dict) and "id" in d:
                    mapping[int(d["id"])] = d
            if all(i in mapping for i in idx):
                return mapping, None
            last_err = ValueError("Kết quả thiếu một số dòng")
        except anthropic.AuthenticationError as e:
            raise RuntimeError(
                "Claude API key không hợp lệ hoặc đã bị xoá (lỗi 401). Hãy tạo key mới ở "
                "console.anthropic.com → API Keys, dán vào file .env (ANTHROPIC_API_KEY=...) "
                "hoặc ô key ở thanh bên, rồi chạy lại run.bat.") from e
        except anthropic.PermissionDeniedError as e:
            raise RuntimeError(f"Key không có quyền dùng model '{model}' hoặc tài khoản bị khoá: {e}") from e
        except anthropic.NotFoundError as e:
            raise RuntimeError(f"Không tìm thấy model '{model}': {e}") from e
        except anthropic.BadRequestError as e:
            msg = str(e).lower()
            if "credit" in msg or "balance" in msg:
                raise RuntimeError("Tài khoản Claude hết tiền. Vào console.anthropic.com → Billing để nạp thêm.") from e
            if extra and ("effort" in msg or "output_config" in msg):
                extra = {}  # model khong ho tro effort -> bo di
            last_err = e
        except Exception as e:
            last_err = e
        time.sleep(2 * (attempt + 1))
    return mapping, last_err


def _ask_json_obj(client, model, system, user):
    extra = _effort_kwargs(model)
    last = None
    for attempt in range(3):
        try:
            resp = client.messages.create(model=model, max_tokens=16000, system=system,
                                          messages=[{"role": "user", "content": user}], **extra)
            text = "".join(getattr(c, "text", "") for c in resp.content)
            a, b = text.find("{"), text.rfind("}")
            return json.loads(text[a:b + 1])
        except anthropic.AuthenticationError as e:
            raise RuntimeError("Claude API key không hợp lệ hoặc đã bị xoá (lỗi 401).") from e
        except anthropic.BadRequestError as e:
            msg = str(e).lower()
            if "credit" in msg or "balance" in msg:
                raise RuntimeError("Tài khoản Claude hết tiền. Vào console.anthropic.com → Billing để nạp thêm.") from e
            if extra and ("effort" in msg or "output_config" in msg):
                extra = {}
            last = e
        except Exception as e:
            last = e
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Không tạo được bối cảnh phim: {last}")


def build_bible(segs, src_lang, glossary, api_key, model, cb=None, chunk=500, known=None):
    """Doc CA TAP truoc khi dich: tom tat, nhan vat, xung ho, thuat ngu, sua chu nhan dang sai.
    Ghi s["src_sua"] cho cac dong duoc sua. Tra ve dict bible."""
    client = anthropic.Anthropic(api_key=api_key, max_retries=3)
    lang = LANG_NAMES.get(src_lang or "", "ngôn ngữ gốc")
    gloss = parse_glossary(glossary or "")
    bible = {"tom_tat": "", "nhan_vat": [], "xung_ho": [], "thuat_ngu": []}
    for k in range(0, len(segs), chunk):
        if cb:
            cb(k / len(segs), "Đọc cả tập để nắm nhân vật, xưng hô, sửa chữ nghe sai...")
        lines = "\n".join(f"{i}. {segs[i]['text']}" for i in range(k, min(k + chunk, len(segs))))
        user = f"Ngôn ngữ gốc: {lang}.\n"
        if gloss:
            user += f"Bảng thuật ngữ bắt buộc:\n{gloss}\n"
        if known:
            user += ("Nhân vật đã biết từ các tập trước (nếu xuất hiện, DÙNG ĐÚNG tên tiếng Việt này trong \"vi\"): "
                     + "; ".join(f"{n} ({g})" for n, g in known.items()) + "\n")
        if k:
            user += "Bối cảnh đã biết từ phần trước (bổ sung, giữ nhất quán):\n" + json.dumps(bible, ensure_ascii=False) + "\n"
        user += "Lời thoại (số dòng. câu):\n" + lines
        d = _ask_json_obj(client, model, BIBLE_SYSTEM, user)
        if d.get("tom_tat"):
            bible["tom_tat"] = (bible["tom_tat"] + " " + str(d["tom_tat"])).strip()
        known = {n.get("goc") for n in bible["nhan_vat"]}
        bible["nhan_vat"] += [n for n in d.get("nhan_vat", []) if isinstance(n, dict) and n.get("goc") not in known]
        for key in ("xung_ho", "thuat_ngu"):
            bible[key] += [x for x in d.get(key, []) if isinstance(x, str) and x not in bible[key]]
        for f in d.get("sua_nhan_dang", []):
            try:
                i = int(f["id"])
            except (KeyError, TypeError, ValueError):
                continue
            if k <= i < len(segs) and str(f.get("dung", "")).strip() and f["dung"] != segs[i]["text"]:
                segs[i]["src_sua"] = str(f["dung"]).strip()
    if cb:
        cb(1.0, "Đã nắm bối cảnh phim")
    return bible


def cast(bible):
    """{ten tieng Viet: 'nam'|'nữ'} cua cac nhan vat trong boi canh phim."""
    out = {}
    for n in (bible or {}).get("nhan_vat", []):
        name = str(n.get("vi") or n.get("goc") or "").strip()
        m = _re.match(r"^(.*?)\s*\((.*)\)$", name)
        if m and m.group(1).strip() == m.group(2).strip():  # "Chu Lập Tiêu (Chu Lập Tiêu)" -> "Chu Lập Tiêu"
            name = m.group(1).strip()
        g = str(n.get("gioi", "")).strip().lower()
        if name and g in ("nam", "nữ", "nu"):
            out[name] = "nữ" if g != "nam" else "nam"
    return out


def assign_speakers(segs, bible, api_key, model, cb=None, batch=150, groups=None, known=None, profiles=None):
    """Xac dinh nguoi noi TUNG DONG truoc khi dich (nhom giong + noi dung + mach hoi thoai + cao do giong).
    groups  = {i: "G1"...} nhom giong;  known = {"G1": ("Ten", do_giong)} khop ho so cac tap truoc;
    profiles = {ten: {"gender"}} nhan vat da co ho so giong.
    Ghi s["speaker"], s["gender"] (theo gioi tinh cua nhan vat) va s["speaker_ok"]=True."""
    client = anthropic.Anthropic(api_key=api_key, max_retries=3)
    groups, known = groups or {}, known or {}
    roles = cast(bible)
    for name, p in (profiles or {}).items():  # nhan vat tu cac tap truoc
        if p.get("gender") in ("nam", "nữ"):
            roles.setdefault(name, p["gender"])
    roles_txt = "; ".join(f"{k} ({v})" for k, v in roles.items()) or "(chưa rõ - tự đặt tên ngắn, nhất quán)"
    known_txt = "; ".join(f"{g} = {n} (giống {s:.2f})" for g, (n, s) in known.items())
    extra = _effort_kwargs(model)
    done_prev = []
    for k in range(0, len(segs), batch):
        if cb:
            cb(k / len(segs), "Xác định người nói từng câu (nội dung + cao độ giọng)...")
        rows = [{"id": i, "t": round(segs[i]["start"], 1), "src": segs[i].get("src_sua") or segs[i]["text"],
                 "hz": segs[i].get("pitch", 0), **({"giong": groups[i]} if i in groups else {})}
                for i in range(k, min(k + batch, len(segs)))]
        user = bible_text(bible) + f"NHÂN VẬT: {roles_txt}\n"
        if known_txt:
            user += f"GIỌNG ĐÃ BIẾT (từ các tập trước): {known_txt}\n"
        if done_prev:
            user += "Các dòng liền trước đã xác định (tham khảo mạch):\n" + json.dumps(done_prev, ensure_ascii=False) + "\n"
        user += "Xác định người nói các dòng sau:\n" + json.dumps(rows, ensure_ascii=False)
        got, last = {}, None
        for attempt in range(3):
            try:
                resp = client.messages.create(model=model, max_tokens=16000, system=SPK_SYSTEM,
                                              messages=[{"role": "user", "content": user}], **extra)
                for d in _parse_json("".join(getattr(c, "text", "") for c in resp.content)):
                    if isinstance(d, dict) and "id" in d and str(d.get("speaker", "")).strip():
                        got[int(d["id"])] = str(d["speaker"]).strip()
                if len(got) >= len(rows) * 0.9:
                    break
            except anthropic.AuthenticationError as e:
                raise RuntimeError("Claude API key không hợp lệ hoặc đã bị xoá (lỗi 401).") from e
            except anthropic.BadRequestError as e:
                if extra and ("effort" in str(e).lower() or "output_config" in str(e).lower()):
                    extra = {}
                last = e
            except Exception as e:
                last = e
            time.sleep(2 * (attempt + 1))
        if not got and last:
            raise RuntimeError(f"Không xác định được người nói: {last}")
        for r in rows:
            i = r["id"]
            name = got.get(i)
            if not name:
                continue
            g = roles.get(name) or ("nữ" if "nữ" in name.lower() else "nam" if "nam" in name.lower() else "")
            segs[i]["speaker"], segs[i]["speaker_ok"] = name, True
            if g:
                segs[i]["gender"] = g
        done_prev = [{"src": segs[i].get("src_sua") or segs[i]["text"], "speaker": segs[i].get("speaker", ""),
                      **({"giong": groups[i]} if i in groups else {})}
                     for i in range(max(0, k + batch - 10), min(k + batch, len(segs)))]
    if cb:
        cb(1.0, "Đã xác định người nói")
    return segs


def bible_text(bible) -> str:
    if not bible:
        return ""
    out = ["BỐI CẢNH PHIM (tuân theo khi dịch):"]
    if bible.get("tom_tat"):
        out.append("Tóm tắt: " + bible["tom_tat"])
    if bible.get("nhan_vat"):
        out.append("Nhân vật: " + "; ".join(f"{n.get('goc', '')} = {n.get('vi', '')} ({n.get('gioi', '')}, {n.get('vai', '')})"
                                            for n in bible["nhan_vat"]))
    if bible.get("xung_ho"):
        out.append("Xưng hô: " + "; ".join(bible["xung_ho"]))
    if bible.get("thuat_ngu"):
        out.append("Thuật ngữ: " + "; ".join(bible["thuat_ngu"]))
    return "\n".join(out) + "\n"


def translate_segments(segs, src_lang, glossary, api_key, model, batch=40, cb=None,
                       on_batch=None, only_missing=True, shorten=None, speakers_only=False, bible=None):
    """Dich tai cho (sua segs). on_batch(segs) duoc goi sau moi lo de luu tien do.
    shorten       = chi so cac dong can RUT GON ban dich hien co.
    speakers_only = chi doan nhan vat cho cac dong da dich (khong doi ban dich)."""
    client = anthropic.Anthropic(api_key=api_key, max_retries=3)
    lang = LANG_NAMES.get(src_lang or "", "ngôn ngữ gốc (tự nhận biết)")
    gloss = parse_glossary(glossary or "")
    if shorten is not None:
        todo = sorted(i for i in set(shorten) if 0 <= i < len(segs))
    elif speakers_only:
        todo = [i for i, s in enumerate(segs) if (s.get("vi") or "").strip()]
        batch = 80
    else:
        todo = [i for i, s in enumerate(segs) if not only_missing or needs_translation(s)]
    total = len(todo)
    if not total:
        if cb:
            cb(1.0, "Không còn câu nào cần xử lý")
        return segs

    jobs = []
    for b in range(0, total, batch):
        idx = todo[b:b + batch]
        payload = []
        for i in idx:
            item = {"id": i, "text": segs[i]["text"]}
            if segs[i].get("src_sua"):
                item["src_sua"] = segs[i]["src_sua"]
            if segs[i].get("speaker_ok") and not speakers_only:
                item["nguoi_noi"] = segs[i].get("speaker", "")
            if speakers_only:
                item["vi"] = segs[i].get("vi", "")
            else:
                item["seconds"] = round(segs[i]["end"] - segs[i]["start"], 1)
                item["max_chars"] = max_chars(segs, i, SPEED_ROOM if shorten is None else 1.2)
            if shorten is not None:
                item["vi_hien_tai"] = segs[i].get("vi", "")
            payload.append(item)
        # ngu canh: 8 cau truoc + 4 cau sau lo (khong phu thuoc lo khac -> chay song song duoc)
        def ctx(rng):
            return [{"src": segs[j].get("src_sua") or segs[j]["text"],
                     **({"vi": segs[j]["vi"]} if segs[j].get("vi") else {})} for j in rng]
        before = ctx(range(max(0, idx[0] - 8), idx[0]))
        after = ctx(range(idx[-1] + 1, min(len(segs), idx[-1] + 5)))

        user = f"Ngôn ngữ gốc: {lang}.\n" + bible_text(bible)
        if gloss:
            user += f"Bảng thuật ngữ (gốc = tiếng Việt):\n{gloss}\n"
        if before:
            user += "Các câu liền trước (chỉ để tham khảo ngữ cảnh, KHÔNG xử lý):\n"
            user += json.dumps(before, ensure_ascii=False) + "\n"
        if after:
            user += "Các câu liền sau (chỉ để tham khảo, KHÔNG xử lý):\n" + json.dumps(after, ensure_ascii=False) + "\n"
        if speakers_only:
            user += ("Các câu dưới đây đã dịch xong. KHÔNG dịch lại: chỉ đoán người nói, trả về "
                     "{\"id\", \"vi\" (giữ nguyên), \"speaker\", \"gender\"}:\n")
        elif shorten is not None:
            user += ("Các bản dịch dưới đây (vi_hien_tai) quá dài, lồng tiếng không kịp. Hãy viết lại NGẮN HƠN, "
                     "tuyệt đối không quá max_chars ký tự, giữ ý chính:\n")
        else:
            user += "Dịch các dòng sau:\n"
        user += json.dumps(payload, ensure_ascii=False)
        jobs.append((idx, user))

    done, errors = 0, []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(_call, client, model, user, idx): idx for idx, user in jobs}
        for fut in as_completed(futs):  # cap nhat segs / luu / tien do o luong chinh
            idx = futs[fut]
            mapping, err = fut.result()
            for i in idx:
                d = mapping.get(i)
                if not d:
                    continue
                if not speakers_only and str(d.get("vi", "")).strip():
                    segs[i]["vi"] = str(d["vi"]).strip()
                if segs[i].get("speaker_ok"):
                    continue  # nguoi noi da xac dinh truoc (noi dung + giong) -> khong de ban dich doan lai
                if "speaker" in d:
                    segs[i]["speaker"] = str(d.get("speaker") or "").strip()
                if "gender" in d and d.get("gender") in ("nam", "nữ"):
                    segs[i]["gender"] = d["gender"]
            if err:
                errors.append(f"dòng {idx[0] + 1}: {err}")
            if on_batch:
                on_batch(segs)
            done += len(idx)
            if cb:
                cb(done / total, f"Đang xử lý {done}/{total} câu")
    if errors:
        raise RuntimeError("Một số lô bị lỗi (" + "; ".join(errors[:3]) + "). "
                           "Phần đã xong đã được lưu, bấm chạy lại để làm tiếp phần còn thiếu.")
    return segs
