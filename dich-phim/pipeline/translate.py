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
Quy tắc:
- Dịch đúng nghĩa, giữ giọng điệu và quan hệ xưng hô giữa nhân vật (anh/em, huynh/muội, ta/ngươi... tùy bối cảnh).
- Phải nói kịp trong thời gian câu gốc: mỗi dòng KHÔNG dài hơn "max_chars" ký tự. Tiếng Việt thường dài hơn
  tiếng Trung, nên dịch thoát ý, bỏ từ đệm và chủ ngữ thừa, dùng từ ngắn
  (vd. "Cậu tâm trạng không tốt à?" -> "Cậu buồn à?"), nhưng giữ đúng ý chính và xưng hô.
- Tên riêng dịch nhất quán, tuân theo bảng thuật ngữ nếu có. Tên người Trung dùng âm Hán Việt.
- Lời thoại có thể bị nhận dạng sai chính tả; hãy suy luận theo ngữ cảnh.
- Đoán người nói mỗi câu theo ngữ cảnh: "speaker" = tên nhân vật bằng tiếng Việt (giữ nhất quán giữa các câu,
  để "" nếu không đoán được), "gender" = "nam" hoặc "nữ" (để "" nếu không rõ).
- Chỉ trả về JSON thuần: một mảng các object {"id": số, "vi": "bản dịch", "speaker": "...", "gender": "..."},
  đủ mọi id, không giải thích, không markdown."""

TTS_CPS = 11.0     # giong edge-tts tieng Viet doc ~11 ky tu/giay (do thuc te)
SPEED_ROOM = 1.35  # cho phep tang toc giong ~1.35 lan van nghe tu nhien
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


def translate_segments(segs, src_lang, glossary, api_key, model, batch=40, cb=None,
                       on_batch=None, only_missing=True, shorten=None, speakers_only=False):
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
            if speakers_only:
                item["vi"] = segs[i].get("vi", "")
            else:
                item["seconds"] = round(segs[i]["end"] - segs[i]["start"], 1)
                item["max_chars"] = max_chars(segs, i, SPEED_ROOM if shorten is None else 1.2)
            if shorten is not None:
                item["vi_hien_tai"] = segs[i].get("vi", "")
            payload.append(item)
        # ngu canh: 5 cau goc ngay truoc lo (khong phu thuoc lo khac -> chay song song duoc)
        context = [{"src": s["text"], **({"vi": s["vi"]} if s.get("vi") else {})}
                   for s in segs[max(0, idx[0] - 5):idx[0]]]

        user = f"Ngôn ngữ gốc: {lang}.\n"
        if gloss:
            user += f"Bảng thuật ngữ (gốc = tiếng Việt):\n{gloss}\n"
        if context:
            user += "Các câu liền trước (chỉ để tham khảo ngữ cảnh, KHÔNG xử lý):\n"
            user += json.dumps(context, ensure_ascii=False) + "\n"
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
