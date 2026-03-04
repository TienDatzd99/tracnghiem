import re
import json
import random
import unicodedata
from pathlib import Path
from typing import List, Tuple, Optional


def read_txt(path: Path) -> str:
    for enc in ("utf-8", "utf-8-sig", "cp1258", "cp1252"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Không đọc được file TXT: {path}")


def read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError("Thiếu thư viện 'pypdf'. Cài bằng: pip install pypdf") from exc

    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def read_docx(path: Path) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise ImportError("Thiếu thư viện 'python-docx'. Cài bằng: pip install python-docx") from exc

    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs)


def read_doc(path: Path) -> str:
    try:
        import textract  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "File .doc cần thư viện 'textract' (pip install textract). Khuyến nghị đổi sang .docx để ổn định hơn."
        ) from exc

    raw = textract.process(str(path))
    return raw.decode("utf-8", errors="ignore")


def read_input_file(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".txt":
        return read_txt(path)
    if ext == ".pdf":
        return read_pdf(path)
    if ext == ".docx":
        return read_docx(path)
    if ext == ".doc":
        return read_doc(path)
    raise ValueError("Chỉ hỗ trợ: .txt, .doc, .docx, .pdf")


def preprocess_question(user_query: str, history: str = "") -> str:
    merged = f"{history} {user_query}".strip().lower()
    merged = re.sub(r"\s+", " ", merged)
    if not merged:
        return "trắc nghiệm từ văn bản"
    return merged


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\r", "\n")
    text = re.sub(r"\n+", ". ", text)
    text = re.sub(r"([a-zà-ỹ0-9])\.([A-ZÀ-Ỹ])", r"\1. \2", text)
    text = re.sub(r"([a-zà-ỹ0-9])\:([A-ZÀ-Ỹ])", r"\1: \2", text)
    text = re.sub(r"([0-9])([A-Za-zÀ-Ỹà-ỹ])", r"\1 \2", text)
    text = re.sub(r"([A-Za-zÀ-Ỹà-ỹ])([0-9])", r"\1 \2", text)
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_noisy_fragment(text: str) -> bool:
    t = text.lower()
    if re.search(r"^câu\s*\d+\s*:\s*", t):
        return True
    if re.search(r"^[abcd]\s*[\.)]\s+", t):
        return True
    bad_markers = (
        "context:",
        "generate question",
        "generate distractors",
        "<extra_id_",
        "theo đoạn văn, nhận định nào đúng",
        "câu hỏi trắc nghiệm",
    )
    return any(marker in t for marker in bad_markers)


def compact_choice(text: str, max_words: int = 18) -> str:
    text = clean_phrase(text)
    words = text.split()
    if len(words) > max_words:
        text = " ".join(words[:max_words])
    return text.strip(" ,;:.!?-+")


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?;])\s+|(?<=\))\s+(?=[A-ZÀ-Ỹ])", text)
    cleaned = []
    for part in parts:
        item = clean_phrase(part)
        if not item:
            continue
        if is_noisy_fragment(item):
            continue
        if 40 <= len(item) <= 320:
            cleaned.append(item)
    return cleaned


def extract_atomic_facts(source_text: str, max_facts: int = 120) -> List[str]:
    facts: List[str] = []
    seen = set()

    for sent in split_sentences(source_text):
        sent = clean_phrase(sent)
        if len(sent) < 40:
            continue
        if sent in seen:
            continue
        seen.add(sent)
        facts.append(sent)
        if len(facts) >= max_facts:
            return facts

    if len(facts) < max_facts:
        for chunk in chunks_from_text(source_text, words_per_chunk=80):
            chunk = clean_phrase(chunk)
            if len(chunk) < 50:
                continue
            if chunk in seen:
                continue
            seen.add(chunk)
            facts.append(chunk)
            if len(facts) >= max_facts:
                break

    return facts


def chunks_from_text(text: str, words_per_chunk: int = 110) -> List[str]:
    words = text.split()
    chunks = []
    for i in range(0, len(words), words_per_chunk):
        chunk = " ".join(words[i : i + words_per_chunk]).strip()
        if len(chunk) >= 50:
            chunks.append(chunk)
    return chunks


def looks_like_mcq_content(text: str) -> bool:
    lower = text.lower()
    q_hits = len(re.findall(r"\bcâu\s*\d+\s*:", lower))
    option_hits = len(re.findall(r"(^|\s)[abcd]\s*[\.)]\s", lower))
    question_hits = lower.count("theo đoạn văn")
    return q_hits >= 3 or (q_hits >= 1 and option_hits >= 4) or question_hits >= 3


def is_bad_answer(answer: str) -> bool:
    answer = answer.strip()
    if len(answer) < 8:
        return True
    if len(answer) > 140:
        return True
    if len(answer.split()) < 2:
        return True
    if re.fullmatch(r"[\W_]+", answer):
        return True
    if answer.count("?") > 0:
        return True
    if is_noisy_fragment(answer):
        return True
    alpha_chars = len(re.findall(r"[A-Za-zÀ-Ỹà-ỹ]", answer))
    if alpha_chars / max(1, len(answer)) < 0.55:
        return True
    return False


def clean_phrase(phrase: str) -> str:
    phrase = phrase.strip(" -,:;.!?+\t\n\r")
    phrase = re.sub(r"\s+", " ", phrase)
    phrase = re.sub(r"^(về|là|gồm|bao gồm|nhằm|để)\s+", "", phrase, flags=re.IGNORECASE)
    return phrase.strip()


def normalize_for_compare(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^\wÀ-ỹ\s]", " ", text, flags=re.UNICODE)
    tokens = [t for t in text.split() if len(t) > 2]
    stop = {
        "theo", "đoạn", "văn", "nội", "dung", "nào", "mô", "tả", "đúng", "về",
        "là", "của", "trong", "những", "được", "với", "một", "các", "cho", "khi",
        "đó", "này", "đang", "phải", "sự", "và", "hay", "từ"
    }
    return [t for t in tokens if t not in stop]


def overlap_ratio(question: str, answer: str) -> float:
    q_tokens = set(normalize_for_compare(question))
    a_tokens = set(normalize_for_compare(answer))
    if not a_tokens:
        return 0.0
    return len(q_tokens & a_tokens) / max(1, len(a_tokens))


def summarize_answer(answer: str, max_words: int = 10) -> str:
    ans = clean_phrase(answer)
    words = ans.split()
    if len(words) <= max_words:
        return ans
    return " ".join(words[:max_words]).strip() + "..."


def detect_topic(context: str) -> str:
    context = clean_phrase(context)
    parts = re.split(r"[.:;]", context)
    for p in parts:
        p = clean_phrase(p)
        if 10 <= len(p) <= 80:
            return p
    words = context.split()
    return " ".join(words[:12]).strip() if words else "đoạn văn"


def rewrite_question_from_context(context: str, answer: str) -> str:
    topic = detect_topic(context)
    short_ans = summarize_answer(answer)
    if short_ans and not is_bad_answer(short_ans):
        return f"Theo đoạn văn, nhận định nào đúng về '{topic}'?"
    return f"Theo đoạn văn, ý chính liên quan đến '{topic}' là gì?"


def extract_answer_from_sentence(sentence: str) -> str:
    patterns = [
        r"\blà\s+([^.;:]{12,180})",
        r"\bbao gồm\s+([^.;:]{12,180})",
        r"\bthể hiện\s+([^.;:]{12,180})",
        r"\bnhằm\s+([^.;:]{12,160})",
        r"\bphản ánh\s+([^.;:]{12,160})",
        r"\bđòi hỏi\s+([^.;:]{12,160})",
    ]

    for pat in patterns:
        m = re.search(pat, sentence, flags=re.IGNORECASE)
        if m:
            cand = clean_phrase(m.group(1))
            cand = compact_choice(cand, max_words=20)
            if not is_bad_answer(cand):
                return cand

    words = sentence.split()
    if len(words) >= 12:
        mid = words[4:18]
        cand = clean_phrase(" ".join(mid))
        cand = compact_choice(cand, max_words=16)
        if not is_bad_answer(cand):
            return cand

    return ""


def build_candidates(text: str, max_candidates: int = 100) -> List[Tuple[str, str]]:
    candidates: List[Tuple[str, str]] = []
    seen = set()

    for sent in split_sentences(text):
        if "?" in sent:
            continue
        if len(normalize_for_compare(sent)) < 7:
            continue
        ans = extract_answer_from_sentence(sent)
        if not ans:
            continue
        key = (sent, ans)
        if key in seen:
            continue
        seen.add(key)
        candidates.append((sent, ans))
        if len(candidates) >= max_candidates:
            return candidates

    if len(candidates) < max_candidates:
        for chunk in chunks_from_text(text):
            chunk = clean_phrase(chunk)
            if is_noisy_fragment(chunk):
                continue
            if len(normalize_for_compare(chunk)) < 10 or len(chunk) > 260:
                continue
            ans = extract_answer_from_sentence(chunk)
            if not ans:
                continue
            key = (chunk, ans)
            if key in seen:
                continue
            seen.add(key)
            candidates.append((chunk, ans))
            if len(candidates) >= max_candidates:
                break

    return candidates


def build_answer_pool(candidates: List[Tuple[str, str]]) -> List[str]:
    pool = []
    seen = set()
    for _, ans in candidates:
        ans = clean_phrase(ans)
        ans = compact_choice(ans, max_words=18)
        if is_bad_answer(ans):
            continue
        if len(ans.split()) > 18:
            continue
        key = ans.lower()
        if key in seen:
            continue
        seen.add(key)
        pool.append(ans)
    return pool


def load_model(model_dir: Path):
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    except ImportError as exc:
        raise ImportError(
            "Thiếu thư viện AI. Hãy cài bằng:\n"
            "  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121\n"
            "  pip install transformers sentencepiece"
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir)).to(device)
    model.eval()
    return tokenizer, model, device


def clean_generation(text: str) -> str:
    text = text.strip()
    text = re.sub(r"<extra_id_\d+>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_distractors(text: str, answer: str) -> List[str]:
    text = clean_generation(text)
    if not text:
        return []

    parts = [p.strip(" -•\t") for p in text.split("|")]
    cleaned = []
    answer_norm = clean_phrase(answer).lower()
    seen = set()

    for p in parts:
        p = clean_phrase(p)
        p = compact_choice(p, max_words=18)
        if not p:
            continue
        if p.lower() == answer_norm:
            continue
        if len(p.split()) < 2:
            continue
        key = p.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(p)
    return cleaned


def ensure_question(text: str, context: str, answer: str) -> str:
    text = clean_generation(text)

    if not text or "?" not in text or len(text.split()) < 6:
        return rewrite_question_from_context(context, answer)

    if overlap_ratio(text, answer) >= 0.55:
        return rewrite_question_from_context(context, answer)

    if len(text.split()) > 30:
        return rewrite_question_from_context(context, answer)

    if not text.endswith("?"):
        text = text.rstrip(".!;") + "?"
    return text


def generate_question(tokenizer, model, device, context: str, answer: str) -> str:
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Thiếu thư viện 'torch'. Hãy cài trước khi sinh câu hỏi.") from exc

    prompt = f"generate question: context: {context} answer: {answer}"
    encoded = tokenizer(prompt, max_length=512, truncation=True, return_tensors="pt").to(device)

    with torch.no_grad():
        out = model.generate(
            **encoded,
            max_length=96,
            min_length=14,
            num_beams=6,
            no_repeat_ngram_size=3,
            repetition_penalty=1.12,
            length_penalty=1.1,
            early_stopping=True,
        )

    decoded = tokenizer.decode(out[0], skip_special_tokens=True)
    return ensure_question(decoded, context, answer)


def generate_distractors(
    tokenizer,
    model,
    device,
    context: str,
    question: str,
    answer: str,
    answer_pool: List[str],
    n_distractors: int = 3,
) -> List[str]:
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Thiếu thư viện 'torch'. Hãy cài trước khi sinh đáp án nhiễu.") from exc

    prompt = f"generate distractors: context: {context} question: {question} answer: {answer}"
    encoded = tokenizer(prompt, max_length=512, truncation=True, return_tensors="pt").to(device)

    with torch.no_grad():
        out = model.generate(
            **encoded,
            max_length=90,
            min_length=12,
            num_beams=6,
            no_repeat_ngram_size=3,
            repetition_penalty=1.1,
            length_penalty=1.0,
            early_stopping=True,
        )

    decoded = tokenizer.decode(out[0], skip_special_tokens=True)
    distractors = parse_distractors(decoded, answer)

    answer_norm = clean_phrase(answer).lower()
    answer_tokens = set(normalize_for_compare(answer))
    context_tokens = set(normalize_for_compare(context + " " + question))

    def is_valid_distractor(candidate: str) -> bool:
        c = compact_choice(candidate, max_words=18)
        if is_bad_answer(c):
            return False
        c_norm = c.lower()
        if c_norm == answer_norm:
            return False
        c_tokens = set(normalize_for_compare(c))
        if not c_tokens:
            return False
        if len(answer_tokens & c_tokens) / max(1, len(c_tokens | answer_tokens)) >= 0.8:
            return False
        if len(c_tokens & context_tokens) / max(1, len(c_tokens)) < 0.15:
            return False
        return True

    distractors = [compact_choice(d, max_words=18) for d in distractors if is_valid_distractor(d)]

    if len(distractors) < n_distractors:
        scored = []
        for candidate in answer_pool:
            c = compact_choice(candidate, max_words=18)
            if not is_valid_distractor(c):
                continue
            c_tokens = set(normalize_for_compare(c))
            overlap = len(c_tokens & context_tokens) / max(1, len(c_tokens))
            scored.append((overlap, c))

        scored.sort(key=lambda x: x[0], reverse=True)
        for _, c in scored:
            if c.lower() in {d.lower() for d in distractors}:
                continue
            distractors.append(c)
            if len(distractors) >= n_distractors:
                break

    return distractors[:n_distractors]


def build_mcq_item(
    item_id: int,
    question: str,
    answer: str,
    distractors: List[str],
    context: str,
) -> Optional[dict]:
    answer = compact_choice(answer, max_words=18)
    if is_bad_answer(answer):
        return None

    options = [answer] + [compact_choice(d, max_words=18) for d in distractors if compact_choice(d, max_words=18)]
    uniq = []
    seen = set()
    for op in options:
        if is_bad_answer(op):
            continue
        key = op.lower()
        if key in seen:
            continue
        seen.add(key)
        uniq.append(op)

    if len(uniq) < 4:
        return None

    options = uniq[:4]
    random.shuffle(options)
    letters = ["A", "B", "C", "D"]
    correct_idx = options.index(answer)

    return {
        "id": item_id,
        "question": question,
        "answer": answer,
        "choices": options,
        "correct_letter": letters[correct_idx],
        "context": context,
    }


def choose_model_dir(base_dir: Path) -> str:
    _ = base_dir
    model_id = "mrm8488/t5-base-finetuned-question-generation-ap"
    env_model = __import__("os").environ.get("MCQ_SEQ2SEQ_MODEL", "").strip()
    if env_model:
        model_id = env_model
    return model_id


def save_outputs(output_dir: Path, qa_items: List[dict]):
    output_dir.mkdir(parents=True, exist_ok=True)

    questions_file = output_dir / "generated_questions.txt"
    answers_file = output_dir / "generated_answers.txt"
    combined_file = output_dir / "generated_qa.json"

    with questions_file.open("w", encoding="utf-8") as fq, answers_file.open("w", encoding="utf-8") as fa:
        for i, item in enumerate(qa_items, start=1):
            fq.write(f"Câu {i}: {item['question']}\n")
            for j, choice in enumerate(item["choices"]):
                fq.write(f"  {chr(65 + j)}. {choice}\n")
            fq.write("\n")

            fa.write(f"Câu {i}: {item['correct_letter']} - {item['answer']}\n")

    combined_file.write_text(json.dumps(qa_items, ensure_ascii=False, indent=2), encoding="utf-8")

    return questions_file, answers_file, combined_file


def main():
    base_dir = Path(__file__).resolve().parent

    print("=== MCQ Generator (TXT/DOC/DOCX/PDF) ===")
    file_path = input("Nhập đường dẫn file văn bản: ").strip().strip('"')
    input_path = Path(file_path)

    if not input_path.exists():
        print("❌ Không tìm thấy file.")
        return

    try:
        n_questions = int(input("Nhập số câu hỏi cần tạo: ").strip())
    except ValueError:
        print("❌ Số câu hỏi không hợp lệ.")
        return

    if n_questions <= 0:
        print("❌ Số câu hỏi phải > 0.")
        return

    try:
        normalized_query = preprocess_question("tạo câu hỏi trắc nghiệm từ văn bản")
        model_dir = choose_model_dir(base_dir)
        print(f"📦 Dùng model: {model_dir}")
        print(f"🔎 Normalized query: {normalized_query}")

        raw_text = read_input_file(input_path)
        text = normalize_text(raw_text)
        if len(text) < 80:
            print("❌ Nội dung file quá ngắn để tạo câu hỏi.")
            return
        if looks_like_mcq_content(text):
            print("❌ File đầu vào có vẻ là bộ câu hỏi trắc nghiệm đã sinh sẵn. Hãy dùng văn bản gốc (bài học/tài liệu) để tạo câu hỏi chất lượng hơn.")
            return

        facts = extract_atomic_facts(text, max_facts=max(120, n_questions * 6))
        if not facts:
            print("❌ Không tách được fact từ văn bản.")
            return

        candidates = build_candidates(" ".join(facts), max_candidates=max(120, n_questions * 6))
        if not candidates:
            print("❌ Không trích xuất được cặp (context, answer) từ văn bản.")
            return

        answer_pool = build_answer_pool(candidates)

        tokenizer, model, device = load_model(model_dir)
        print(f"🧠 Device: {device}")

        qa_items = []
        used = set()
        idx = 0

        while len(qa_items) < n_questions and idx < len(candidates):
            context, answer = candidates[idx]
            idx += 1

            if (context, answer) in used:
                continue
            used.add((context, answer))

            question = generate_question(tokenizer, model, device, context, answer)
            distractors = generate_distractors(
                tokenizer,
                model,
                device,
                context=context,
                question=question,
                answer=answer,
                answer_pool=answer_pool,
                n_distractors=3,
            )

            mcq = build_mcq_item(
                item_id=len(qa_items) + 1,
                question=question,
                answer=answer,
                distractors=distractors,
                context=context,
            )
            if mcq is None:
                continue
            qa_items.append(mcq)

        if not qa_items:
            print("❌ Không tạo được câu hỏi nào.")
            return

        out_dir = base_dir / "generated_output"
        qf, af, jf = save_outputs(out_dir, qa_items)

        print("\n✅ Hoàn tất!")
        print(f"- Đã tạo: {len(qa_items)} câu hỏi")
        print(f"- File câu hỏi: {qf}")
        print(f"- File đáp án : {af}")
        print(f"- File tổng hợp JSON: {jf}")

    except Exception as e:
        print(f"❌ Lỗi: {e}")


if __name__ == "__main__":
    main()
