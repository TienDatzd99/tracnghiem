import argparse
import json
import random
from pathlib import Path
from typing import Dict, List


SYSTEM_PROMPT = (
    "Bạn là trợ lý tạo câu hỏi trắc nghiệm tiếng Việt. "
    "Luôn trả về đúng định dạng: Câu hỏi, 4 lựa chọn A/B/C/D, và Đáp án đúng."
)


def normalize_space(text: str) -> str:
    return " ".join(str(text).split()).strip()


def letters() -> List[str]:
    return ["A", "B", "C", "D"]


def build_assistant_output(question: str, choices: List[str], answer: str) -> str:
    if len(choices) < 4:
        return ""

    normalized_choices = [normalize_space(c) for c in choices[:4]]
    normalized_answer = normalize_space(answer)

    if normalized_answer not in normalized_choices:
        normalized_choices[-1] = normalized_answer

    answer_letter = "A"
    for i, c in enumerate(normalized_choices):
        if c == normalized_answer:
            answer_letter = letters()[i]
            break

    lines = [f"Câu hỏi: {normalize_space(question)}"]
    for i, c in enumerate(normalized_choices):
        lines.append(f"{letters()[i]}. {c}")
    lines.append(f"Đáp án đúng: {answer_letter}")
    return "\n".join(lines)


def build_user_prompt(context: str) -> str:
    return (
        "Tạo 1 câu hỏi trắc nghiệm từ ngữ cảnh sau. "
        "Yêu cầu: 4 phương án A/B/C/D, chỉ 1 đáp án đúng, ngắn gọn, rõ nghĩa.\n\n"
        f"Ngữ cảnh: {normalize_space(context)}"
    )


def convert_item(item: Dict) -> Dict:
    context = normalize_space(item.get("context", ""))
    question = normalize_space(item.get("question", ""))
    answer = normalize_space(item.get("answer", ""))
    choices = [normalize_space(c) for c in item.get("choices", [])]

    if not context or not question or not answer or len(choices) < 4:
        return {}

    assistant = build_assistant_output(question, choices, answer)
    if not assistant:
        return {}

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(context)},
            {"role": "assistant", "content": assistant},
        ]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare LoRA SFT dataset for Llama 3 MCQ generation")
    parser.add_argument("--input", default="training_questions_merged.json", help="Input merged training JSON")
    parser.add_argument("--out-json", default="lora_data/mcq_sft_dataset.json", help="Output JSON dataset path")
    parser.add_argument("--out-jsonl", default="lora_data/mcq_sft_dataset.jsonl", help="Output JSONL dataset path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    raw = json.loads(input_path.read_text(encoding="utf-8"))
    records = []
    for item in raw:
        converted = convert_item(item)
        if converted:
            records.append(converted)

    if args.shuffle:
        random.shuffle(records)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Prepared records: {len(records)}")
    print(f"JSON : {out_json}")
    print(f"JSONL: {out_jsonl}")


if __name__ == "__main__":
    main()
