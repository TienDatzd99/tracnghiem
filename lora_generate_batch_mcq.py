import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


SYSTEM_PROMPT = (
    "Bạn là trợ lý tạo câu hỏi trắc nghiệm tiếng Việt. "
    "Bắt buộc trả về đúng định dạng:\n"
    "Câu hỏi: ...\nA. ...\nB. ...\nC. ...\nD. ...\nĐáp án đúng: <A|B|C|D>"
)


def parse_mcq_block(text: str) -> Dict:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    question = ""
    choices: List[str] = []
    answer_letter = ""

    for ln in lines:
        lower_ln = ln.lower()
        if lower_ln.startswith("câu hỏi:") or lower_ln.startswith("question:"):
            question = ln.split(":", 1)[1].strip()
        elif re.match(r"^[A-Da-d][\.|\)]\s+", ln):
            choices.append(re.sub(r"^[A-Da-d][\.|\)]\s+", "", ln).strip())
        elif lower_ln.startswith("đáp án đúng") or lower_ln.startswith("đáp án") or lower_ln.startswith("answer"):
            m = re.search(r"\b([A-D])\b", ln.upper())
            if m:
                answer_letter = m.group(1)

    if not question:
        for ln in lines:
            if ln.endswith("?") and len(ln) >= 10:
                question = ln
                break

    if len(choices) < 4:
        letter_map = {}
        for ln in lines:
            m = re.match(r"^([A-Da-d])[\.|\)]\s+(.+)$", ln)
            if m:
                letter_map[m.group(1).upper()] = m.group(2).strip()
        if all(k in letter_map for k in ["A", "B", "C", "D"]):
            choices = [letter_map["A"], letter_map["B"], letter_map["C"], letter_map["D"]]

    if not answer_letter and choices:
        answer_prefixes = (
            "đáp án đúng",
            "đáp án",
            "answer",
        )
        for ln in lines:
            if ln.lower().startswith(answer_prefixes):
                for idx, c in enumerate(choices):
                    if c and c.lower() in ln.lower():
                        answer_letter = chr(ord("A") + idx)
                        break
                if answer_letter:
                    break

    return {
        "question": question,
        "choices": choices[:4],
        "correct_letter": answer_letter,
        "raw": text,
    }


def load_contexts(path: Path, limit: int) -> List[str]:
    lines = [" ".join(x.split()).strip() for x in path.read_text(encoding="utf-8").splitlines()]
    contexts = []
    seen = set()
    for line in lines:
        if len(line) < 40:
            continue
        key = line.lower()
        if key in seen:
            continue
        seen.add(key)
        contexts.append(line)
        if len(contexts) >= limit:
            break
    return contexts


def extract_contexts_from_text(text: str, limit: int) -> List[str]:
    raw = str(text).replace("\r", "\n")
    lines = [" ".join(x.split()).strip() for x in raw.splitlines()]
    contexts: List[str] = []
    seen = set()
    for line in lines:
        if len(line) < 40:
            continue
        key = line.lower()
        if key in seen:
            continue
        seen.add(key)
        contexts.append(line)
        if len(contexts) >= limit:
            break

    if len(contexts) < max(3, limit // 3):
        blob = " ".join(lines).strip()
        sentences = re.split(r"(?<=[.!?;])\s+", blob)
        for sent in sentences:
            s = " ".join(sent.split()).strip()
            if len(s) < 40:
                continue
            key = s.lower()
            if key in seen:
                continue
            seen.add(key)
            contexts.append(s)
            if len(contexts) >= limit:
                break

    if len(contexts) < max(3, limit // 3):
        words = " ".join(lines).split()
        step = 70
        for i in range(0, len(words), step):
            chunk = " ".join(words[i : i + step]).strip()
            if len(chunk) < 60:
                continue
            key = chunk.lower()
            if key in seen:
                continue
            seen.add(key)
            contexts.append(chunk)
            if len(contexts) >= limit:
                break

    return contexts


def load_lora_generator(base_model: str, adapter: str):
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def _load_model(cpu_offload: bool):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=cpu_offload,
        )
        return AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            torch_dtype=torch.float16,
            device_map="auto",
        )

    try:
        base_model_obj = _load_model(cpu_offload=False)
    except ValueError as exc:
        msg = str(exc).lower()
        if "dispatched on the cpu or the disk" in msg or "enough gpu ram" in msg:
            base_model_obj = _load_model(cpu_offload=True)
        else:
            raise

    model = PeftModel.from_pretrained(base_model_obj, adapter)
    model.eval()
    return tokenizer, model


def generate_items_from_contexts(
    contexts: List[str],
    count: int,
    tokenizer,
    model,
    max_new_tokens: int = 220,
    temperature: float = 0.35,
    top_p: float = 0.9,
) -> List[Dict]:
    items: List[Dict] = []

    for context in contexts:
        user_prompt = (
            "Tạo 1 câu hỏi trắc nghiệm từ ngữ cảnh sau. "
            "Yêu cầu: 4 lựa chọn A/B/C/D, chỉ 1 đáp án đúng, tránh mơ hồ.\n\n"
            f"Ngữ cảnh: {context}"
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        generated_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        parsed = parse_mcq_block(generated_text)

        if not parsed["question"] or len(parsed["choices"]) != 4 or parsed["correct_letter"] not in {"A", "B", "C", "D"}:
            continue

        correct_idx = ord(parsed["correct_letter"]) - ord("A")
        parsed["answer"] = parsed["choices"][correct_idx]
        parsed["context"] = context
        items.append(parsed)
        if len(items) >= count:
            break

    return items


def save_outputs(items: List[Dict], output_dir: Path, prefix: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    questions_file = output_dir / f"{prefix}_questions.txt"
    answers_file = output_dir / f"{prefix}_answers.txt"
    json_file = output_dir / f"{prefix}_qa.json"

    with questions_file.open("w", encoding="utf-8") as fq, answers_file.open("w", encoding="utf-8") as fa:
        for i, item in enumerate(items, start=1):
            fq.write(f"Câu {i}: {item['question']}\n")
            for idx, c in enumerate(item["choices"]):
                fq.write(f"  {chr(65 + idx)}. {c}\n")
            fq.write("\n")

            correct = item.get("correct_letter", "")
            correct_text = ""
            if correct in {"A", "B", "C", "D"}:
                correct_text = item["choices"][ord(correct) - ord("A")]
            fa.write(f"Câu {i}: {correct} - {correct_text}\n")

    json_file.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved: {questions_file}")
    print(f"Saved: {answers_file}")
    print(f"Saved: {json_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate batch MCQ using Llama3 LoRA adapter")
    parser.add_argument("--base-model", default="unsloth/llama-3-8b-Instruct-bnb-4bit")
    parser.add_argument("--adapter", default="lora_output/llama3-mcq-lora")
    parser.add_argument("--input-context", default="source_corpus.txt")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--temperature", type=float, default=0.35)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--output-dir", default="generated_output")
    parser.add_argument("--prefix", default="llama3_lora_generated")
    args = parser.parse_args()

    contexts = load_contexts(Path(args.input_context), args.count * 3)
    if not contexts:
        raise ValueError("No valid contexts found.")
    tokenizer, model = load_lora_generator(args.base_model, args.adapter)
    items = generate_items_from_contexts(
        contexts=contexts,
        count=args.count,
        tokenizer=tokenizer,
        model=model,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    for i in range(len(items)):
        print(f"Generated {i + 1}/{args.count}")

    if not items:
        raise ValueError("No valid MCQ generated.")

    save_outputs(items, Path(args.output_dir), args.prefix)


if __name__ == "__main__":
    main()
