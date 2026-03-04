import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


SYSTEM_PROMPT = (
    "Bạn là trợ lý tạo câu hỏi trắc nghiệm tiếng Việt. "
    "Bắt buộc trả về đúng định dạng:\n"
    "Câu hỏi: ...\nA. ...\nB. ...\nC. ...\nD. ...\nĐáp án đúng: <A|B|C|D>"
)


def parse_mcq_block(text: str) -> dict:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    question = ""
    choices = []
    answer_letter = ""

    for ln in lines:
        if ln.lower().startswith("câu hỏi:"):
            question = ln.split(":", 1)[1].strip()
        elif re.match(r"^[A-D][\.|\)]\s+", ln):
            choices.append(re.sub(r"^[A-D][\.|\)]\s+", "", ln).strip())
        elif ln.lower().startswith("đáp án đúng"):
            m = re.search(r"([A-D])", ln.upper())
            if m:
                answer_letter = m.group(1)

    return {
        "question": question,
        "choices": choices[:4],
        "answer_letter": answer_letter,
        "raw": text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Infer MCQ with Llama 3 + LoRA adapter")
    parser.add_argument("--base-model", default="unsloth/llama-3-8b-Instruct-bnb-4bit")
    parser.add_argument("--adapter", default="lora_output/llama3-mcq-lora")
    parser.add_argument("--context", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--out", default="generated_output/llama3_lora_mcq.json")
    args = parser.parse_args()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, args.adapter)
    model.eval()

    user_prompt = (
        "Tạo 1 câu hỏi trắc nghiệm từ ngữ cảnh sau. "
        "Yêu cầu: 4 lựa chọn A/B/C/D, chỉ 1 đáp án đúng, tránh mơ hồ.\n\n"
        f"Ngữ cảnh: {args.context.strip()}"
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
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_ids = output_ids[0][inputs["input_ids"].shape[1] :]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    parsed = parse_mcq_block(generated_text)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Generated MCQ:")
    print(generated_text)
    print(f"Saved to: {out_path}")


if __name__ == "__main__":
    main()
