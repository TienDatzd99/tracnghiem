# Fine-tuning LoRA với Llama 3 8B cho MCQ

## 1) Cài dependencies

```powershell
pip install -r requirements_lora.txt
```

Mặc định script dùng model công khai: `unsloth/llama-3-8b-Instruct-bnb-4bit`.

Nếu muốn dùng model Meta chính thức (`meta-llama/Meta-Llama-3-8B-Instruct`) thì cần quyền truy cập và đăng nhập Hugging Face:

```powershell
huggingface-cli login
```

## 2) Chuẩn bị dataset SFT

Dữ liệu nguồn đang dùng: `training_questions_merged.json`.

```powershell
python lora_prepare_dataset.py --input training_questions_merged.json --shuffle
```

Output mặc định:

- `lora_data/mcq_sft_dataset.json`
- `lora_data/mcq_sft_dataset.jsonl`

## 3) Train LoRA (QLoRA 4-bit)

```powershell
python lora_finetune_llama3.py ^
  --model unsloth/llama-3-8b-Instruct-bnb-4bit ^
  --dataset lora_data/mcq_sft_dataset.json ^
  --output lora_output/llama3-mcq-lora ^
  --epochs 2 ^
  --batch-size 1 ^
  --grad-accum 8 ^
  --max-length 768
```

Chạy kiểm tra nhanh pipeline (1 step):

```powershell
python lora_finetune_llama3.py --max-steps 1 --batch-size 1 --grad-accum 1
```

Gợi ý VRAM:

- 16GB+: dùng cấu hình trên.
- 12GB: giảm `--max-length 512`, tăng `--grad-accum`.

## 4) Suy luận với adapter LoRA

```powershell
python lora_infer_llama3_mcq.py ^
  --base-model unsloth/llama-3-8b-Instruct-bnb-4bit ^
  --adapter lora_output/llama3-mcq-lora ^
  --context "Nhà nước là tổ chức duy nhất có quyền lực công cộng đặc biệt..."
```

Output JSON mặc định: `generated_output/llama3_lora_mcq.json`.

## 5) Gợi ý nâng chất lượng

- Tăng dữ liệu đồng nhất theo 1 môn/1 domain mỗi lần train.
- Giữ định dạng nhãn ổn định: `Câu hỏi`, `A/B/C/D`, `Đáp án đúng`.
- Ưu tiên train theo từng vòng ngắn (1-2 epochs) rồi đánh giá, tránh overfit.
