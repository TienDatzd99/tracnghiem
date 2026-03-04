# Tài liệu chi tiết hoạt động project MCQ Generator

## 1) Mục tiêu của project

Project này tạo **câu hỏi trắc nghiệm tiếng Việt (MCQ)** từ văn bản đầu vào (`.txt`, `.doc`, `.docx`, `.pdf`) theo 2 hướng:

1. **Hướng LoRA (ưu tiên)**: dùng `Llama 3 8B Instruct` + adapter LoRA đã fine-tune để sinh trực tiếp câu hỏi + 4 lựa chọn + đáp án đúng.
2. **Hướng fallback Seq2Seq (truyền thống)**: dùng model T5 (`mrm8488/t5-base-finetuned-question-generation-ap`) để sinh câu hỏi và distractor từ các cặp `(context, answer)` trích xuất từ văn bản.

---

## 2) Thành phần chính trong project

### 2.1 Các file LoRA pipeline

- `lora_prepare_dataset.py`: chuẩn hóa dữ liệu huấn luyện về định dạng chat (`system/user/assistant`).
- `lora_finetune_llama3.py`: fine-tune LoRA theo kiểu SFT trên base model lượng tử hóa 4-bit.
- `lora_infer_llama3_mcq.py`: suy luận 1 câu MCQ từ 1 ngữ cảnh.
- `lora_generate_batch_mcq.py`: sinh hàng loạt MCQ từ file context.

### 2.2 Các file ứng dụng

- `mcq_generator_cli.py`: giao diện dòng lệnh, có pipeline fallback đầy đủ.
- `mcq_generator_gui.py`: GUI Tkinter; ưu tiên LoRA nếu tìm thấy adapter, nếu không thì tự fallback sang pipeline CLI.

### 2.3 Dữ liệu/đầu ra

- Dữ liệu train LoRA: `lora_data/mcq_sft_dataset.json`, `lora_data/mcq_sft_dataset.jsonl`.
- Adapter sau train: `lora_output/llama3-mcq-lora/`.
- Kết quả sinh câu hỏi: thư mục `generated_output/`.

---

## 3) Cách hoạt động end-to-end của project

## 3.1 Nhánh GUI (`mcq_generator_gui.py`)

### Bước 1: Đọc và làm sạch dữ liệu

- Người dùng chọn file đầu vào và số câu hỏi.
- Hệ thống đọc file theo định dạng:
  - `.txt`: đọc nhiều encoding (`utf-8`, `utf-8-sig`, `cp1258`, `cp1252`).
  - `.pdf`: dùng `pypdf`.
  - `.docx`: dùng `python-docx`.
  - `.doc`: dùng `textract`.
- Chuẩn hóa text (`normalize_text`): xử lý khoảng trắng, xuống dòng, ký tự Unicode, bỏ nhiễu HTML đơn giản.
- Kiểm tra nội dung quá ngắn hoặc có dấu hiệu là bộ MCQ đã có sẵn (`looks_like_mcq_content`) để tránh sinh “rác từ rác”.

### Bước 2: Ưu tiên LoRA nếu có adapter

- GUI kiểm tra tồn tại file:
  - `lora_output/llama3-mcq-lora/adapter_model.safetensors`
- Nếu có:
  1. Tách các dòng context đủ dài và không trùng (`extract_contexts_from_text`).
  2. Nạp base model 4-bit + adapter LoRA (`load_lora_generator`).
  3. Sinh từng câu bằng prompt chuẩn chat + sampling (`temperature`, `top_p`).
  4. Parse kết quả theo format bắt buộc:
     - `Câu hỏi: ...`
     - `A. ...` `B. ...` `C. ...` `D. ...`
     - `Đáp án đúng: <A|B|C|D>`
  5. Chỉ giữ item hợp lệ (đủ 4 lựa chọn + đáp án hợp lệ).
  6. Ghi output ra file text/json.

### Bước 3: Fallback sang pipeline Seq2Seq nếu không có LoRA

- Nếu không tìm thấy adapter LoRA, GUI dùng logic trong `mcq_generator_cli.py`:
  1. Trích xuất các fact/candidate từ văn bản.
  2. Tạo cặp `(context, answer)`.
  3. Sinh question bằng prompt `generate question: ...`.
  4. Sinh distractors bằng prompt `generate distractors: ...`.
  5. Lọc/chuẩn hóa, trộn đáp án đúng vào 4 lựa chọn.
  6. Lưu kết quả.

---

## 3.2 Nhánh CLI fallback (`mcq_generator_cli.py`)

Pipeline fallback có tính heuristic mạnh để đảm bảo chất lượng:

1. **Tiền xử lý và tách câu/fact**:
   - `split_sentences`, `extract_atomic_facts`, `chunks_from_text`.
2. **Tạo candidate `(context, answer)`**:
   - `extract_answer_from_sentence` với pattern ngôn ngữ tiếng Việt.
   - `build_candidates` loại bỏ câu hỏi/noise.
3. **Sinh câu hỏi**:
   - Model T5 tạo câu hỏi qua beam search.
   - `ensure_question` kiểm tra độ dài, dấu `?`, độ overlap với đáp án để tránh câu hỏi kém.
4. **Sinh distractor (đáp án nhiễu)**:
   - Parse output bằng `|`.
   - Lọc theo các tiêu chí chất lượng (`is_bad_answer`, overlap token, độ liên quan context).
   - Thiếu nhiễu thì bổ sung từ `answer_pool` theo score overlap hợp lý.
5. **Đóng gói MCQ**:
   - `build_mcq_item` chuẩn hóa đáp án, loại trùng, random vị trí đáp án đúng, gán `A/B/C/D`.

---

## 4) Cách model LoRA hoạt động

## 4.1 Base model và biểu diễn đầu vào

- Base model: `unsloth/llama-3-8b-Instruct-bnb-4bit`.
- Dữ liệu huấn luyện ở dạng chat messages:
  - `system`: quy tắc định dạng đầu ra MCQ.
  - `user`: yêu cầu tạo câu hỏi từ `Ngữ cảnh: ...`.
  - `assistant`: mẫu MCQ đúng format.
- `tokenizer.apply_chat_template(...)` biến messages thành chuỗi prompt huấn luyện/suy luận.

## 4.2 Cơ chế LoRA

LoRA không cập nhật toàn bộ trọng số model gốc, mà chèn nhánh low-rank vào các ma trận chiếu:

$$
W' = W + \Delta W,\quad \Delta W = B A
$$

Trong đó:

- $W$: trọng số gốc (được đóng băng).
- $A \in \mathbb{R}^{r \times d_{in}}$, $B \in \mathbb{R}^{d_{out} \times r}$ là tham số train thêm.
- `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05` (theo code hiện tại).

Target modules đang train LoRA:

- `q_proj`, `k_proj`, `v_proj`, `o_proj`
- `gate_proj`, `up_proj`, `down_proj`

=> Mục tiêu: giảm số tham số train, tiết kiệm VRAM và vẫn bám được định dạng MCQ.

## 4.3 QLoRA 4-bit trong project

Model base được nạp kiểu 4-bit với `BitsAndBytesConfig`:

- `load_in_4bit=True`
- `bnb_4bit_quant_type="nf4"`
- `bnb_4bit_use_double_quant=True`
- `compute_dtype`: `fp16` (mặc định) hoặc `bf16` khi bật cờ `--bf16`

Ý nghĩa:

- Giảm bộ nhớ đáng kể so với full-precision.
- Vẫn giữ chất lượng tốt khi kết hợp LoRA và SFT.

---

## 5) Thuật toán/pipeline train model đang sử dụng

## 5.1 Chuẩn bị dữ liệu train (`lora_prepare_dataset.py`)

Đầu vào chuẩn: mỗi item có `context`, `question`, `choices`, `answer`.

Luồng xử lý:

1. Chuẩn hóa khoảng trắng (`normalize_space`).
2. Bỏ record thiếu trường hoặc thiếu >= 4 choices.
3. Tạo output assistant theo format cứng:
   - `Câu hỏi: ...`
   - `A/B/C/D`
   - `Đáp án đúng: <letter>`
4. Nếu `answer` không trùng 1 trong 4 choices, script thay lựa chọn cuối bằng đáp án thật.
5. Gán nhãn đáp án đúng theo vị trí `A/B/C/D`.
6. Xuất 2 định dạng:
   - JSON list cho load linh hoạt.
   - JSONL cho pipeline dữ liệu lớn.

## 5.2 Huấn luyện SFT + LoRA (`lora_finetune_llama3.py`)

### Bước train chính

1. Đọc dataset JSON (`load_messages_json`).
2. Chuyển từng `messages` thành text chat template (`to_text_samples`).
3. Tạo `Dataset` từ trường `text`.
4. Khởi tạo model 4-bit + LoRA config.
5. Huấn luyện bằng `trl.SFTTrainer` với:
   - `dataset_text_field="text"`
   - `max_seq_length` từ `--max-length`
   - `packing=True` (đóng gói nhiều sample ngắn vào cùng sequence để tăng hiệu suất)
6. Lưu adapter + tokenizer vào thư mục output.

### Hyperparameters mặc định trong code

- `epochs=2.0`
- `batch_size=1`
- `grad_accum=8`
- `lr=2e-4`
- `warmup_ratio=0.05`
- `scheduler=cosine`
- `optim=paged_adamw_8bit`
- `save_total_limit=3`

=> Đây là cấu hình cân bằng giữa VRAM và độ ổn định cho bài toán định dạng MCQ.

---

## 6) Suy luận model sau train

## 6.1 Infer 1 câu (`lora_infer_llama3_mcq.py`)

1. Nạp base model 4-bit.
2. Nạp adapter LoRA bằng `PeftModel.from_pretrained`.
3. Dựng prompt system + user từ context.
4. Generate có sampling (`temperature`, `top_p`).
5. Parse block text để lấy `question`, `choices`, `answer_letter`.
6. Lưu JSON output.

## 6.2 Infer batch (`lora_generate_batch_mcq.py`)

1. Đọc nhiều context từ file.
2. Generate từng context đến khi đủ `count`.
3. Parse + validate định dạng.
4. Lưu ra 3 file:
   - `*_questions.txt`
   - `*_answers.txt`
   - `*_qa.json`

---

## 7) Cách chạy thực tế (đề xuất chuẩn)

## 7.1 Chuẩn bị dataset

```bash
python lora_prepare_dataset.py --input training_questions_merged.json --shuffle
```

## 7.2 Train LoRA

```bash
python lora_finetune_llama3.py \
  --model unsloth/llama-3-8b-Instruct-bnb-4bit \
  --dataset lora_data/mcq_sft_dataset.json \
  --output lora_output/llama3-mcq-lora \
  --epochs 2 --batch-size 1 --grad-accum 8 --max-length 768
```

## 7.3 Sinh batch câu hỏi từ văn bản

```bash
python lora_generate_batch_mcq.py \
  --base-model unsloth/llama-3-8b-Instruct-bnb-4bit \
  --adapter lora_output/llama3-mcq-lora \
  --input-context source_corpus.txt \
  --count 20 \
  --output-dir generated_output \
  --prefix llama3_lora_generated
```

## 7.4 Chạy GUI

```bash
python mcq_generator_gui.py
```

---

## 8) Gợi ý tối ưu chất lượng

1. Dữ liệu train nên cùng domain theo từng đợt (luật, sinh học, lịch sử...).
2. Giữ format nhãn đầu ra cố định để model học tốt pattern parser.
3. Tăng dần `epochs` và đánh giá sau mỗi vòng, tránh overfit.
4. Nếu VRAM thấp, giảm `--max-length` trước khi giảm chất lượng dữ liệu.
5. Theo dõi tỷ lệ output parse được (đủ A/B/C/D + đáp án) như chỉ số chất lượng thực tế.

---

## 9) Tóm tắt kỹ thuật

- Project dùng kiến trúc **hybrid**: LoRA LLM (ưu tiên) + Seq2Seq heuristic (fallback).
- Thuật toán train chính là **SFT trên chat template** kết hợp **QLoRA 4-bit**.
- Hệ thống parse + validate đầu ra rất quan trọng để đảm bảo bộ đề có thể dùng ngay.
- Thiết kế hiện tại phù hợp cho bài toán tạo trắc nghiệm tiếng Việt quy mô nhỏ-trung bình, tối ưu theo tài nguyên GPU thực tế.
