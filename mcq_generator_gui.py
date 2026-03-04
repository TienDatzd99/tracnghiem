import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

from mcq_generator_cli import (
    choose_model_dir,
    preprocess_question,
    read_input_file,
    normalize_text,
    extract_atomic_facts,
    build_candidates,
    build_answer_pool,
    looks_like_mcq_content,
    load_model,
    generate_question,
    generate_distractors,
    build_mcq_item,
    save_outputs,
)
from lora_generate_batch_mcq import extract_contexts_from_text, load_lora_generator, generate_items_from_contexts


class MCQGeneratorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("MCQ Generator")
        self.root.geometry("700x460")

        self.base_dir = Path(__file__).resolve().parent

        self.file_var = tk.StringVar()
        self.count_var = tk.StringVar(value="10")

        self._build_ui()

    def _build_ui(self):
        frame = tk.Frame(self.root, padx=12, pady=12)
        frame.pack(fill="both", expand=True)

        tk.Label(frame, text="Chọn file văn bản (.txt, .doc, .docx, .pdf):").grid(
            row=0, column=0, sticky="w"
        )

        file_entry = tk.Entry(frame, textvariable=self.file_var, width=70)
        file_entry.grid(row=1, column=0, padx=(0, 8), pady=(4, 8), sticky="we")

        browse_btn = tk.Button(frame, text="Browse...", command=self.browse_file)
        browse_btn.grid(row=1, column=1, pady=(4, 8), sticky="e")

        tk.Label(frame, text="Số câu hỏi cần tạo:").grid(row=2, column=0, sticky="w")

        count_entry = tk.Entry(frame, textvariable=self.count_var, width=10)
        count_entry.grid(row=3, column=0, pady=(4, 8), sticky="w")

        self.generate_btn = tk.Button(
            frame,
            text="Tạo câu hỏi",
            height=2,
            command=self.start_generate,
            bg="#2f6fed",
            fg="white",
        )
        self.generate_btn.grid(row=4, column=0, columnspan=2, pady=(4, 10), sticky="we")

        tk.Label(frame, text="Log:").grid(row=5, column=0, sticky="w")
        self.log_text = tk.Text(frame, height=16, wrap="word")
        self.log_text.grid(row=6, column=0, columnspan=2, sticky="nsew")

        scrollbar = tk.Scrollbar(frame, command=self.log_text.yview)
        scrollbar.grid(row=6, column=2, sticky="ns")
        self.log_text.config(yscrollcommand=scrollbar.set)

        frame.grid_columnconfigure(0, weight=1)
        frame.grid_columnconfigure(1, weight=0)
        frame.grid_rowconfigure(6, weight=1)

    def log(self, msg: str):
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.root.update_idletasks()

    def browse_file(self):
        path = filedialog.askopenfilename(
            title="Chọn file văn bản",
            filetypes=[
                ("Supported", "*.txt *.doc *.docx *.pdf"),
                ("Text", "*.txt"),
                ("Word", "*.doc *.docx"),
                ("PDF", "*.pdf"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.file_var.set(path)

    def start_generate(self):
        self.generate_btn.config(state="disabled")
        thread = threading.Thread(target=self._generate, daemon=True)
        thread.start()

    def _generate(self):
        try:
            file_path = Path(self.file_var.get().strip().strip('"'))
            if not file_path.exists():
                raise ValueError("File không tồn tại. Hãy chọn lại file.")

            try:
                n_questions = int(self.count_var.get().strip())
            except ValueError:
                raise ValueError("Số câu hỏi phải là số nguyên.")

            if n_questions <= 0:
                raise ValueError("Số câu hỏi phải lớn hơn 0.")

            self.log("Đang đọc file đầu vào...")
            raw_text = read_input_file(file_path)
            text = normalize_text(raw_text)
            if len(text) < 80:
                raise ValueError("Nội dung file quá ngắn để tạo câu hỏi.")
            if looks_like_mcq_content(text):
                raise ValueError(
                    "File đầu vào có vẻ là bộ câu hỏi trắc nghiệm đã sinh sẵn. Hãy chọn văn bản gốc để tạo câu hỏi chất lượng hơn."
                )

            adapter_dir = self.base_dir / "lora_output" / "llama3-mcq-lora"
            adapter_file = adapter_dir / "adapter_model.safetensors"

            if adapter_file.exists():
                try:
                    self.log("Bước 2: Dùng LoRA model để sinh câu hỏi chất lượng cao...")
                    contexts = extract_contexts_from_text(text, n_questions * 3)
                    if not contexts:
                        raise ValueError("Không tách được ngữ cảnh hợp lệ từ văn bản đầu vào.")

                    tokenizer, model = load_lora_generator(
                        base_model="unsloth/llama-3-8b-Instruct-bnb-4bit",
                        adapter=str(adapter_dir),
                    )
                    raw_items = generate_items_from_contexts(
                        contexts=contexts,
                        count=n_questions,
                        tokenizer=tokenizer,
                        model=model,
                        max_new_tokens=220,
                        temperature=0.35,
                        top_p=0.9,
                    )

                    qa_items = []
                    for i, item in enumerate(raw_items, start=1):
                        qa_items.append(
                            {
                                "id": i,
                                "question": item["question"],
                                "answer": item["answer"],
                                "choices": item["choices"],
                                "correct_letter": item["correct_letter"],
                                "context": item.get("context", ""),
                            }
                        )

                    if not qa_items:
                        self.log("LoRA chưa tạo được câu hỏi hợp lệ, chuyển sang pipeline dự phòng...")
                    else:
                        out_dir = self.base_dir / "generated_output"
                        qf, af, jf = save_outputs(out_dir, qa_items)

                        self.log("\nHoàn tất bằng LoRA!")
                        self.log(f"Số câu đã tạo: {len(qa_items)}")
                        self.log(f"File câu hỏi: {qf}")
                        self.log(f"File đáp án : {af}")
                        self.log(f"File JSON   : {jf}")

                        messagebox.showinfo(
                            "Thành công",
                            f"Đã tạo {len(qa_items)} câu hỏi (LoRA).\n\n"
                            f"Questions: {qf}\n"
                            f"Answers: {af}",
                        )
                        return
                except Exception as lora_exc:
                    self.log(f"LoRA lỗi ({lora_exc}), chuyển sang pipeline dự phòng...")

            self.log("Không tìm thấy LoRA adapter, fallback sang pipeline cũ...")
            self.log("Đang tải model...")
            normalized_query = preprocess_question("tạo câu hỏi trắc nghiệm từ văn bản")
            model_dir = choose_model_dir(self.base_dir)
            self.log(f"Model: {model_dir}")
            self.log(f"Normalized query: {normalized_query}")

            self.log("Bước 3: Đang tách fact từ văn bản...")
            facts = extract_atomic_facts(text, max_facts=max(120, n_questions * 6))
            if not facts:
                raise ValueError("Không tách được fact từ văn bản.")

            self.log("Bước 4: Đang trích xuất context/answer candidates...")
            candidates = build_candidates(" ".join(facts), max_candidates=max(120, n_questions * 6))
            if not candidates:
                raise ValueError("Không trích xuất được nội dung phù hợp để tạo câu hỏi.")

            answer_pool = build_answer_pool(candidates)

            tokenizer, model, device = load_model(model_dir)
            self.log(f"Device: {device}")

            qa_items = []
            used = set()
            idx = 0

            self.log("Bước 5: Đang sinh câu hỏi + đáp án nhiễu...")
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

                if len(qa_items) % 5 == 0:
                    self.log(f"Đã tạo {len(qa_items)}/{n_questions} câu...")

            if not qa_items:
                raise ValueError("Không tạo được câu hỏi nào.")

            out_dir = self.base_dir / "generated_output"
            qf, af, jf = save_outputs(out_dir, qa_items)

            self.log("\nHoàn tất!")
            self.log(f"Số câu đã tạo: {len(qa_items)}")
            self.log(f"File câu hỏi: {qf}")
            self.log(f"File đáp án : {af}")
            self.log(f"File JSON   : {jf}")

            messagebox.showinfo(
                "Thành công",
                f"Đã tạo {len(qa_items)} câu hỏi.\n\n"
                f"Questions: {qf}\n"
                f"Answers: {af}",
            )

        except Exception as e:
            self.log(f"Lỗi: {e}")
            messagebox.showerror("Lỗi", str(e))
        finally:
            self.generate_btn.config(state="normal")


def main():
    root = tk.Tk()
    app = MCQGeneratorApp(root)
    app.log("Sẵn sàng. Chọn file và nhập số câu hỏi rồi bấm 'Tạo câu hỏi'.")
    root.mainloop()


if __name__ == "__main__":
    main()
