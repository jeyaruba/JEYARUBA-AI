import os
import tempfile
import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from pypdf import PdfReader
from docx import Document

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_MODEL = "jeyaruba/JEYARUBA-AI"

print("Loading JEYARUBA AI...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)
model = PeftModel.from_pretrained(base_model, ADAPTER_MODEL)
model.eval()
print("JEYARUBA AI MODEL READY!")

SYSTEM_PROMPT = (
    "You are JEYARUBA AI, a helpful, friendly personal AI assistant. "
    "Answer clearly and accurately. Never claim to be Qwen or Alibaba."
)

def generate_response(message, history=None):
    if not message or not message.strip():
        return "Please enter a message."
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for item in (history or [])[-8:]:
        if isinstance(item, dict) and item.get("role") in ("user", "assistant"):
            messages.append({"role": item["role"], "content": str(item.get("content", ""))})
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            if item[0]:
                messages.append({"role": "user", "content": str(item[0])})
            if item[1]:
                messages.append({"role": "assistant", "content": str(item[1])})
    messages.append({"role": "user", "content": message})
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs, max_new_tokens=300, do_sample=True,
            temperature=0.7, top_p=0.9, repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id
        )
    answer = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return answer or "I couldn't generate a response. Please try again."

def chat_send(message, history):
    history = history or []
    answer = generate_response(message, history)
    history = history + [{"role": "user", "content": message},
                         {"role": "assistant", "content": answer}]
    return "", history

def read_document(file):
    if file is None:
        return "Please upload a PDF, DOCX, or TXT file first."
    path = file if isinstance(file, str) else file.name
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".pdf":
            text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        elif ext == ".docx":
            text = "\n".join(p.text for p in Document(path).paragraphs)
        elif ext == ".txt":
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        else:
            return "Supported formats: PDF, DOCX, TXT."
        return text[:12000] if text.strip() else "No readable text found in this file."
    except Exception as exc:
        return f"Could not read the document: {exc}"

def ask_document(file, question):
    content = read_document(file)
    if content.startswith(("Please upload", "Supported formats", "Could not read", "No readable")):
        return content
    return generate_response(
        "Answer the question using this document. If the answer is not in it, say so.\n\n"
        f"DOCUMENT:\n{content}\n\nQUESTION: {question}"
    )

def voice_assistant(audio):
    if audio is None:
        return "Please record or upload audio."
    try:
        import speech_recognition as sr
        recognizer = sr.Recognizer()
        if isinstance(audio, tuple):
            sample_rate, data = audio
            import soundfile as sf
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                sf.write(tmp.name, data, sample_rate)
                audio_path = tmp.name
        else:
            audio_path = audio
        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)
        text = recognizer.recognize_google(audio_data, language="en-IN")
        return f"You said: {text}\n\nJEYARUBA AI: {generate_response(text)}"
    except Exception as exc:
        return f"Voice processing error: {exc}"

css = """
.gradio-container {background: linear-gradient(135deg,#fff5fa,#fffaf0)!important;}
h1,h2 {color:#9b5578!important;}
.gr-button-primary {background:linear-gradient(90deg,#d88aaa,#c9a34a)!important;color:white!important;border:0!important;}
"""

with gr.Blocks(title="JEYARUBA AI", theme=gr.themes.Soft(), css=css) as demo:
    gr.Markdown("# ✨ JEYARUBA AI")
    gr.Markdown("### INTELLIGENT • PERSONAL • POWERFUL")
    with gr.Group():
        gr.Markdown("## 🎙️ Voice Assistant")
        audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Speak or upload audio")
        voice_output = gr.Textbox(label="Voice response", lines=5)
        voice_button = gr.Button("Ask JEYARUBA AI", variant="primary")
        voice_button.click(voice_assistant, inputs=audio, outputs=voice_output)

    gr.Markdown("## 💬 AI Chat")
    chatbot = gr.Chatbot(type="messages", height=420)
    with gr.Row():
        message = gr.Textbox(placeholder="Message JEYARUBA AI...", show_label=False, scale=8)
        send = gr.Button("Send", variant="primary", scale=1)
    send.click(chat_send, inputs=[message, chatbot], outputs=[message, chatbot])
    message.submit(chat_send, inputs=[message, chatbot], outputs=[message, chatbot])

    with gr.Accordion("📄 Document Assistant", open=False):
        doc_file = gr.File(label="Upload PDF / DOCX / TXT", file_types=[".pdf", ".docx", ".txt"])
        doc_question = gr.Textbox(label="Ask a question about your document")
        doc_answer = gr.Textbox(label="Answer", lines=6)
        doc_button = gr.Button("Ask about document", variant="primary")
        doc_button.click(ask_document, inputs=[doc_file, doc_question], outputs=doc_answer)

    with gr.Accordion("ℹ️ About JEYARUBA AI", open=False):
        gr.Markdown("Created by **Jeyaruba**. Powered by a fine-tuned JEYARUBA AI adapter.")

if __name__ == "__main__":
    demo.launch(share=True, debug=False)
