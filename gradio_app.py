```python
import os
import torch
import gradio as gr

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ==========================================
# JEYARUBA AI
# INTELLIGENT • PERSONAL • POWERFUL
# ==========================================

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_MODEL = "jeyaruba/JEYARUBA-AI"

# ==========================================
# LOAD MODEL
# ==========================================

print("Loading JEYARUBA AI...")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype=torch.float16,
    device_map="auto"
)

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_MODEL
)

model.eval()

print("JEYARUBA AI READY!")


# ==========================================
# AI RESPONSE
# ==========================================

def generate_response(message, history=None):

    if history is None:
        history = []

    msg = message.lower().strip().rstrip("?.!")

    identity = {
        "who are you": "I am JEYARUBA AI, a personalized artificial intelligence assistant created by Jeyaruba.",
        "what is your name": "My name is JEYARUBA AI.",
        "who created you": "I was created by Jeyaruba.",
        "who is your creator": "My creator is Jeyaruba.",
        "introduce yourself": "Hello! I am JEYARUBA AI, created by Jeyaruba."
    }

    if msg in identity:
        return identity[msg]

    messages = [
        {
            "role": "system",
            "content": """
            You are JEYARUBA AI, created by Jeyaruba.
            You are a helpful personal AI assistant.
            Never identify yourself as Qwen or Alibaba.
            Never invent another creator.
            Answer clearly and accurately.
            """
        }
    ]

    for item in history:

        if isinstance(item, dict) and item.get("role") in [
            "user", "assistant"
        ]:

            messages.append({
                "role": item["role"],
                "content": item["content"]
            })

    messages.append({
        "role": "user",
        "content": message
    })

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    )

    device = model.get_input_embeddings().weight.device

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True
    )

    return response.strip()


# ==========================================
# CHAT
# ==========================================

def chat_send(message, history):

    if not message or not message.strip():
        return "", history

    answer = generate_response(message, history)

    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer}
    ]

    return "", history


# ==========================================
# DOCUMENT ASSISTANT
# ==========================================

def process_documents(files):

    if not files:
        return "", "Please upload a document first."

    document_text = ""

    try:

        for path in files:

            extension = os.path.splitext(path)[1].lower()

            if extension == ".pdf":

                from pypdf import PdfReader

                reader = PdfReader(path)

                for page in reader.pages:
                    document_text += (
                        page.extract_text() or ""
                    ) + "\n"

            elif extension == ".docx":

                from docx import Document

                doc = Document(path)

                for paragraph in doc.paragraphs:
                    document_text += paragraph.text + "\n"

            elif extension == ".txt":

                with open(path, "r", encoding="utf-8") as f:
                    document_text += f.read() + "\n"

        if not document_text.strip():
            return "", "No readable text found."

        return document_text, "Documents processed successfully!"

    except Exception as error:
        return "", f"Document error: {error}"


def ask_document(question, document):

    if not document:
        return "Please process a document first."

    if not question.strip():
        return "Enter your question."

    prompt = f"""
    Answer using the following document.

    DOCUMENT:
    {document[:5000]}

    QUESTION:
    {question}
    """

    return generate_response(prompt, [])


# ==========================================
# VOICE ASSISTANT
# ==========================================

def voice_assistant(audio):

    if audio is None:
        return "Please record your voice."

    try:

        import speech_recognition as sr

        recognizer = sr.Recognizer()

        with sr.AudioFile(audio) as source:
            audio_data = recognizer.record(source)

        question = recognizer.recognize_google(
            audio_data,
            language="en-IN"
        )

        answer = generate_response(question, [])

        return f"YOU: {question}\n\nJEYARUBA AI: {answer}"

    except Exception as error:
        return f"Voice error: {error}"


# ==========================================
# DESIGN
# ==========================================

css = """
.gradio-container {
    background: #080d1b !important;
    color: white !important;
}

#hero {
    text-align: center;
    padding: 35px;
    border-radius: 20px;
    background: linear-gradient(
        135deg, #11152e, #30205d, #171b3c
    );
    border: 1px solid #7045dc;
    margin-bottom: 22px;
}

#hero h1 {
    font-size: 44px;
    color: #c5a7ff;
    font-weight: bold;
}

#hero p {
    color: #b9a1ed;
    letter-spacing: 4px;
}

#hero h3 {
    color: white;
    font-weight: 400;
}
"""


# ==========================================
# DASHBOARD
# ==========================================

with gr.Blocks(title="JEYARUBA AI") as demo:

    gr.HTML("""
    <div id="hero">
        <h1>✦ JEYARUBA AI</h1>
        <p>INTELLIGENT • PERSONAL • POWERFUL</p>
        <h3>Your Personal AI Workspace</h3>
    </div>
    """)

    with gr.Tabs():

        # AI CHAT
        with gr.Tab("💬 AI CHAT"):

            chatbot = gr.Chatbot(
                label="JEYARUBA AI",
                height=450
            )

            with gr.Row():

                message = gr.Textbox(
                    placeholder="Ask anything...",
                    label="Your Message",
                    scale=5
                )

                send = gr.Button(
                    "➤ Send",
                    variant="primary"
                )

            clear = gr.Button("Clear Chat")

            send.click(
                chat_send,
                inputs=[message, chatbot],
                outputs=[message, chatbot]
            )

            message.submit(
                chat_send,
                inputs=[message, chatbot],
                outputs=[message, chatbot]
            )

            clear.click(
                lambda: [],
                outputs=chatbot
            )

        # VOICE
        with gr.Tab("🎙 VOICE ASSISTANT"):

            audio = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Record Your Voice"
            )

            voice_button = gr.Button(
                "Process Voice",
                variant="primary"
            )

            voice_output = gr.Textbox(
                label="Voice Response",
                lines=8
            )

            voice_button.click(
                voice_assistant,
                inputs=audio,
                outputs=voice_output
            )

        # DOCUMENT
        with gr.Tab("📄 DOCUMENT ASSISTANT"):

            files = gr.File(
                file_count="multiple",
                file_types=[".pdf", ".docx", ".txt"],
                type="filepath",
                label="Upload Documents"
            )

            process_button = gr.Button(
                "Process Documents",
                variant="primary"
            )

            document_state = gr.State("")

            status = gr.Textbox(label="Status")

            process_button.click(
                process_documents,
                inputs=files,
                outputs=[document_state, status]
            )

            question = gr.Textbox(
                label="Ask About Document"
            )

            ask_button = gr.Button(
                "Ask JEYARUBA AI",
                variant="primary"
            )

            answer = gr.Textbox(
                label="Answer",
                lines=8
            )

            ask_button.click(
                ask_document,
                inputs=[question, document_state],
                outputs=answer
            )

        # ABOUT
        with gr.Tab("ℹ️ ABOUT"):

            gr.Markdown("""
            # JEYARUBA AI

            ### INTELLIGENT • PERSONAL • POWERFUL

            **Creator:** Jeyaruba

            **Base Model:** Qwen 2.5 0.5B

            **Fine-tuning:** LoRA

            **Framework:** Python, Transformers, PEFT and Gradio

            ### FEATURES

            - AI Chat Assistant
            - Voice Assistant
            - Document Assistant

            **Your Personal AI Workspace.**
            """)


# ==========================================
# LAUNCH
# ==========================================

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860)),
    theme=gr.themes.Base(
        primary_hue="violet",
        secondary_hue="purple",
        neutral_hue="slate"
    ),
    css=css
)
```
