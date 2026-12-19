```python
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ==========================================
# JEYARUBA AI
# INTELLIGENT · PERSONAL · POWERFUL
# ==========================================

st.set_page_config(
    page_title="JEYARUBA AI",
    page_icon="✦",
    layout="wide"
)

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_MODEL = "jeyaruba/JEYARUBA-AI"

# ==========================================
# DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background: #080B18;
    color: white;
}

h1 {
    color: #38BDF8;
    text-align: center;
}

.subtitle {
    color: #A78BFA;
    text-align: center;
    font-size: 17px;
}

.stChatMessage {
    background: #11182D;
    border-radius: 12px;
}

.stChatInput {
    border: 1px solid #38BDF8;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    "<h1>✦ JEYARUBA AI</h1>",
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">INTELLIGENT · PERSONAL · POWERFUL</p>',
    unsafe_allow_html=True
)

st.divider()

st.markdown("### Your Personal AI Assistant")

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float32,
        low_cpu_mem_usage=True
    )

    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_MODEL
    )

    model.eval()

    return tokenizer, model


# ==========================================
# GENERATE AI RESPONSE
# ==========================================

def generate_response(prompt):

    tokenizer, model = load_model()

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    )

    with torch.inference_mode():

        outputs = model.generate(
            inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(
        outputs[0][inputs.shape[-1]:],
        skip_special_tokens=True
    )

    return response.strip()


# ==========================================
# CHAT HISTORY
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ==========================================
# CHAT INPUT
# ==========================================

prompt = st.chat_input(
    "Message JEYARUBA AI..."
)

if prompt:

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("✦ JEYARUBA AI is thinking..."):

            try:

                answer = generate_response(prompt)

                if not answer:
                    answer = "I couldn't generate a response. Please try again."

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as error:

                st.error("JEYARUBA AI Error")

                st.exception(error)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <center>
    POWERED BY JEYARUBA |
    PERSONALIZED SLM |
    VERSION 1.0
    </center>
    """,
    unsafe_allow_html=True
)
```
