import streamlit as st

st.set_page_config(
    page_title="JEYARUBA AI",
    page_icon="✦",
    layout="wide"
)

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
}
.stChatMessage {
    background: #11182D;
    border-radius: 12px;
}
.stChatInput {
    border: 1px solid #38BDF8;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1>✦ JEYARUBA AI</h1>", unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">INTELLIGENT · PERSONAL · POWERFUL</p>',
    unsafe_allow_html=True
)

st.divider()

st.markdown("### Your Personal AI Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Message JEYARUBA AI...")

if prompt:
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        st.info(
            "JEYARUBA AI website interface is ready. "
            "The trained model connection is the next step."
        )

st.divider()

st.markdown(
    "<center>POWERED BY JEYARUBA | PERSONALIZED SLM | VERSION 1.0</center>",
    unsafe_allow_html=True
)
