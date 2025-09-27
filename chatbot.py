import streamlit as st
from faq_utils import load_faqs, build_embeddings, find_best_answer

st.set_page_config(page_title="Tech Support Chatbot", page_icon="💻", layout="centered")

# Load FAQs once
if "faq_df" not in st.session_state:
    st.session_state.faq_df = load_faqs("data/faqs.csv")
    st.session_state.model, st.session_state.embeddings = build_embeddings(st.session_state.faq_df)

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.title("💻 Tech Support FAQ Chatbot")

# User input
with st.form(key="chat_form", clear_on_submit=True):
    user_input = st.text_input("💬 Ask me something about IT support:")
    submitted = st.form_submit_button("Send")

if submitted and user_input.strip():
    answer = find_best_answer(
        user_input,
        st.session_state.faq_df,
        st.session_state.model,
        st.session_state.embeddings,
    )
    st.session_state.chat_history.append({"question": user_input, "answer": answer})

# Chat history display with "bubbles"
for chat in st.session_state.chat_history:
    st.markdown(
        f"""
        <div style="text-align:right; background-color:#DCF8C6; padding:8px; border-radius:10px; margin:5px; max-width:75%; float:right; clear:both;">
            <b>You:</b> {chat['question']}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div style="text-align:left; background-color:#F1F0F0; padding:8px; border-radius:10px; margin:5px; max-width:75%; float:left; clear:both;">
            <b>Bot:</b> {chat['answer']}
        </div>
        """,
        unsafe_allow_html=True,
    )
