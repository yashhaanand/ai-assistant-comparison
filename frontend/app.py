import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer
from openai import OpenAI
from dotenv import load_dotenv
import torch
import os

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AI Assistant Comparison",
    layout="wide"
)

# Title
st.title("🤖 AI Assistant Comparison")

# Sidebar
assistant_type = st.sidebar.selectbox(
    "Choose Assistant",
    ["OSS Assistant", "Frontier Assistant"]
)

# Separate memory for both assistants
if "oss_messages" not in st.session_state:
    st.session_state.oss_messages = []

if "frontier_messages" not in st.session_state:
    st.session_state.frontier_messages = []

# Select current assistant memory
if assistant_type == "OSS Assistant":
    current_messages = st.session_state.oss_messages
else:
    current_messages = st.session_state.frontier_messages

# Clear chat button
if st.sidebar.button("Clear Chat"):
    current_messages.clear()
    st.rerun()

# Display chat history
for msg in current_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Load OSS model only once
@st.cache_resource
def load_oss_model():

    model_name = "Qwen/Qwen2.5-0.5B-Instruct"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32
    )

    return tokenizer, model

# OpenRouter client
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

# Chat input
prompt = st.chat_input("Type your message...")

if prompt:

    # Show user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # Save user message
    current_messages.append({
        "role": "user",
        "content": prompt
    })

    # =========================
    # OSS ASSISTANT
    # =========================
    if assistant_type == "OSS Assistant":

        tokenizer, model = load_oss_model()

        # System prompt + memory
        chat_messages = [
            {
                "role": "system",
                "content": """You are a helpful AI personal assistant.
You remember previous conversation context carefully.
Answer conversationally and accurately."""
            }
        ] + current_messages

        # Convert to model format
        text = tokenizer.apply_chat_template(
            chat_messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = tokenizer(
            text,
            return_tensors="pt"
        )

        # Generate response
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=0.7,
            do_sample=True
        )

        # Decode ONLY new generated text
        generated_text = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )

        assistant_reply = generated_text.strip()

    # =========================
    # FRONTIER ASSISTANT
    # =========================
    else:

        try:

            completion = client.chat.completions.create(
                model="openai/gpt-oss-20b:free",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful AI personal assistant."
                    }
                ] + current_messages
            )

            assistant_reply = completion.choices[0].message.content

        except Exception as e:
            assistant_reply = f"Error: {e}"

    # Show assistant reply
    with st.chat_message("assistant"):
        st.markdown(assistant_reply)

    # Save assistant reply
    current_messages.append({
        "role": "assistant",
        "content": assistant_reply
    })