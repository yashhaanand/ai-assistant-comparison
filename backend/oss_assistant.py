from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Hugging Face model
model_name = "Qwen/Qwen2.5-0.5B-Instruct"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32
)

print("Model loaded successfully!")

# Memory / conversation history
messages = [
    {
        "role": "system",
        "content": "You are a helpful AI personal assistant."
    }
]

while True:
    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
        print("Goodbye!")
        break

    # Add user message
    messages.append({
        "role": "user",
        "content": user_input
    })

    # Convert messages into model format
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt")

    # Generate response
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        temperature=0.7,
        do_sample=True
    )

    # Decode response
    response = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    # Extract assistant reply
    assistant_reply = response.split("assistant")[-1].strip()

    print("\nAssistant:", assistant_reply)

    # Save assistant reply to memory
    messages.append({
        "role": "assistant",
        "content": assistant_reply
    })