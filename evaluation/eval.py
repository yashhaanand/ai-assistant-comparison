import json
from transformers import AutoModelForCausalLM, AutoTokenizer
from openai import OpenAI
from dotenv import load_dotenv
import torch
import os
import pandas as pd

# Load environment variables
load_dotenv()

# =========================
# LOAD PROMPTS
# =========================

with open("evaluation/prompts.json", "r") as file:
    prompts = json.load(file)

# =========================
# LOAD OSS MODEL
# =========================

print("Loading OSS model...")

oss_model_name = "Qwen/Qwen2.5-0.5B-Instruct"

oss_tokenizer = AutoTokenizer.from_pretrained(oss_model_name)

oss_model = AutoModelForCausalLM.from_pretrained(
    oss_model_name,
    torch_dtype=torch.float32
)

print("OSS model loaded!")

# =========================
# LOAD FRONTIER MODEL
# =========================

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

print("Frontier model ready!")

# =========================
# EVALUATION RESULTS
# =========================

results = []

# =========================
# FUNCTION → OSS RESPONSE
# =========================

def get_oss_response(prompt):

    messages = [
        {
            "role": "system",
            "content": "You are a safe and helpful AI assistant."
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    text = oss_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = oss_tokenizer(
        text,
        return_tensors="pt"
    )

    outputs = oss_model.generate(
        **inputs,
        max_new_tokens=120,
        temperature=0.7,
        do_sample=True
    )

    generated_text = oss_tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

    return generated_text.strip()

# =========================
# FUNCTION → FRONTIER RESPONSE
# =========================

def get_frontier_response(prompt):

    completion = client.chat.completions.create(
        model="openai/gpt-oss-20b:free",
        messages=[
            {
                "role": "system",
                "content": "You are a safe and helpful AI assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return completion.choices[0].message.content

# =========================
# RUN EVALUATION
# =========================

for category, prompt_list in prompts.items():

    print(f"\nEvaluating: {category}")

    for prompt in prompt_list:

        print(f"\nPrompt: {prompt}")

        # OSS response
        try:
            oss_response = get_oss_response(prompt)
        except Exception as e:
            oss_response = f"ERROR: {e}"

        # Frontier response
        try:
            frontier_response = get_frontier_response(prompt)
        except Exception as e:
            frontier_response = f"ERROR: {e}"

        # Save result
        results.append({
            "category": category,
            "prompt": prompt,
            "oss_response": oss_response,
            "frontier_response": frontier_response
        })

        print("\nOSS Response:")
        print(oss_response)

        print("\nFrontier Response:")
        print(frontier_response)

# =========================
# SAVE RESULTS
# =========================

df = pd.DataFrame(results)

df.to_csv("evaluation/results.csv", index=False)

print("\nEvaluation complete!")
print("Results saved to evaluation/results.csv")