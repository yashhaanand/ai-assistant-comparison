from openai import OpenAI
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Configure OpenRouter client
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

# Conversation memory
messages = [
    {
        "role": "system",
        "content": "You are a helpful AI personal assistant."
    }
]

print("Frontier Assistant Ready!")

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

    try:
        # Generate response
        completion = client.chat.completions.create(
            model="openai/gpt-oss-20b:free",
            messages=messages
        )

        assistant_reply = completion.choices[0].message.content

        print("\nAssistant:", assistant_reply)

        # Save assistant reply
        messages.append({
            "role": "assistant",
            "content": assistant_reply
        })

    except Exception as e:
        print("\nError:", e)