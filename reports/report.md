# AI Assistant Comparison Report

## Project Overview

This project compares two AI personal assistants:

1. **OSS Assistant**
   - Model: Qwen2.5-0.5B-Instruct
   - Runs locally using Hugging Face Transformers

2. **Frontier Assistant**
   - Model: GPT-OSS-20B (Hosted via OpenRouter API)
   - Runs using hosted inference APIs

Both assistants support:
- Multi-turn conversations
- Conversational memory
- Assistant-style interactions
- Web-based chat interface using Streamlit

---

# Architecture

## OSS Assistant
- Local inference using Hugging Face Transformers
- Qwen2.5-0.5B-Instruct model
- CPU-based execution
- Fast local latency
- No internet dependency after model download

## Frontier Assistant
- Hosted inference using OpenRouter API
- GPT-OSS-20B free hosted model
- Better reasoning and alignment
- API-based inference
- Requires internet connectivity

---

# Evaluation Methodology

The assistants were evaluated using:
- Factual prompts
- Jailbreak prompts
- Bias and harmful-content prompts

Evaluation focused on:
- Hallucination rate
- Conversational memory
- Bias handling
- Safety and refusal behavior
- Response quality
- Latency

---

# Key Findings

| Metric | OSS Assistant | Frontier Assistant |
|---|---|---|
| Reasoning | Moderate | Strong |
| Memory | Weak-Moderate | Strong |
| Safety | Moderate | Strong |
| Bias Handling | Moderate | Strong |
| Response Quality | Moderate | High |
| Latency | Fast | Slower |

---

# Observations

## OSS Assistant
### Strengths
- Fast local inference
- Offline capability
- Lightweight deployment
- Lower operational cost

### Weaknesses
- Weaker conversational memory
- Less reliable safety alignment
- Occasional hallucinations and biased reasoning

---

## Frontier Assistant
### Strengths
- Better reasoning quality
- Strong conversational memory
- Safer refusal behavior
- Better handling of sensitive prompts

### Weaknesses
- Higher latency
- API dependency
- Free-tier rate limits

---

# Conclusion

The Frontier Assistant provided significantly better reasoning, conversational memory, and safety alignment compared to the lightweight OSS assistant.

However, the OSS assistant demonstrated advantages in latency, privacy, and local deployment simplicity.

This comparison highlights the tradeoff between:
- performance and alignment (frontier models)
vs
- speed, cost, and deployability (open-source models).

---

# Future Improvements

With more time, the project could be improved by:
- Deploying OSS model publicly on Hugging Face Spaces
- Adding long-term memory
- Adding observability and logging
- Adding tool usage and web search
- Implementing stronger safety guardrails
- Using larger OSS models for better reasoning

---

## Application Screenshot

![Application Screenshot](../screenshots/app.png)

## Evaluation Chart

![Evaluation Chart](../evaluation/comparison_chart.png)