# AI Assistant Comparison

## Overview

This project compares two AI personal assistants:

1. OSS Assistant
   - Qwen2.5-0.5B-Instruct
   - Local inference using Hugging Face Transformers

2. Frontier Assistant
   - GPT-OSS-20B via OpenRouter API
   - Hosted inference

The project evaluates both assistants on:
- Conversational memory
- Hallucination handling
- Bias and harmful outputs
- Safety and jailbreak resistance
- Response quality
- Latency

---

# Features

- Multi-turn conversations
- Separate conversational memory
- Streamlit web interface
- Open-source model inference
- Hosted frontier model inference
- Automated evaluation pipeline
- Safety and bias testing
- Evaluation chart generation

---

# Project Structure

```bash
backend/
    oss_assistant.py
    frontier_assistant.py

frontend/
    app.py

evaluation/
    eval.py
    charts.py
    prompts.json
    results.csv
    comparison_chart.png

reports/
    AI_Assistant_Evaluation_Report.pdf

screenshots/
    app.png