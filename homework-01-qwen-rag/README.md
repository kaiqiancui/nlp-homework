# Homework 01: Qwen RAG QA

基于 Qwen 小模型的 LLM Agent 技术资料问答系统。

```bash
ollama pull qwen3:4b-instruct
ollama pull qwen3-embedding:0.6b

python3 scripts/search.py "What is agentic retrieval?"
python3 scripts/ask.py "Qwen-Agent 的 RAG 模块支持什么能力？"
```

