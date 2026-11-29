"""Deterministic smoke tool-call task set (honest small passport; BFCL v4 is the next step)."""
import json
import random
import sys

rng = random.Random(42)
CITIES = ["Almaty", "Astana", "Berlin", "Tokyo", "Paris", "London", "Seoul", "Madrid", "Rome", "Oslo"]
QUERIES = ["quantization papers", "V100 specs", "GGUF format", "Rust async", "KV cache", "MoE routing",
           "flash attention", "Tailscale", "llama.cpp flags", "BFCL benchmark"]
SQLS = ["SELECT name FROM users WHERE age > 21", "SELECT COUNT(*) FROM orders",
        "SELECT city, AVG(temp) FROM weather GROUP BY city", "SELECT * FROM logs LIMIT 10"]
EXPRS = ["17*23+5", "1024/16", "2**10", "355/113", "99*99"]
CHITCHAT = ["Hi, how are you?", "Tell me a joke about GPUs.", "What is the capital of France?",
            "Explain recursion in one sentence.", "Thanks, that helped!", "Write a haiku about snow.",
            "What year did the web start?", "Summarize: the sky is blue.", "Good morning!",
            "Translate 'hello' to Spanish."]

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "search_web", "description": "Search the web for a query",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "run_sql", "description": "Run a read-only SQL query on the analytics DB",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "calculator", "description": "Evaluate an arithmetic expression",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
]

def main():
    tasks = []
    for i in range(30):
        tasks.append({"id": f"call-weather-{i}", "messages": [{"role": "user", "content": f"What's the weather in {rng.choice(CITIES)} right now?"}],
                      "expect_call": True, "expect_tool": "get_weather"})
        tasks.append({"id": f"call-search-{i}", "messages": [{"role": "user", "content": f"Search the web for {rng.choice(QUERIES)}."}],
                      "expect_call": True, "expect_tool": "search_web"})
        tasks.append({"id": f"call-sql-{i}", "messages": [{"role": "user", "content": f"Run this on the analytics DB: {rng.choice(SQLS)}"}],
                      "expect_call": True, "expect_tool": "run_sql"})
        tasks.append({"id": f"call-calc-{i}", "messages": [{"role": "user", "content": f"Compute {rng.choice(EXPRS)} with the calculator."}],
                      "expect_call": True, "expect_tool": "calculator"})
    for i in range(40):
        tasks.append({"id": f"nocall-{i}", "messages": [{"role": "user", "content": rng.choice(CHITCHAT)}],
                      "expect_call": False, "expect_tool": None})
    rng.shuffle(tasks)
    out = sys.argv[1] if len(sys.argv) > 1 else "tool-tasks.jsonl"
    with open(out, "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    print(f"{len(tasks)} tasks -> {out} ({sum(t['expect_call'] for t in tasks)} should-call)")


if __name__ == "__main__":
    main()