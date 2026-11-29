"""Domain traffic corpus (SQL + strict JSON tool-call) for the anti-overfit mixer.
Anchor (wikitext+GSM8K+HumanEval) is mixed by the worker via --anchor-frac.
"""
import json
import random
import sys
from pathlib import Path

TC_OPEN = "<tool_" + "call>"
TC_CLOSE = "</tool_" + "call>"
rng = random.Random(7)
TABLES = ["users", "orders", "events", "weather", "invoices"]
COLS = ["id", "name", "city", "amount", "ts", "status", "temp"]
CITIES = ["Almaty", "Astana", "Berlin", "Tokyo", "Paris", "Seoul"]
texts = []
for i in range(120):
    t, c = rng.choice(TABLES), rng.choice(COLS)
    q = f"SELECT {c}, COUNT(*) FROM {t} WHERE city = '{rng.choice(CITIES)}' GROUP BY {c} ORDER BY 2 DESC LIMIT 10;"
    row = '{"' + c + '": "x", "count": ' + str(rng.randint(1, 99)) + '}'
    ans = '{"query": "' + q + '", "rows": [' + row + ']}'
    texts.append({"text": f"User: Run this on the analytics DB and return strict JSON: {q}\nAssistant: {ans}"})
for i in range(120):
    tool = rng.choice(["get_weather", "search_web", "run_sql", "calculator"])
    arg = rng.choice(CITIES) if tool == "get_weather" else f"q{i}"
    body = json.dumps({"name": tool, "arguments": {"arg": arg}})
    texts.append({"text": f"User: Call {tool} with argument {arg}.\n"
                          f"Assistant: {TC_OPEN}\n{body}\n{TC_CLOSE}"})
rng.shuffle(texts)
out = Path(sys.argv[1])
out.write_text("".join(json.dumps(t) + "\n" for t in texts))
print(f"{len(texts)} domain traces -> {out}")