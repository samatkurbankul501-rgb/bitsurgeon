"""Normalize recipe launch metadata to the canonical -fa on / -fit off contract."""
from pathlib import Path

ROOT = Path.home() / "bitsurgeon/work"
changed = []
for path in sorted(ROOT.glob("Qwen3-*/recipe-*.yaml")):
    lines = path.read_text().splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.startswith("launch_flags:"))
    except StopIteration:
        continue
    if lines[start].strip() != "launch_flags:":
        continue
    end = start + 1
    while end < len(lines) and lines[end].startswith("- "):
        end += 1
    block = lines[start + 1:end]
    normalized = []
    for line in block:
        stripped = line.strip()
        if stripped == "- on":
            line = line.replace("- on", "- 'on'")
        elif stripped == "- off":
            line = line.replace("- off", "- 'off'")
        elif stripped == "- true":
            line = line.replace("- true", "- 'on'")
        elif stripped == "- false":
            line = line.replace("- false", "- 'off'")
        normalized.append(line)
    if not any(line.strip() == "- -fit" for line in normalized):
        pos = next((i + 1 for i, line in enumerate(normalized) if line.strip() in ("- 'on'", "- on", "- true")), 0)
        normalized[pos:pos] = ["- -fit", "- 'off'"]
    new = lines[:start + 1] + normalized + lines[end:]
    if new != lines:
        path.write_text("\n".join(new) + "\n")
        changed.append(str(path))
print("normalized", len(changed))
for path in changed:
    print(path)
