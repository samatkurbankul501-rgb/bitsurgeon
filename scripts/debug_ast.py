"""Debug official BFCL ast_checker input/output shapes on one multiple task."""
import inspect
import json
import sys
from pathlib import Path

from _paths import BS
sys.path.insert(0, str(BS))
import bfcl_runner as br  # noqa: E402
from bfcl_eval.constants.enums import Language

tasks = br.load_tasks()
t = next(x for x in tasks if x["cat"] == "multiple")
print("task keys:", list(t.keys()))
print("possible type:", type(t["possible"]).__name__)
print("possible:", json.dumps(t["possible"], ensure_ascii=False)[:1800])
print("tools:", json.dumps(t["tools"], ensure_ascii=False)[:600])
print("signature:", inspect.signature(br.ast_checker))
# feed ground truth back as model output to isolate format/checker issues
for candidate in [t["possible"], [t["possible"]] if isinstance(t["possible"], dict) else t["possible"]]:
    try:
        kw = {"model_name": "bitsurgeon", "test_category": t["cat"], "possible_answer": t["possible"],
              "model_output": candidate, "func_description": t.get("raw_tools") or [f["function"] for f in t["tools"]], "language": Language.PYTHON}
        params = inspect.signature(br.ast_checker).parameters
        print("RESULT:", br.ast_checker(**{k: v for k, v in kw.items() if k in params}))
        break
    except Exception as e:
        import traceback; traceback.print_exc()