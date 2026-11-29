import os
from pathlib import Path

BS = Path(os.environ.get("BITSURGEON_ROOT", Path.home() / "bitsurgeon"))
