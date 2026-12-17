"""Read and atomically publish project and experiment JSON files."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: str | Path, obj: object, *, ensure_ascii: bool = False) -> None:
    path = Path(path)
    data = json.dumps(obj, ensure_ascii=ensure_ascii, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", delete_on_close=False
    ) as file:
        file.write(data)
        file.close()
        Path(file.name).replace(path)
