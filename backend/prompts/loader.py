import re
from pathlib import Path

from pydantic import BaseModel

PROMPTS_DIR = Path(__file__).resolve().parent
_NAME = re.compile(r"[a-z][a-z0-9_]*")
_VERSION = re.compile(r"v[0-9]+")


class Prompt(BaseModel):
    name: str
    version: str
    text: str

    @property
    def id(self) -> str:
        return f"{self.name}_{self.version}"


def load_prompt(name: str, version: str, directory: Path = PROMPTS_DIR) -> Prompt:
    """Reads directory/{name}_{version}.md, so versions of a prompt can live side by side."""
    if not _NAME.fullmatch(name) or not _VERSION.fullmatch(version):
        raise ValueError(f"invalid prompt name or version: {name!r}, {version!r}")
    path = directory / f"{name}_{version}.md"
    if not path.is_file():
        available = sorted(p.stem.removeprefix(f"{name}_") for p in directory.glob(f"{name}_v*.md"))
        raise ValueError(
            f"prompt {name} has no version {version}; available: {', '.join(available) or 'none'}"
        )
    return Prompt(name=name, version=version, text=path.read_text(encoding="utf-8").strip())
