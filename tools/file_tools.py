"""Sandboxed read/write helpers for markdown outputs, exposed as agent Tools.

All paths are resolved against OUTPUT_DIR and checked to stay inside it,
to prevent path traversal from model-supplied filenames.
"""
from pathlib import Path

from tools import Tool

OUTPUT_DIR = (Path(__file__).resolve().parent.parent / "results" / "outputs").resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MAX_CONTENT_LENGTH = 200_000


def _resolve_safe_path(filename: str) -> Path | None:
    filename = filename.strip()
    if not filename:
        return None
    candidate = (OUTPUT_DIR / filename).resolve()
    if OUTPUT_DIR not in candidate.parents:
        return None
    return candidate


async def write_output(filename: str, content: str) -> str:
    if len(content) > MAX_CONTENT_LENGTH:
        return f"Error: content exceeds {MAX_CONTENT_LENGTH} characters."

    path = _resolve_safe_path(filename)
    if path is None:
        return f"Error: filename {filename!r} resolves outside the allowed output directory."

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {path.relative_to(OUTPUT_DIR.parent.parent)}"


async def read_output(filename: str) -> str:
    path = _resolve_safe_path(filename)
    if path is None:
        return f"Error: filename {filename!r} resolves outside the allowed output directory."
    if not path.exists():
        return f"Error: file {filename!r} does not exist."
    return path.read_text(encoding="utf-8")


write_output_tool = Tool(
    name="write_output",
    description="Write markdown content to a file in the sandboxed results/outputs directory.",
    input_schema={
        "type": "object",
        "properties": {
            "filename": {"type": "string", "description": "Filename (no path separators), e.g. 'draft.md'."},
            "content": {"type": "string", "description": "The markdown content to write."},
        },
        "required": ["filename", "content"],
    },
    func=write_output,
)

read_output_tool = Tool(
    name="read_output",
    description="Read the contents of a previously written file in results/outputs.",
    input_schema={
        "type": "object",
        "properties": {
            "filename": {"type": "string", "description": "Filename to read, e.g. 'draft.md'."},
        },
        "required": ["filename"],
    },
    func=read_output,
)


if __name__ == "__main__":
    import asyncio

    print(asyncio.run(write_output("smoke_test.md", "# Hello\n\nThis is a smoke test.")))
    print(asyncio.run(read_output("smoke_test.md")))
    print(asyncio.run(read_output("../../../etc/passwd")))
