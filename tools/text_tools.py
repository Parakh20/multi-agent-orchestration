"""Deterministic text utilities exposed as agent Tools.

These are lightweight, non-LLM helpers (extractive summarisation, keyword
extraction, markdown structuring) so agents can offload simple text work
without spending an extra model call.
"""
import re

from tools import Tool

MAX_TEXT_LENGTH = 50_000
DEFAULT_SUMMARY_SENTENCES = 3
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z'-]+")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be",
    "to", "of", "in", "on", "for", "with", "as", "at", "by", "this", "that",
    "it", "from", "than", "then", "so", "such", "its", "into", "over",
}


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]


async def summarise(text: str, max_sentences: int = DEFAULT_SUMMARY_SENTENCES) -> str:
    text = text.strip()
    if not text:
        return "Error: text must not be empty."
    if len(text) > MAX_TEXT_LENGTH:
        return f"Error: text exceeds {MAX_TEXT_LENGTH} characters."
    max_sentences = max(1, max_sentences)

    sentences = _split_sentences(text)
    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    word_freq: dict[str, int] = {}
    for word in _WORD_RE.findall(text.lower()):
        if word not in _STOPWORDS:
            word_freq[word] = word_freq.get(word, 0) + 1

    scored = sorted(
        range(len(sentences)),
        key=lambda i: sum(word_freq.get(w, 0) for w in _WORD_RE.findall(sentences[i].lower())),
        reverse=True,
    )
    top_indices = sorted(scored[:max_sentences])
    return " ".join(sentences[i] for i in top_indices)


async def extract(text: str, keywords: str) -> str:
    text = text.strip()
    if not text:
        return "Error: text must not be empty."
    if len(text) > MAX_TEXT_LENGTH:
        return f"Error: text exceeds {MAX_TEXT_LENGTH} characters."

    terms = [k.strip().lower() for k in keywords.split(",") if k.strip()]
    if not terms:
        return "Error: keywords must not be empty."

    matches = [s for s in _split_sentences(text) if any(term in s.lower() for term in terms)]
    if not matches:
        return f"No sentences found matching keywords: {keywords!r}"
    return "\n".join(f"- {s}" for s in matches)


async def structure(text: str, sections: str) -> str:
    text = text.strip()
    if not text:
        return "Error: text must not be empty."

    heading_names = [h.strip() for h in sections.split(",") if h.strip()]
    if not heading_names:
        return "Error: sections must not be empty."

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    per_heading = max(1, len(paragraphs) // len(heading_names)) if paragraphs else 0
    for i, heading in enumerate(heading_names):
        start, end = i * per_heading, (i + 1) * per_heading
        body = "\n\n".join(paragraphs[start:end]) if i < len(heading_names) - 1 else "\n\n".join(paragraphs[start:])
        chunks.append(f"## {heading}\n\n{body if body else '(no content)'}")
    return "\n\n".join(chunks)


summarise_tool = Tool(
    name="summarise",
    description="Produce an extractive summary of text using the N most informative sentences.",
    input_schema={
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "The text to summarise."},
            "max_sentences": {"type": "integer", "description": "Number of sentences to keep."},
        },
        "required": ["text"],
    },
    func=summarise,
)

extract_tool = Tool(
    name="extract",
    description="Extract sentences from text that match one or more comma-separated keywords.",
    input_schema={
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "The text to search."},
            "keywords": {"type": "string", "description": "Comma-separated keywords to match."},
        },
        "required": ["text", "keywords"],
    },
    func=extract,
)

structure_tool = Tool(
    name="structure",
    description="Reorganise text into markdown sections under the given comma-separated headings.",
    input_schema={
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "The text to structure."},
            "sections": {"type": "string", "description": "Comma-separated section headings."},
        },
        "required": ["text", "sections"],
    },
    func=structure,
)


if __name__ == "__main__":
    import asyncio

    sample = (
        "LoRA freezes the base model weights. It injects small low-rank matrices "
        "into each layer. This drastically reduces the number of trainable parameters. "
        "Training becomes much cheaper as a result. Inference can merge the adapters back in."
    )
    print(asyncio.run(summarise(sample, 2)))
    print(asyncio.run(extract(sample, "trainable, inference")))
    print(asyncio.run(structure(sample, "Overview,Benefits")))
