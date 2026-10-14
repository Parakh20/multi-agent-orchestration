import httpx
import pytest

import tools.file_tools as file_tools
import tools.web_search as web_search
from tools.calculator import calculate
from tools.text_tools import extract, structure, summarise

SAMPLE = (
    "LoRA freezes the base model weights. It injects small low-rank matrices "
    "into each layer. This drastically reduces the number of trainable parameters. "
    "Training becomes much cheaper as a result. Inference can merge the adapters back in."
)


@pytest.mark.asyncio
@pytest.mark.parametrize("expression,expected", [("2 + 2", "4"), ("7 / 2", "3.5"), ("2 ** 10", "1024")])
async def test_calculator_evaluates_arithmetic(expression, expected):
    assert await calculate(expression) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("expression", ["__import__('os').system('echo unsafe')", "open('x')", "a + 1"])
async def test_calculator_rejects_non_arithmetic(expression):
    assert (await calculate(expression)).startswith("Error")


@pytest.mark.asyncio
async def test_summarise_keeps_requested_number_of_sentences_in_order():
    summary = await summarise(SAMPLE, max_sentences=2)

    sentences = [s for s in summary.split(". ") if s]
    assert len(sentences) == 2
    assert SAMPLE.index(sentences[0][:20]) < SAMPLE.index(sentences[1][:20])


@pytest.mark.asyncio
async def test_extract_returns_matching_sentences_as_bullets():
    result = await extract(SAMPLE, "trainable, inference")

    assert result.splitlines() == [
        "- This drastically reduces the number of trainable parameters.",
        "- Inference can merge the adapters back in.",
    ]


@pytest.mark.asyncio
async def test_structure_distributes_paragraphs_under_headings():
    result = await structure("Para one.\n\nPara two.", "Overview,Details")

    assert result == "## Overview\n\nPara one.\n\n## Details\n\nPara two."


@pytest.mark.asyncio
async def test_text_tools_validate_empty_input():
    assert (await summarise("  ")).startswith("Error")
    assert (await extract(SAMPLE, " , ")).startswith("Error")
    assert (await structure(SAMPLE, "")).startswith("Error")


@pytest.mark.asyncio
async def test_file_tools_round_trip_inside_output_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(file_tools, "OUTPUT_DIR", tmp_path.resolve())

    write_msg = await file_tools.write_output("notes/hello.md", "# Hello")

    assert "Wrote 7 characters" in write_msg
    assert await file_tools.read_output("notes/hello.md") == "# Hello"


@pytest.mark.asyncio
async def test_file_tools_reject_path_traversal(monkeypatch, tmp_path):
    monkeypatch.setattr(file_tools, "OUTPUT_DIR", tmp_path.resolve())

    result = await file_tools.write_output("../../../etc/passwd", "x")

    assert result.startswith("Error") and "outside" in result


@pytest.mark.asyncio
async def test_web_search_requires_api_key():
    assert "BRAVE_SEARCH_API_KEY" in await web_search.search("lora")


def _patch_brave(monkeypatch, handler):
    real_client = httpx.AsyncClient

    def fake_client(*args, **kwargs):
        return real_client(transport=httpx.MockTransport(handler))

    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "test-key-not-real")
    monkeypatch.setattr(web_search.httpx, "AsyncClient", fake_client)


@pytest.mark.asyncio
async def test_web_search_formats_results(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Subscription-Token"] == "test-key-not-real"
        assert request.url.params["q"] == "lora"
        return httpx.Response(200, json={"web": {"results": [
            {"title": "LoRA paper", "url": "https://arxiv.org/abs/2106.09685", "description": "Low-rank adaptation."},
        ]}})

    _patch_brave(monkeypatch, handler)

    result = await web_search.search("lora", count=3)

    assert "1. LoRA paper" in result
    assert "URL: https://arxiv.org/abs/2106.09685" in result


@pytest.mark.asyncio
async def test_web_search_reports_http_errors(monkeypatch):
    _patch_brave(monkeypatch, lambda request: httpx.Response(429))

    assert await web_search.search("lora") == "Error: search API returned HTTP 429."


@pytest.mark.asyncio
async def test_web_search_validates_query():
    assert (await web_search.search("   ")).startswith("Error")
    assert (await web_search.search("x" * 401)).startswith("Error")
