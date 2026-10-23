import re
import time
from pathlib import Path

from utils.api import create_client
from utils.pdf import render_pages_base64


def _extract_tag(text: str, tag: str) -> str:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    return match.group(1).strip() if match else ""


def extract_page_list(response: str, tag: str) -> list[int]:
    return [
        int(value)
        for value in re.findall(r"\d+", _extract_tag(response, tag))
    ]


def answer_from_pages(
    question: str,
    pdf_path: str,
    page_numbers: list[int],
    page_texts: list[str],
    document_summary: str,
    model: str,
    base_url: str,
    api_key: str,
    prompt_file: str | Path,
    max_tokens: int,
    image_dpi: int,
) -> str | None:
    template = Path(prompt_file).read_text(encoding="utf-8")
    text_sections = [
        f"--- Page {page} Text ---\n{text}"
        for page, text in zip(page_numbers, page_texts)
        if text.strip()
    ]
    prompt = template.format(
        QUESTION=question,
        DOCUMENT_SUMMARY=document_summary,
        RETRIEVED_PAGE_NUMBERS=", ".join(map(str, page_numbers)),
        PAGE_TEXT="\n\n".join(text_sections),
    )
    images = render_pages_base64(pdf_path, page_numbers, image_dpi)
    content = [{"type": "text", "text": prompt}]
    content.extend(
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{image}",
                "detail": "high",
            },
        }
        for image in images
    )

    client = create_client(base_url, api_key)
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": content}],
                max_tokens=max_tokens,
                temperature=0.1,
                top_p=0.001,
                extra_body={
                    "repetition_penalty": 1.05,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            return response.choices[0].message.content
        except Exception as error:
            if attempt == 2:
                raise RuntimeError("Document QA model failed after 3 attempts") from error
            time.sleep(5 * (attempt + 1))
    return None


def parse_reasoning_response(response: str | None) -> tuple[object, str]:
    if not response:
        return None, "no_response"
    answer = _extract_tag(response, "answer")
    if answer:
        return answer, "answer"
    not_answerable = _extract_tag(response, "not_answerable")
    if not_answerable:
        return not_answerable, "not_answerable"
    query = _extract_tag(response, "query_update")
    if query:
        return [query, _extract_tag(response, "notes")], "query_update"
    return response, "answer"
