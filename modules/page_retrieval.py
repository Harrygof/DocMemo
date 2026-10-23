import re
import time
from pathlib import Path

from utils.api import create_client


def _extract_tag(text: str, tag: str) -> str:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    return match.group(1).strip() if match else ""


def retrieve_pages(
    question: str,
    page_summaries: dict,
    doc_structure: str,
    model: str,
    base_url: str,
    api_key: str,
    prompt_file: str | Path,
    max_tokens: int,
) -> tuple[list[int], str]:
    template = Path(prompt_file).read_text(encoding="utf-8")
    summaries = []
    for page_number, page_data in sorted(
        page_summaries.items(), key=lambda item: int(item[0])
    ):
        summary = page_data.get("summary", "") if isinstance(page_data, dict) else ""
        if summary:
            summaries.append(f"Page {page_number}: {summary}")

    structure_block = ""
    if doc_structure:
        structure_block = (
            "Use the following document structure as a navigation aid:\n"
            f"<document_structure>\n{doc_structure}\n</document_structure>\n\n"
        )
    prompt = template.format(
        PAGE_SUMMARIES="\n\n".join(summaries),
        USER_QUERY=question,
        DOC_STRUCTURE=structure_block,
    )

    client = create_client(base_url, api_key)
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.6,
                top_p=0.95,
                extra_body={
                    "top_k": 20,
                    "min_p": 0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            content = response.choices[0].message.content or ""
            pages = [int(value) for value in re.findall(
                r"\d+", _extract_tag(content, "selected_pages")
            )]
            return pages, _extract_tag(content, "document_summary")
        except Exception as error:
            if attempt == 2:
                raise RuntimeError("Page retrieval model failed after 3 attempts") from error
            time.sleep(5 * (attempt + 1))
    return [], ""
