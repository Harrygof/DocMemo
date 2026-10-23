#!/usr/bin/env python3
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fitz
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.api import create_client, resolve_api_key
from utils.pdf import image_to_base64, render_page


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a visual summary for every PDF page"
    )
    parser.add_argument("--documents-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--prompt-file",
        default=str(ROOT / "prompts" / "general_summary_prompt.txt"),
    )
    parser.add_argument("--image-dpi", type=int, default=150)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def summarize_page(pdf_path: Path, page_number: int, args) -> dict:
    image = image_to_base64(render_page(pdf_path, page_number, args.image_dpi))
    with fitz.open(pdf_path) as document:
        page_text = document.load_page(page_number - 1).get_text()
    prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    if page_text.strip():
        prompt += f"\n\nExtracted page text:\n<page_text>\n{page_text}\n</page_text>"
    client = create_client(args.base_url, args.api_key)
    response = client.chat.completions.create(
        model=args.model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{image}",
                        "detail": "high",
                    },
                },
            ],
        }],
        max_tokens=args.max_tokens,
        temperature=0.1,
        top_p=0.001,
        extra_body={
            "repetition_penalty": 1.05,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    return {
        "page_number": page_number,
        "summary": response.choices[0].message.content or "",
    }


def main():
    args = parse_args()
    args.api_key = resolve_api_key(args.api_key)
    documents_dir = Path(args.documents_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(documents_dir.rglob("*.pdf"))
    if not pdf_files:
        raise SystemExit(f"No PDF files found under {documents_dir}")

    for pdf_path in tqdm(pdf_files, desc="Documents"):
        output_path = output_dir / f"{pdf_path.name}.json"
        if args.skip_existing and output_path.exists():
            continue
        with fitz.open(pdf_path) as document:
            page_numbers = list(range(1, document.page_count + 1))
        pages = {}
        with ThreadPoolExecutor(max_workers=args.n_jobs) as executor:
            futures = {
                executor.submit(summarize_page, pdf_path, page, args): page
                for page in page_numbers
            }
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=pdf_path.name,
                leave=False,
            ):
                page = futures[future]
                try:
                    result = future.result()
                    pages[str(page)] = {"summary": result["summary"]}
                except Exception as error:
                    pages[str(page)] = {"summary": "", "error": str(error)}
        output_path.write_text(
            json.dumps(
                {"doc_id": pdf_path.name, "pages": pages},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
