#!/usr/bin/env python3
import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.api import create_client, resolve_api_key

BATCH_SIZE = 20


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate document-level memory from page summaries"
    )
    parser.add_argument("--summaries-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--single-prompt",
        default=str(ROOT / "prompts" / "doc_memory_single_prompt.txt"),
    )
    parser.add_argument(
        "--batch-prompt",
        default=str(ROOT / "prompts" / "doc_memory_batch_prompt.txt"),
    )
    parser.add_argument(
        "--merge-prompt",
        default=str(ROOT / "prompts" / "doc_memory_merge_prompt.txt"),
    )
    return parser.parse_args()


def extract_tag(text: str, tag: str) -> str:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    return match.group(1).strip() if match else ""


def load_pages(summary_path: Path) -> list[tuple[int, str]]:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    pages = []
    for number, value in data.get("pages", {}).items():
        summary = value.get("summary", "") if isinstance(value, dict) else ""
        if summary:
            pages.append((int(number), re.sub(r"<[^>]+>", "", summary).strip()))
    return sorted(pages)


def call_model(prompt: str, args) -> str:
    client = create_client(args.base_url, args.api_key)
    response = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=args.max_tokens,
        temperature=0.3,
        top_p=0.9,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return response.choices[0].message.content or ""


def format_pages(pages: list[tuple[int, str]]) -> str:
    return "\n\n".join(f"Page {number}: {summary}" for number, summary in pages)


def process_document(summary_path: Path, output_path: Path, args) -> None:
    pages = load_pages(summary_path)
    if not pages:
        raise ValueError(f"No usable summaries in {summary_path}")

    if len(pages) <= BATCH_SIZE:
        template = Path(args.single_prompt).read_text(encoding="utf-8")
        response = call_model(template.format(PAGE_SUMMARIES=format_pages(pages)), args)
    else:
        batch_template = Path(args.batch_prompt).read_text(encoding="utf-8")
        batches = [
            pages[start:start + BATCH_SIZE]
            for start in range(0, len(pages), BATCH_SIZE)
        ]
        structures = []
        for index, batch in enumerate(batches, start=1):
            prompt = batch_template.format(
                START=batch[0][0],
                END=batch[-1][0],
                BATCH_IDX=index,
                TOTAL_BATCHES=len(batches),
                PAGE_SUMMARIES=format_pages(batch),
            )
            local = extract_tag(call_model(prompt, args), "local_structure")
            structures.append(
                f"Batch {index}, pages {batch[0][0]}-{batch[-1][0]}:\n{local}"
            )
        merge_template = Path(args.merge_prompt).read_text(encoding="utf-8")
        response = call_model(
            merge_template.format(BATCH_STRUCTURES="\n\n".join(structures)),
            args,
        )

    output_path.write_text(
        json.dumps({
            "doc_type": extract_tag(response, "doc_type"),
            "doc_structure": extract_tag(response, "doc_structure"),
            "doc_summary": extract_tag(response, "doc_summary"),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main():
    args = parse_args()
    args.api_key = resolve_api_key(args.api_key)
    summaries_dir = Path(args.summaries_dir)
    output_dir = summaries_dir / "doc_memory"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_files = sorted(summaries_dir.glob("*.json"))
    if not summary_files:
        raise SystemExit(f"No summary JSON files found in {summaries_dir}")

    with ThreadPoolExecutor(max_workers=args.n_jobs) as executor:
        futures = {}
        for summary_path in summary_files:
            output_path = output_dir / summary_path.name
            if args.skip_existing and output_path.exists():
                continue
            future = executor.submit(
                process_document, summary_path, output_path, args
            )
            futures[future] = summary_path.name
        for future in tqdm(
            as_completed(futures), total=len(futures), desc="Document memory"
        ):
            name = futures[future]
            future.result()
            print(f"Saved {output_dir / name}")


if __name__ == "__main__":
    main()
