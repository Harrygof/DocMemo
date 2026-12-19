#!/usr/bin/env python3
import argparse
import json
import os
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.api import resolve_api_key


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run DocMemo iterative multimodal document QA"
    )
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--documents-dir", required=True)
    parser.add_argument("--embeddings-dir", required=True)
    parser.add_argument("--summaries-dir", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument(
        "--colqwen-model", default="vidore/colqwen2.5-v0.2",
        help="Hugging Face model ID or local model directory",
    )
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--retrieval-model", required=True)
    parser.add_argument("--qa-model", required=True)
    parser.add_argument("--retrieval-base-url", default="http://localhost:8000/v1")
    parser.add_argument("--qa-base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--retrieval-prompt",
        default=str(ROOT / "prompts" / "page_retrieval_prompt.txt"),
    )
    parser.add_argument(
        "--qa-prompt", default=str(ROOT / "prompts" / "doc_qa_prompt.txt")
    )
    parser.add_argument("--max-tokens-retrieval", type=int, default=8192)
    parser.add_argument("--max-tokens-qa", type=int, default=2048)
    parser.add_argument("--image-dpi", type=int, default=150)
    parser.add_argument("--max-rounds", type=int, default=6)
    parser.add_argument("--max-pages", type=int, default=9)
    parser.add_argument("--max-page-retrieval", type=int, default=30)
    parser.add_argument("--n-jobs", type=int, default=2)
    return parser.parse_args()


def main():
    args = SimpleNamespace(**vars(parse_args()))
    from pipeline.groupchat_controller import create_groupchat
    from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
    args.api_key = resolve_api_key(args.api_key)
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    samples = json.loads(Path(args.input_file).read_text(encoding="utf-8"))
    if output_path.exists():
        results = json.loads(output_path.read_text(encoding="utf-8"))
    else:
        results = []
    processed = {
        json.dumps(result["input"], sort_keys=True) for result in results
    }
    pending = [
        sample for sample in samples
        if json.dumps(sample, sort_keys=True) not in processed
    ]

    device = torch.device(args.embedding_device)
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    processor = ColQwen2_5_Processor.from_pretrained(args.colqwen_model)
    model = ColQwen2_5.from_pretrained(
        args.colqwen_model,
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device).eval()
    embedding_lock = threading.Lock()
    output_lock = threading.Lock()

    def process(sample):
        try:
            manager = create_groupchat(
                args, model, processor, embedding_lock
            )
            manager.initiate_chat(
                recipient=manager.groupchat.agents[0],
                message={"content": json.dumps(sample)},
            )
            messages = manager.groupchat.messages
            reasoning = next(
                (
                    message.get("content", "")
                    for message in reversed(messages)
                    if message.get("name") == "ReasoningAgent"
                ),
                "",
            )
            retrieval = next(
                (
                    message.get("content", "{}")
                    for message in reversed(messages)
                    if message.get("name") == "RetrieverAgent"
                ),
                "{}",
            )
            reasoning_data = json.loads(reasoning) if reasoning else {}
            retrieval_data = json.loads(retrieval)
            answer = reasoning_data.get("final_answer")
            if not isinstance(answer, str):
                answer = None
            return {
                "input": sample,
                "final_answer": answer,
                "relevant_pages": retrieval_data.get("relevant_pages", []),
                "document_summary": retrieval_data.get("document_summary", ""),
            }
        except Exception as error:
            traceback.print_exc()
            return {
                "input": sample,
                "final_answer": None,
                "relevant_pages": [],
                "document_summary": "",
                "error": str(error),
            }

    with ThreadPoolExecutor(max_workers=args.n_jobs) as executor:
        futures = [executor.submit(process, sample) for sample in pending]
        for future in tqdm(
            as_completed(futures), total=len(futures), desc="DocMemo"
        ):
            with output_lock:
                results.append(future.result())
                output_path.write_text(
                    json.dumps(results, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )

    print(f"Saved {len(results)} results to {output_path}")


if __name__ == "__main__":
    main()
