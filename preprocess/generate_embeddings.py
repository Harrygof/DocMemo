#!/usr/bin/env python3
import argparse
import io
import sys
from pathlib import Path

import fitz
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate ColQwen page embeddings for PDF documents"
    )
    parser.add_argument("--documents-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--model", default="vidore/colqwen2.5-v0.2",
        help="Hugging Face model ID or local model directory",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-dpi", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def render_document(pdf_path: Path, dpi: int) -> list[Image.Image]:
    images = []
    with fitz.open(pdf_path) as document:
        for page in document:
            pixmap = page.get_pixmap(dpi=dpi)
            images.append(
                Image.open(io.BytesIO(pixmap.tobytes("png"))).convert("RGB")
            )
    return images


def main():
    args = parse_args()
    from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
    documents_dir = Path(args.documents_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(documents_dir.rglob("*.pdf"))
    if not pdf_files:
        raise SystemExit(f"No PDF files found under {documents_dir}")

    device = torch.device(args.device)
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    processor = ColQwen2_5_Processor.from_pretrained(args.model)
    model = ColQwen2_5.from_pretrained(
        args.model,
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device).eval()

    for pdf_path in tqdm(pdf_files, desc="Documents"):
        output_path = output_dir / f"{pdf_path.stem}.pt"
        if args.skip_existing and output_path.exists():
            continue
        images = render_document(pdf_path, args.image_dpi)
        processed = processor.process_images(images)
        chunks = []
        with torch.no_grad():
            for start in range(0, len(images), args.batch_size):
                batch = {
                    key: value[start:start + args.batch_size].to(device)
                    for key, value in processed.items()
                }
                chunks.append(model(**batch).cpu())
        torch.save(torch.cat(chunks, dim=0), output_path)
        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
