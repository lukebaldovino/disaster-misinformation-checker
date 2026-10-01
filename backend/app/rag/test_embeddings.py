import argparse
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.rag.embeddings import embed_chunks
from backend.app.rag.pdf_ingestion import extract_pdf_chunks


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


def parse_args():
    parser = argparse.ArgumentParser(description="Test embeddings on PDF chunks.")
    parser.add_argument(
        "pdf_path",
        nargs="?",
        default=str(REPO_ROOT / "data" / "raw" / "TCB#1_queenie.pdf"),
        help="Path to the PDF to chunk and embed.",
    )
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--overlap", type=int, default=200)
    return parser.parse_args()


def resolve_pdf_path(pdf_path: str | Path) -> Path:
    candidate = Path(pdf_path)
    if candidate.exists():
        return candidate

    data_dir = REPO_ROOT / "data" / "raw"
    pdfs = sorted(data_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF files were found in {data_dir}")
    return pdfs[0]


def main():
    args = parse_args()
    pdf_path = resolve_pdf_path(args.pdf_path)

    chunks = extract_pdf_chunks(
        pdf_path,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    if not chunks:
        all_pdfs = sorted((REPO_ROOT / "data" / "raw").glob("*.pdf"))
        for fallback in all_pdfs:
            if fallback == pdf_path:
                continue
            chunks = extract_pdf_chunks(
                fallback,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
            )
            if chunks:
                pdf_path = fallback
                break
        if not chunks:
            raise RuntimeError(f"No chunks were extracted from any PDF in {REPO_ROOT / 'data' / 'raw'}")

    vectors = embed_chunks(chunks)

    if len(vectors) != len(chunks):
        raise RuntimeError(f"Expected {len(chunks)} embeddings, got {len(vectors)}")

    dims = {len(vector) for vector in vectors}
    if len(dims) != 1:
        raise RuntimeError(f"Inconsistent embedding dimensions: {dims}")

    dimension = next(iter(dims))
    similarity = cosine_similarity(vectors[0], vectors[1]) if len(vectors) > 1 else 1.0

    print(f"PDF: {pdf_path.name}")
    print(f"Extracted chunks: {len(chunks)}")
    print(f"number of embedding vectors: {len(vectors)}")
    print(f"Embedding dimension: {dimension}")
    print(f"First chunk preview: {chunks[0].text[:120]}...")
    print(f"Similarity between first two chunk vectors: {similarity:.4f}")
    print("Embedding test passed.")


if __name__ == "__main__":
    main()