import argparse

from src.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Health Insurance Policy Q&A Assistant")
    parser.add_argument("--corpus", required=True, help="Path to corpus directory")
    parser.add_argument("--questions", required=True, help="Path to input questions JSONL file")
    parser.add_argument("--out", required=True, help="Path to output answers JSONL file")
    parser.add_argument("--trace", required=True, help="Path to output trace JSONL file")
    args = parser.parse_args()

    run_pipeline(
        corpus_dir=args.corpus,
        questions_path=args.questions,
        out_path=args.out,
        trace_path=args.trace,
    )


if __name__ == "__main__":
    main()