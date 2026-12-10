"""Download a fixed subset of the scikit-learn User Guide."""

import json
from pathlib import Path
from urllib.request import urlopen


REVISION = "646da0f072a8afef6a980aa427a710311e67eb9d"
UPSTREAM = "https://raw.githubusercontent.com/scikit-learn/scikit-learn"
SOURCE = f"{UPSTREAM}/{REVISION}"
OUTPUT = Path(__file__).resolve().parent / "data" / "corpus"
PAGES = (
    "clustering",
    "compose",
    "cross_validation",
    "ensemble",
    "impute",
    "model_evaluation",
    "preprocessing",
    "svm",
)


def download(path: str) -> bytes:
    with urlopen(f"{SOURCE}/{path}", timeout=30) as response:
        return response.read()


def main() -> None:
    license_text = download("COPYING")
    documents = []
    for page in PAGES:
        source_path = f"doc/modules/{page}.rst"
        documents.append(
            {
                "id": page,
                "source": f"{SOURCE}/{source_path}",
                "text": download(source_path).decode("utf-8"),
            }
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "COPYING").write_bytes(license_text)
    payload = "".join(
        json.dumps(doc, ensure_ascii=False) + "\n" for doc in documents
    )
    corpus_path = OUTPUT / "documents.jsonl"
    temporary_path = corpus_path.with_suffix(".tmp")
    temporary_path.write_text(payload, encoding="utf-8")
    temporary_path.replace(corpus_path)
    print(f"Downloaded {len(documents)} documents to {corpus_path}")


if __name__ == "__main__":
    main()
