"""Download a fixed subset of the scikit-learn User Guide."""

import json
import re
from pathlib import Path
from urllib.request import urlopen


REVISION = "646da0f072a8afef6a980aa427a710311e67eb9d"
UPSTREAM = "https://raw.githubusercontent.com/scikit-learn/scikit-learn"
SOURCE = f"{UPSTREAM}/{REVISION}"
OUTPUT = Path(__file__).resolve().parent / "data" / "corpus"
PILOT_PAGES = (
    "clustering",
    "compose",
    "cross_validation",
    "ensemble",
    "impute",
    "model_evaluation",
    "preprocessing",
    "svm",
)


ADDITIONAL_PAGES = (
    "calibration",
    "covariance",
    "decomposition",
    "feature_extraction",
    "feature_selection",
    "gaussian_process",
    "grid_search",
    "lda_qda",
    "learning_curve",
    "linear_model",
    "manifold",
    "mixture",
    "multiclass",
    "naive_bayes",
    "neighbors",
    "outlier_detection",
    "partial_dependence",
    "permutation_importance",
    "tree",
)
PAGES = tuple(sorted(PILOT_PAGES + ADDITIONAL_PAGES))

DIRECTIVE = re.compile(r"^(\s*)\.\. ([\w:-]+)::")
SKIP_DIRECTIVES = {
    "code-block", "figure", "image", "include", "literalinclude", "math",
    "only", "plot", "raw", "substitution-code-block", "toctree",
}


def clean_rst(text: str) -> str:
    """Extract prose from the selected Sphinx sources."""
    lines = []
    skipped_indent = None
    for line in text.splitlines():
        content = line.strip()
        indent = len(line) - len(line.lstrip())
        if skipped_indent is not None:
            if not content or indent > skipped_indent:
                continue
            skipped_indent = None

        directive = DIRECTIVE.match(line)
        if directive:
            name = directive[2]
            if name in SKIP_DIRECTIVES:
                skipped_indent = indent
            elif name in {"versionadded", "versionchanged", "deprecated"}:
                description = content.split("::", 1)[1].strip()
                if description:
                    lines.append(description)
            continue
        if content.startswith(".."):
            skipped_indent = indent
            continue
        option = re.match(r"^:[\w-]+:(?:\s|$)", content)
        heading_rule = re.fullmatch(r"[=~^_+*#:.-]+", content)
        if option or heading_rule:
            continue

        if content.startswith((">>>", "sphx_glr_")):
            continue
        if content.endswith("::"):
            skipped_indent = indent
            content = content[:-1]

        content = re.sub(r":(?:[\w]+:)*[\w]+:`([^`]+)`", r"\1", content)
        content = re.sub(r"\bsphx_glr_[\w.]+", "", content)
        content = re.sub(r"`([^`]+?)\s+<[^>]+>`_+", r"\1", content)
        content = re.sub(r"`([^`]+)`_+", r"\1", content)
        content = content.replace("`", "").replace("**", "")
        content = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"\1", content)
        lines.append(content)

    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def write_documents(filename: str, documents: list[dict]) -> None:
    payload = "".join(
        json.dumps(doc, ensure_ascii=False) + "\n" for doc in documents
    )
    corpus_path = OUTPUT / filename
    temporary_path = corpus_path.with_suffix(".tmp")
    temporary_path.write_text(payload, encoding="utf-8")
    temporary_path.replace(corpus_path)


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
    pilot = {doc["id"]: doc for doc in documents if doc["id"] in PILOT_PAGES}
    pilot_documents = [pilot[page] for page in PILOT_PAGES]
    write_documents("pilot_documents.jsonl", pilot_documents)
    cleaned = [{**doc, "text": clean_rst(doc["text"])} for doc in documents]
    write_documents("documents.jsonl", cleaned)
    print(f"Downloaded {len(cleaned)} documents to {OUTPUT}")


if __name__ == "__main__":
    main()
