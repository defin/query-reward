import hashlib
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

import sqlglot
from sqlglot.errors import SqlglotError

BASE_MODEL = "distilbert-base-uncased"
MAX_TOKENS = 256

WEIGHTS_DIR = Path("weights")
WEIGHTS_URL = (
    "https://git.home.tempinfo.net/defin/query-reward/releases/download/weights-1/query-reward-weights.tar"
)
WEIGHTS_SHA256 = "ee5616f1f0854c58469b2768d96585c4a28047cd036f0e7c81c9a13865a4c06a"
PUBLISHED_SCORES_PATH = Path("data") / "published_scores.jsonl"


def canonical(sql):
    """Parse with sqlglot and write back in the SQLite dialect on one line,
    without comments; a query that does not parse is kept as written, with
    runs of whitespace collapsed."""
    try:
        return sqlglot.parse_one(sql, read="sqlite").sql(dialect="sqlite", comments=False)
    except SqlglotError:
        return " ".join(sql.split())


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(directory=WEIGHTS_DIR):
    """Download the shipped weights, check them against the recorded hash and unpack them."""
    if WEIGHTS_SHA256 is None:
        raise SystemExit("no published weights are recorded yet")
    directory = Path(directory)
    archive = directory.with_name(directory.name + ".tar")
    try:
        with urllib.request.urlopen(WEIGHTS_URL) as response, open(archive, "wb") as out:
            size = response.headers.get("Content-Length")
            about = f" ({int(size) / 1e6:.0f} MB)" if size else ""
            print(f"downloading the scorer weights{about} from {WEIGHTS_URL}", file=sys.stderr, flush=True)
            shutil.copyfileobj(response, out, 1 << 20)
    except BaseException:
        archive.unlink(missing_ok=True)
        raise
    digest = _sha256(archive)
    if digest != WEIGHTS_SHA256:
        archive.unlink()
        raise SystemExit(f"weights from {WEIGHTS_URL} have sha256 {digest}, not {WEIGHTS_SHA256}")
    with tarfile.open(archive) as tar:
        tar.extractall(directory, filter="data")
    archive.unlink()


class Scorer:
    def __init__(self, directory):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(directory)
        self.model = AutoModelForSequenceClassification.from_pretrained(directory)
        self.model.eval()

    def score(self, question, sql):
        """One score for a question and a query."""
        inputs = self.tokenizer(
            question, canonical(sql), truncation=True, max_length=MAX_TOKENS, return_tensors="pt"
        )
        self.model.eval()
        with self._torch.no_grad():
            return self.model(**inputs).logits[0, 0].item()

    def compare(self, question, sql_a, sql_b):
        """The brief's form: "A" or "B", whichever scores higher; "A" on a tie."""
        return "A" if self.score(question, sql_a) >= self.score(question, sql_b) else "B"


def load(directory=WEIGHTS_DIR):
    """The scorer from the weights in directory, fetching them first if absent."""
    directory = Path(directory)
    if not directory.exists():
        fetch(directory)
    return Scorer(directory)
