"""Small, deterministic substitutes for model calls in the library lessons.

LightRAG runs its normal storage, indexing, retrieval and prompt code. Only
these two policies and the classroom question have scripted model responses.
"""
from collections import Counter
import json
import logging
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc, Tokenizer

DATA = Path(__file__).resolve().parents[1] / "data"
STUDENT = "student-borrowing.md"
RENEWALS = "renewals-and-reservations.md"
QUESTION = "Someone has reserved my book. Can I keep it for another week?"
WORDS = (
    "book student borrow loan reserve reservation reserved renew "
    "renewal days due return limit account card teacher"
).split()


def settings():
    """Fix the keyword inputs across modes so only the search route changes."""
    return QueryParam(
        mode="mix", ll_keywords=["renewal"], hl_keywords=["reservation", "renewal"],
        top_k=1, chunk_top_k=2, enable_rerank=False,
    )


def label(chunk):
    """Shorten a returned chunk ID only for display, e.g. renewals chunk 0 → R0."""
    initial = {STUDENT: "S", RENEWALS: "R"}[chunk["file_path"]]
    return initial + str(int(chunk["chunk_id"].rsplit("-", 1)[1]))


class Characters:
    """A reversible tokenizer that needs no download. One character = one token."""

    def encode(self, text):
        return list(map(ord, text))

    def decode(self, ids):
        return "".join(map(chr, ids))


async def embed(texts):
    """One coordinate per word. LightRAG's vector store compares directions."""
    rows = []
    for text in texts:
        counts = Counter(re.findall("[a-z]+", text.lower()))
        rows.append([counts[word] for word in WORDS])
    return np.array(rows, dtype=np.float32)


# Each key identifies one chunk. These are hand-written examples of the
# extraction model's output format. LightRAG parses and merges the records.
EXTRACTIONS = {
    "7 extra days": """
entity|Renewal|Method|A renewal extends a loan before its due date.
entity|Seven Extra Days|Data|Seven days added to the original due date.
entity|Reservation|Concept|Another reader has reserved a book.
entity|Library Account|Artifact|An account used to renew a book.
relation|Renewal|Seven Extra Days|duration|An eligible renewal adds seven days.
relation|Renewal|Reservation|eligibility|A prior reservation prevents renewal.
relation|Renewal|Library Account|access|Sign in to the account before you renew.
""",
    "after a successful renewal": """
entity|Renewal|Method|A completed renewal establishes a new due date.
entity|Reservation|Concept|A reservation lets the next reader borrow the book.
relation|Reservation|Renewal|timing|A reservation after renewal does not shorten the loan.
""",
    "cancel the reservation": """
entity|Reservation|Concept|A reservation expires after the collection deadline.
entity|Library Account|Artifact|An account used to cancel a reservation.
relation|Reservation|Library Account|cancellation|Readers can cancel a reservation in their account.
""",
    "3 books at a time": """
entity|Student|Person|A student can borrow up to three books for 14 days each.
entity|Library Account|Artifact|A student needs an active account to borrow.
relation|Student|Library Account|eligibility|A student must have an active account to borrow.
""",
    "A reservation takes up a place": """
entity|Reservation|Concept|A reservation holds a book for collection.
entity|Borrowing Limit|Concept|The limit counts books on loan.
relation|Reservation|Borrowing Limit|checkout|A reservation counts toward the limit only at checkout.
""",
    "Keep your return receipt": """
entity|Return Receipt|Artifact|A return receipt records a return.
entity|Library Account|Artifact|Staff can correct the account after a return.
relation|Return Receipt|Library Account|correction|A return receipt helps staff correct an account.
""",
}


def quote_rule(system_prompt):
    """A tiny extractive reader. Cite a matching sentence or abstain."""
    for line in system_prompt.splitlines():
        if line.startswith("{") and '"reference_id"' in line and '"content"' in line:
            row = json.loads(line)
            rule = re.search(r"If another reader has a reservation,[^.]+\.", row["content"])
            if rule:
                return f'{rule[0]} [{row["reference_id"]}]'
    return "I found no passage stating this rule."


class Lab:
    """One disposable index per run. The saved indexes remain untouched."""

    def __init__(self):
        self.directory = TemporaryDirectory(prefix="library-lesson-")
        self.log_levels = {}
        self.answers = []
        self.extractions = []

    async def open(self, *, indexed=True):
        """Open a fresh directory. By default repeat the insert from lesson 2."""
        async def model(prompt, system_prompt=None, **kwargs):
            if prompt == QUESTION:
                self.answers.append((system_prompt, prompt))
                return quote_rule(system_prompt)
            for key, records in EXTRACTIONS.items():
                if key in prompt:
                    reply = records.strip().replace("|", "<|#|>") + "\n<|COMPLETE|>"
                    self.extractions.append((prompt, reply))
                    return reply
            raise ValueError("Use the supplied chunks and keywords, or switch to the live lab.")

        # Avoid printing first-run configuration notices in each notebook.
        for name in ("lightrag", "nano-vectordb"):
            log = logging.getLogger(name)
            self.log_levels[name] = log.level
            log.setLevel(logging.ERROR)
        self.rag = LightRAG(
            working_dir=self.directory.name,
            tokenizer=Tokenizer("characters", Characters()),
            embedding_func=EmbeddingFunc(len(WORDS), embed, model_name="word-counts"),
            llm_model_name="classroom-reader",
            llm_model_func=model,
            entity_extract_max_gleaning=0,
            kg_chunk_pick_method="VECTOR",
            addon_params={"language": "English", "chunker": {"fixed_token": {
                "chunk_token_size": 600, "chunk_overlap_token_size": 50,
            }}},
        )
        await self.rag.initialize_storages()
        if indexed:
            files = [STUDENT, RENEWALS]
            texts = [(DATA / name).read_text(encoding="utf-8") for name in files]
            track = await self.rag.ainsert(texts, file_paths=files)
            docs = await self.rag.aget_docs_by_track_id(track)
            self.docs = docs
            if len(docs) != 2 or any(d.status.value != "processed" for d in docs.values()):
                raise RuntimeError(f"Check the two sample policies and the index log. {docs}")
        return self.rag

    async def close(self):
        await self.rag.finalize_storages()
        self.directory.cleanup()
        for name, level in self.log_levels.items():
            logging.getLogger(name).setLevel(level)
