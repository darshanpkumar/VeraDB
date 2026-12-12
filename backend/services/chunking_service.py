import re

DEFAULT_CHUNK_SIZE = 500
DEFAULT_OVERLAP = 50

# Sentence boundary: whitespace following terminal punctuation
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """
    Collapses runs of whitespace (including the stray newlines PDF layout
    leaves mid-sentence) into single spaces.
    """
    return _WHITESPACE.sub(" ", text).strip()


def _split_sentences(text: str) -> list[str]:
    return [sentence for sentence in _SENTENCE_SPLIT.split(text) if sentence]


def _split_long_sentence(sentence: str, chunk_size: int) -> list[str]:
    """
    Breaks a sentence longer than chunk_size at word boundaries, so a chunk
    never ends in the middle of a word.
    """
    pieces = []
    current = ""

    for word in sentence.split(" "):
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            pieces.append(current)
            current = word

    if current:
        pieces.append(current)

    return pieces


def _overlap_tail(chunk: str, overlap: int) -> str:
    """
    Returns the trailing overlap characters of a chunk, snapped forward to a
    word boundary so the next chunk starts on a whole word.
    """
    if overlap <= 0 or len(chunk) <= overlap:
        return ""

    tail = chunk[len(chunk) - overlap:]
    space = tail.find(" ")

    if space == -1:
        return ""

    return tail[space + 1:].strip()


def _fit_tail(tail: str, unit: str, chunk_size: int) -> str:
    """
    Drops leading words from the overlap until it fits ahead of the next unit,
    keeping every chunk within chunk_size.
    """
    while tail and len(tail) + 1 + len(unit) > chunk_size:
        parts = tail.split(" ", 1)
        tail = parts[1] if len(parts) > 1 else ""

    return tail


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    """
    Slices a document into sentence-aware chunks of roughly chunk_size
    characters with a character overlap between consecutive chunks. Words are
    never cut in half.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    normalized = normalize_text(text)

    if not normalized:
        return []

    # Each unit is a whole sentence, or word-aligned pieces of an oversized one.
    units = []
    for sentence in _split_sentences(normalized):
        if len(sentence) <= chunk_size:
            units.append(sentence)
        else:
            units.extend(_split_long_sentence(sentence, chunk_size))

    chunks = []
    current = ""

    for unit in units:
        candidate = f"{current} {unit}" if current else unit

        if not current or len(candidate) <= chunk_size:
            current = candidate
            continue

        chunks.append(current)

        tail = _fit_tail(_overlap_tail(current, overlap), unit, chunk_size)
        current = f"{tail} {unit}" if tail else unit

    if current:
        chunks.append(current)

    return chunks
