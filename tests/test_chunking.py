import unittest

from backend.services.chunking_service import chunk_text, normalize_text


def build_document(sentence_count: int = 40) -> str:
    sentences = [
        f"Sentence {i} describes topic {i} and keeps going with a few more filler words."
        for i in range(1, sentence_count + 1)
    ]
    return " ".join(sentences)


def shared_overlap(previous: str, following: str) -> str:
    """Longest whole-word suffix of `previous` that also starts `following`."""
    prev_words = previous.split(" ")
    next_words = following.split(" ")

    for size in range(min(len(prev_words), len(next_words)), 0, -1):
        if prev_words[-size:] == next_words[:size]:
            return " ".join(prev_words[-size:])

    return ""


class TestNormalizeText(unittest.TestCase):

    def test_collapses_newlines_and_excess_whitespace(self):
        raw = "Line one\n\n   broken\tacross\nlines.  Done."

        self.assertEqual(normalize_text(raw), "Line one broken across lines. Done.")

    def test_whitespace_only_text_becomes_empty(self):
        self.assertEqual(normalize_text(" \n\n\t  \n"), "")


class TestChunkText(unittest.TestCase):

    def test_empty_text_returns_no_chunks(self):
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("  \n\n \t "), [])

    def test_each_chunk_fits_within_chunk_size(self):
        chunks = chunk_text(build_document())

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 500)
            self.assertTrue(chunk.strip())

    def test_respects_custom_chunk_size(self):
        chunks = chunk_text(build_document(), chunk_size=200, overlap=30)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 200)

    def test_chunks_are_not_tiny(self):
        chunks = chunk_text(build_document())

        # Every chunk except the final one should be reasonably full.
        for chunk in chunks[:-1]:
            self.assertGreater(len(chunk), 300)

    def test_consecutive_chunks_overlap(self):
        chunks = chunk_text(build_document())

        for previous, following in zip(chunks, chunks[1:]):
            overlap = shared_overlap(previous, following)

            self.assertTrue(overlap, "Chunks should share an overlapping tail")
            self.assertGreaterEqual(len(overlap), 25)
            self.assertLessEqual(len(overlap), 50)

    def test_no_word_is_cut_in_half(self):
        document = build_document()
        source_words = set(document.split())

        for chunk in chunk_text(document):
            for word in chunk.split():
                self.assertIn(word, source_words)

    def test_words_are_intact_when_breaking_a_long_sentence(self):
        # A single 700+ character sentence with no punctuation must still be
        # split at word boundaries.
        long_sentence = " ".join(f"token{i:03d}" for i in range(70))
        chunks = chunk_text(long_sentence, chunk_size=200, overlap=40)
        source_words = set(long_sentence.split())

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 200)
            for word in chunk.split():
                self.assertIn(word, source_words)

    def test_chunks_end_on_sentence_boundaries(self):
        chunks = chunk_text(build_document())

        for chunk in chunks:
            self.assertIn(chunk[-1], ".!?")

    def test_rejects_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_text(build_document(), chunk_size=100, overlap=100)


if __name__ == "__main__":
    unittest.main()
