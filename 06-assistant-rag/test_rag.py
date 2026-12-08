import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rag import ABSTENTION, Index, Passage, ask, read_passages, render


class RagTests(unittest.TestCase):
    def setUp(self):
        self.excerpt = "Le portefeuille contient cinq actions."
        self.passages = [Passage("note.md#L2", self.excerpt)]
        self.index = Index(self.passages)
        self.claim = {"phrase": "Il y a cinq actions.", "source": "S1", "extrait": self.excerpt}

    def test_pipeline_and_request(self):
        reply = json.dumps({"message": {"content": json.dumps({"affirmations": [self.claim]})}})
        with patch("rag.request.urlopen", return_value=io.BytesIO(reply.encode())) as api:
            result = ask(self.index, "Combien d’actions contient le portefeuille ?", "test")
        payload = json.loads(api.call_args.args[0].data)
        self.assertEqual(json.loads(payload["messages"][1]["content"])["documents"]["S1"], self.excerpt)
        self.assertIn("note.md#L2", result)
        self.assertIn(self.claim["phrase"], result)

    def test_no_context_skips_generator(self):
        with patch("rag.generate") as generator:
            self.assertEqual(ask(self.index, "guitare acoustique", "test"), ABSTENTION)
            generator.assert_not_called()

    def test_invalid_evidence_rejects_whole_answer(self):
        for change in ({"source": "S8"}, {"extrait": "Cette citation est inventée."}, {"phrase": ""}):
            with self.subTest(change=change):
                claims = [self.claim, self.claim | change]
                self.assertEqual(render({"affirmations": claims}, self.passages), ABSTENTION)

    def test_explicit_abstention(self):
        self.assertEqual(render({"affirmations": []}, self.passages), ABSTENTION)

    def test_custom_document_lines_and_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "notes.txt"
            path.write_text("# Sujet\n" + "mot " * 132, encoding="utf-8")
            passages = read_passages(Path(tmp), True)
            self.assertEqual(len(passages), 2)
            self.assertEqual([p.source for p in passages], ["notes.txt#L2"] * 2)


if __name__ == "__main__":
    unittest.main()
