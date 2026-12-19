"""Regression tests run without a network connection or AI model."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from langchain_core.embeddings import Embeddings
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject, DictionaryObject, NameObject,
)

from app import tasks, vectorstore


class TestEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [1.0, float("methods" in text.lower()), 0.5]


def create_pdf(path):
    writer = PdfWriter()
    page = writer.add_blank_page(612, 792)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
    })
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 18 Tf 40 700 Td (Research methods and reproducible findings.) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(content)
    writer.add_blank_page(612, 792)
    with open(path, "wb") as handle:
        writer.write(handle)


class RetrievalTests(unittest.TestCase):
    def test_ingestion_isolation_duplicate_retrieval_and_delete(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "paper.pdf"
            create_pdf(pdf)
            session = uuid4().hex
            other = uuid4().hex
            with patch.object(vectorstore, "get_embeddings", return_value=TestEmbeddings()):
                result = vectorstore.ingest_paper(pdf, "Methods", session)
                self.assertTrue(result["success"], result)
                self.assertEqual(result["pages"], 2)
                self.assertEqual(result["chunks_stored"], 1)
                self.assertFalse(vectorstore.ingest_paper(pdf, "Methods", session)["success"])
                self.assertEqual(vectorstore.get_all_papers(session), ["Methods"])
                self.assertEqual(vectorstore.get_all_papers(other), [])
                chunks = tasks.retrieve_context("methods", session_id=session)
                self.assertEqual(chunks[0]["page_number"], 1)
                self.assertEqual(chunks[0]["paper_name"], "Methods")
                self.assertTrue(vectorstore.delete_paper("Methods", session))
                self.assertEqual(vectorstore.get_all_papers(session), [])

    def test_bundled_sample_has_text_and_page_numbers(self):
        sample = Path(__file__).resolve().parents[1] / "app" / "assets" / "sample-research-note.pdf"
        chunks = vectorstore.load_and_split_pdf(sample, "Sample")
        self.assertEqual({chunk.metadata["page_number"] for chunk in chunks}, {1, 2})
        self.assertTrue(any("fictional" in chunk.page_content.lower() for chunk in chunks))

    def test_blank_pdf_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "blank.pdf"
            writer = PdfWriter()
            writer.add_blank_page(612, 792)
            with open(path, "wb") as handle:
                writer.write(handle)
            result = vectorstore.ingest_paper(path, "Blank", uuid4().hex)
            self.assertFalse(result["success"])
            self.assertIn("OCR", result["error"])


class AnswerTests(unittest.TestCase):
    def test_streaming_and_nonstreaming_citations_match(self):
        chunks = [
            {"paper_name": "Methods", "page_number": 2, "content": "Text", "relevance_score": 0.1}
        ]
        ranked = tasks.rerank_results(chunks, "methods")

        class FakeModel:
            def invoke(self, prompt):
                return "Finding [1]."

            def stream(self, prompt):
                yield "Finding "
                yield "[1]."

        with patch.object(tasks, "get_llm", return_value=FakeModel()):
            result = tasks.generate_answer("methods", ranked, [], False)
            stream = list(tasks.generate_answer_stream("methods", ranked, [], False))
        self.assertEqual("".join(stream[:-1]), result["answer"])
        self.assertEqual(stream[-1]["sources"], result["sources"])
        self.assertEqual(result["sources"][0]["page_number"], 2)

    def test_empty_retrieval_does_not_call_model(self):
        with patch.object(tasks, "get_llm") as model:
            self.assertEqual(tasks.generate_answer("question", [], [])["sources"], [])
            self.assertEqual(list(tasks.generate_answer_stream("question", [], []))[-1]["sources"], [])
        model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
