import unittest
from types import SimpleNamespace

from app.source_anchors import build_page_anchors


class SourceAnchorTests(unittest.TestCase):
    def test_builds_metadata_anchors_and_deduplicates_same_document_page(self) -> None:
        first = SimpleNamespace(
            metadata={
                "document_id": "doc-a",
                "filename": "lecture.pdf",
                "page": 3,
                "total_pages": 12,
                "heading": "Critical Sections",
            },
            page_content="  A critical section protects shared state.\n Threads enter one at a time.  ",
        )
        duplicate = SimpleNamespace(
            metadata={
                "document_id": "doc-a",
                "filename": "lecture.pdf",
                "page": 3,
                "total_pages": 12,
            },
            page_content="A second chunk provides details about the same page.",
        )

        anchors = build_page_anchors([first, duplicate], {})

        self.assertEqual(len(anchors), 1)
        self.assertEqual(anchors[0]["anchor_id"], "doc-a:3")
        self.assertEqual(anchors[0]["document_id"], "doc-a")
        self.assertEqual(anchors[0]["filename"], "lecture.pdf")
        self.assertEqual(anchors[0]["page"], 3)
        self.assertEqual(anchors[0]["total_pages"], 12)
        self.assertEqual(anchors[0]["section"], "Critical Sections")
        self.assertIn("A critical section protects shared state.", anchors[0]["snippet"])


if __name__ == "__main__":
    unittest.main()
