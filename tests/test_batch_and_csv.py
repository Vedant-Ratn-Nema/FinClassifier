import unittest

from app.batch import FileError, PageClassification, build_response
from app.config import RVL_LABELS
from app.csv_export import results_to_csv


class BatchAndCsvTests(unittest.TestCase):
    def test_build_response_groups_pages_and_review_items(self):
        pages = [
            PageClassification(
                item_id="1",
                file_name="packet.pdf",
                page_number=1,
                total_pages=2,
                predicted_label="invoice",
                confidence=0.9,
                top_k=[{"label": "invoice", "score": 0.9}],
                finance_status="financial_confirmed",
                review_required=False,
                review_reason=[],
                confidence_band="high",
                margin=0.8,
            ),
            PageClassification(
                item_id="2",
                file_name="packet.pdf",
                page_number=2,
                total_pages=2,
                predicted_label="form",
                confidence=0.52,
                top_k=[{"label": "form", "score": 0.52}],
                finance_status="financial_possible",
                review_required=True,
                review_reason=["business_adjacent_label:form"],
                confidence_band="medium",
                margin=0.07,
            ),
        ]

        result = build_response(pages, [], "test-model", RVL_LABELS)

        self.assertEqual(result["batch_summary"]["classified_files"], 1)
        self.assertEqual(result["batch_summary"]["classified_pages"], 2)
        self.assertEqual(result["batch_summary"]["review_count"], 1)
        self.assertTrue(result["file_results"][0]["review_required"])
        self.assertEqual(result["file_results"][0]["review_pages"], [2])

    def test_csv_includes_page_rows_and_errors(self):
        page = PageClassification(
            item_id="1",
            file_name="invoice.png",
            page_number=1,
            total_pages=1,
            predicted_label="invoice",
            confidence=0.91,
            top_k=[{"label": "invoice", "score": 0.91}],
            finance_status="financial_confirmed",
            review_required=False,
            review_reason=[],
            confidence_band="high",
            margin=0.8,
        )
        error = FileError("bad.txt", "unsupported_file_type", "Unsupported extension '.txt'.")
        result = build_response([page], [error], "test-model", RVL_LABELS)
        csv_text = results_to_csv(result)

        self.assertIn("invoice.png", csv_text)
        self.assertIn("bad.txt", csv_text)
        self.assertIn("ERROR", csv_text)


if __name__ == "__main__":
    unittest.main()

