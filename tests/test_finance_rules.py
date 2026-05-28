import unittest

from app.finance_rules import route_financial


class FinanceRuleTests(unittest.TestCase):
    def test_high_confidence_invoice_is_confirmed_without_review(self):
        decision = route_financial(
            [
                {"label": "invoice", "score": 0.88},
                {"label": "form", "score": 0.05},
                {"label": "memo", "score": 0.03},
            ]
        )

        self.assertEqual(decision.finance_status, "financial_confirmed")
        self.assertFalse(decision.review_required)
        self.assertEqual(decision.review_reason, [])

    def test_close_invoice_secondary_is_financial_possible(self):
        decision = route_financial(
            [
                {"label": "form", "score": 0.52},
                {"label": "invoice", "score": 0.46},
                {"label": "memo", "score": 0.02},
            ]
        )

        self.assertEqual(decision.finance_status, "financial_possible")
        self.assertTrue(decision.review_required)
        self.assertIn("financial_label_close_in_top_k", decision.review_reason)
        self.assertIn("weak_top1_top2_margin", decision.review_reason)

    def test_confident_non_financial_supported_class_does_not_need_review(self):
        decision = route_financial(
            [
                {"label": "advertisement", "score": 0.84},
                {"label": "letter", "score": 0.07},
            ]
        )

        self.assertEqual(decision.finance_status, "non_financial_supported")
        self.assertFalse(decision.review_required)

    def test_low_confidence_is_unsupported_or_ood(self):
        decision = route_financial(
            [
                {"label": "news article", "score": 0.31},
                {"label": "invoice", "score": 0.29},
                {"label": "form", "score": 0.21},
            ]
        )

        self.assertEqual(decision.finance_status, "financial_possible")
        self.assertTrue(decision.review_required)
        self.assertIn("low_confidence", decision.review_reason)


if __name__ == "__main__":
    unittest.main()

