import unittest

from app.guardrails import apply_guardrails, infer_text_evidence


class GuardrailTests(unittest.TestCase):
    def test_invoice_pdf_text_overrides_visual_budget_prediction(self):
        prediction = {
            "predicted_label": "budget",
            "confidence": 0.902,
            "top_k": [
                {"label": "budget", "score": 0.902},
                {"label": "specification", "score": 0.015},
                {"label": "advertisement", "score": 0.010},
                {"label": "invoice", "score": 0.009},
            ],
            "finance_status": "financial_confirmed",
            "review_required": False,
            "review_reason": [],
            "confidence_band": "high",
            "margin": 0.887,
        }
        page_text = "Plan Charges From Date To Date Rental Taxes Total Payment Summary"
        document_text = (
            "TAX INVOICE Invoice No KA-B1-153557029 Invoice Date 01/02/2026 "
            "Amount Payable Total Amount to be paid CGST SGST SAC Code This Invoice"
        )

        result = apply_guardrails(
            prediction,
            file_name="INV-KA-B1-153557029-102766032460-FEBRUARY-2026.pdf",
            page_text=page_text,
            document_text=document_text,
        )

        self.assertEqual(result["predicted_label"], "invoice")
        self.assertTrue(result["guardrail_applied"])
        self.assertEqual(result["model_predicted_label"], "budget")
        self.assertTrue(result["review_required"])
        self.assertIn("guardrail_override:budget->invoice", result["review_reason"])

    def test_strong_invoice_text_overrides_high_confidence_advertisement(self):
        prediction = {
            "predicted_label": "advertisement",
            "confidence": 0.906,
            "top_k": [
                {"label": "advertisement", "score": 0.906},
                {"label": "form", "score": 0.009},
            ],
            "finance_status": "non_financial_supported",
            "review_required": False,
            "review_reason": [],
            "confidence_band": "high",
            "margin": 0.897,
        }
        text = (
            "Terms Conditions tax on this invoice is not payable under reverse charge "
            "GST registration no Payment Modes Amount Payable"
        )
        document_text = "TAX INVOICE Invoice No Invoice Date Amount Payable CGST SGST SAC Code " + text

        result = apply_guardrails(
            prediction,
            file_name="INV-KA-B1-153557029-102766032460-FEBRUARY-2026.pdf",
            page_text=text,
            document_text=document_text,
        )

        self.assertEqual(result["predicted_label"], "invoice")
        self.assertTrue(result["guardrail_applied"])
        self.assertEqual(result["finance_status"], "financial_confirmed")

    def test_weak_filename_only_hint_does_not_override(self):
        prediction = {
            "predicted_label": "advertisement",
            "confidence": 0.9,
            "top_k": [{"label": "advertisement", "score": 0.9}],
            "finance_status": "non_financial_supported",
            "review_required": False,
            "review_reason": [],
            "confidence_band": "high",
            "margin": 0.8,
        }

        result = apply_guardrails(prediction, file_name="invitation-ad.pdf")

        self.assertEqual(result["predicted_label"], "advertisement")
        self.assertFalse(result["guardrail_applied"])

    def test_evidence_supports_non_finance_label(self):
        evidence = infer_text_evidence(
            file_name="candidate_resume.pdf",
            page_text="Resume Professional Experience Education Skills",
        )

        self.assertEqual(evidence.label, "resume")
        self.assertGreaterEqual(evidence.score, 11)


if __name__ == "__main__":
    unittest.main()

