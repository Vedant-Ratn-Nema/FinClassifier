import io
import importlib.util
import unittest
import zipfile

from app.file_loader import (
    UploadedBlob,
    extension_for,
    is_safe_zip_member,
    is_supported_file,
    normalize_blob,
)


HAS_PIL = importlib.util.find_spec("PIL") is not None
HAS_FITZ = importlib.util.find_spec("fitz") is not None


class FileLoaderTests(unittest.TestCase):
    def test_supported_extensions(self):
        self.assertEqual(extension_for("scan.PDF"), "pdf")
        self.assertTrue(is_supported_file("invoice.tiff"))
        self.assertTrue(is_supported_file("batch.zip"))
        self.assertFalse(is_supported_file("notes.docx"))

    def test_zip_member_safety(self):
        self.assertTrue(is_safe_zip_member("folder/invoice.pdf"))
        self.assertFalse(is_safe_zip_member("../secret.pdf"))
        self.assertFalse(is_safe_zip_member("/tmp/secret.pdf"))
        self.assertFalse(is_safe_zip_member("__MACOSX/._scan.pdf"))
        self.assertFalse(is_safe_zip_member(".hidden.pdf"))

    def test_unsupported_upload_returns_error(self):
        pages, errors = normalize_blob(UploadedBlob("notes.docx", b"data"))

        self.assertEqual(pages, [])
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].error, "unsupported_file_type")

    def test_zip_reports_unsupported_member_without_extracting_to_disk(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("notes.docx", b"data")

        pages, errors = normalize_blob(UploadedBlob("batch.zip", buffer.getvalue()))

        self.assertEqual(pages, [])
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].source_archive, "batch.zip")
        self.assertEqual(errors[0].error, "unsupported_file_type")

    @unittest.skipUnless(HAS_PIL, "Pillow is required for image normalization tests")
    def test_single_image_normalizes_to_one_page(self):
        from PIL import Image

        buffer = io.BytesIO()
        Image.new("RGB", (300, 500), "white").save(buffer, format="PNG")

        pages, errors = normalize_blob(UploadedBlob("invoice.png", buffer.getvalue()))

        self.assertEqual(errors, [])
        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0].page_number, 1)
        self.assertEqual(pages[0].total_pages, 1)

    @unittest.skipUnless(HAS_PIL, "Pillow is required for TIFF normalization tests")
    def test_multi_page_tiff_normalizes_each_frame(self):
        from PIL import Image

        first = Image.new("RGB", (300, 500), "white")
        second = Image.new("RGB", (300, 500), "gray")
        buffer = io.BytesIO()
        first.save(buffer, format="TIFF", save_all=True, append_images=[second])

        pages, errors = normalize_blob(UploadedBlob("packet.tiff", buffer.getvalue()))

        self.assertEqual(errors, [])
        self.assertEqual(len(pages), 2)
        self.assertEqual([page.page_number for page in pages], [1, 2])
        self.assertEqual([page.total_pages for page in pages], [2, 2])

    @unittest.skipUnless(HAS_PIL and HAS_FITZ, "PyMuPDF and Pillow are required for PDF tests")
    def test_pdf_normalizes_to_page_images(self):
        import fitz

        document = fitz.open()
        page = document.new_page(width=300, height=500)
        page.insert_text((32, 32), "Invoice")
        buffer = document.tobytes()
        document.close()

        pages, errors = normalize_blob(UploadedBlob("invoice.pdf", buffer))

        self.assertEqual(errors, [])
        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0].file_name, "invoice.pdf")
        self.assertEqual(pages[0].total_pages, 1)
        self.assertIn("Invoice", pages[0].extracted_text)

    @unittest.skipUnless(HAS_PIL and HAS_FITZ, "PyMuPDF and Pillow are required for ZIP mixed tests")
    def test_zip_with_supported_members_normalizes_nested_files(self):
        import fitz
        from PIL import Image

        image_buffer = io.BytesIO()
        Image.new("RGB", (300, 500), "white").save(image_buffer, format="PNG")

        document = fitz.open()
        document.new_page(width=300, height=500)
        pdf_bytes = document.tobytes()
        document.close()

        archive_buffer = io.BytesIO()
        with zipfile.ZipFile(archive_buffer, "w") as archive:
            archive.writestr("invoice.png", image_buffer.getvalue())
            archive.writestr("budget.pdf", pdf_bytes)

        pages, errors = normalize_blob(UploadedBlob("batch.zip", archive_buffer.getvalue()))

        self.assertEqual(errors, [])
        self.assertEqual(len(pages), 2)
        self.assertEqual({page.source_archive for page in pages}, {"batch.zip"})
        self.assertEqual({page.file_name for page in pages}, {"invoice.png", "budget.pdf"})


if __name__ == "__main__":
    unittest.main()
