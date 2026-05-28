from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import PurePosixPath
import zipfile

from .batch import FileError
from .config import (
    MAX_UPLOAD_BYTES,
    MAX_ZIP_MEMBER_BYTES,
    MAX_ZIP_MEMBERS,
    PDF_RENDER_DPI,
    SUPPORTED_ARCHIVE_EXTENSIONS,
    SUPPORTED_DOCUMENT_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    SUPPORTED_IMAGE_EXTENSIONS,
)


@dataclass
class UploadedBlob:
    file_name: str
    data: bytes
    content_type: str | None = None
    source_archive: str | None = None


@dataclass
class PageImage:
    file_name: str
    page_number: int
    total_pages: int
    image: object
    source_archive: str | None = None
    extracted_text: str = ""
    warnings: list[str] = field(default_factory=list)


def extension_for(file_name: str) -> str:
    suffix = PurePosixPath(file_name).suffix.lower()
    return suffix[1:] if suffix.startswith(".") else suffix


def is_supported_file(file_name: str) -> bool:
    return extension_for(file_name) in SUPPORTED_EXTENSIONS


def is_safe_zip_member(name: str) -> bool:
    path = PurePosixPath(name)
    if path.is_absolute():
        return False
    if any(part in {"", ".", ".."} for part in path.parts):
        return False
    if name.startswith("__MACOSX/") or PurePosixPath(name).name.startswith("."):
        return False
    return True


def normalize_uploads(blobs: list[UploadedBlob]) -> tuple[list[PageImage], list[FileError]]:
    pages: list[PageImage] = []
    errors: list[FileError] = []

    if not blobs:
        errors.append(
            FileError(
                file_name="",
                error="empty_upload",
                detail="No files were uploaded.",
            )
        )
        return pages, errors

    for blob in blobs:
        blob_pages, blob_errors = normalize_blob(blob)
        pages.extend(blob_pages)
        errors.extend(blob_errors)

    return pages, errors


def normalize_blob(blob: UploadedBlob) -> tuple[list[PageImage], list[FileError]]:
    if not blob.file_name:
        return [], [
            FileError(
                file_name="",
                source_archive=blob.source_archive,
                error="missing_filename",
                detail="Uploaded file did not include a filename.",
            )
        ]

    if len(blob.data) == 0:
        return [], [
            FileError(
                file_name=blob.file_name,
                source_archive=blob.source_archive,
                error="empty_file",
                detail="File has zero bytes.",
            )
        ]

    if len(blob.data) > MAX_UPLOAD_BYTES and blob.source_archive is None:
        return [], [
            FileError(
                file_name=blob.file_name,
                error="file_too_large",
                detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.",
            )
        ]

    ext = extension_for(blob.file_name)
    if ext in SUPPORTED_ARCHIVE_EXTENSIONS:
        return _normalize_zip(blob)
    if ext in SUPPORTED_DOCUMENT_EXTENSIONS:
        return _normalize_pdf(blob)
    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        return _normalize_image(blob)

    return [], [
        FileError(
            file_name=blob.file_name,
            source_archive=blob.source_archive,
            error="unsupported_file_type",
            detail=f"Unsupported extension '.{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}.",
        )
    ]


def _normalize_zip(blob: UploadedBlob) -> tuple[list[PageImage], list[FileError]]:
    pages: list[PageImage] = []
    errors: list[FileError] = []

    try:
        archive = zipfile.ZipFile(BytesIO(blob.data))
    except zipfile.BadZipFile:
        return [], [
            FileError(
                file_name=blob.file_name,
                source_archive=blob.source_archive,
                error="corrupt_zip",
                detail="Could not read the ZIP archive.",
            )
        ]

    members = [member for member in archive.infolist() if not member.is_dir()]
    if len(members) > MAX_ZIP_MEMBERS:
        return [], [
            FileError(
                file_name=blob.file_name,
                source_archive=blob.source_archive,
                error="zip_too_many_files",
                detail=f"ZIP contains {len(members)} files; limit is {MAX_ZIP_MEMBERS}.",
            )
        ]

    for member in members:
        if not is_safe_zip_member(member.filename):
            errors.append(
                FileError(
                    file_name=member.filename,
                    source_archive=blob.file_name,
                    error="unsafe_zip_member",
                    detail="ZIP member path is absolute, hidden, or contains parent-directory traversal.",
                )
            )
            continue

        if member.file_size > MAX_ZIP_MEMBER_BYTES:
            errors.append(
                FileError(
                    file_name=member.filename,
                    source_archive=blob.file_name,
                    error="zip_member_too_large",
                    detail=f"ZIP member exceeds {MAX_ZIP_MEMBER_BYTES // (1024 * 1024)} MB.",
                )
            )
            continue

        if not is_supported_file(member.filename):
            errors.append(
                FileError(
                    file_name=member.filename,
                    source_archive=blob.file_name,
                    error="unsupported_file_type",
                    detail="ZIP member type is not supported.",
                )
            )
            continue

        data = archive.read(member)
        nested_blob = UploadedBlob(
            file_name=member.filename,
            data=data,
            content_type=None,
            source_archive=blob.file_name,
        )
        member_pages, member_errors = normalize_blob(nested_blob)
        pages.extend(member_pages)
        errors.extend(member_errors)

    return pages, errors


def _normalize_image(blob: UploadedBlob) -> tuple[list[PageImage], list[FileError]]:
    try:
        from PIL import Image, ImageSequence, UnidentifiedImageError
    except ImportError:
        return [], [
            FileError(
                file_name=blob.file_name,
                source_archive=blob.source_archive,
                error="missing_dependency",
                detail="Install Pillow to process image uploads.",
            )
        ]

    try:
        image = Image.open(BytesIO(blob.data))
        frames = [frame.convert("RGB").copy() for frame in ImageSequence.Iterator(image)]
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return [], [
            FileError(
                file_name=blob.file_name,
                source_archive=blob.source_archive,
                error="corrupt_image",
                detail=str(exc),
            )
        ]

    total_pages = len(frames)
    return [
        PageImage(
            file_name=blob.file_name,
            source_archive=blob.source_archive,
            page_number=index + 1,
            total_pages=total_pages,
            image=frame,
            extracted_text="",
            warnings=[],
        )
        for index, frame in enumerate(frames)
    ], []


def _normalize_pdf(blob: UploadedBlob) -> tuple[list[PageImage], list[FileError]]:
    try:
        import fitz
        from PIL import Image
    except ImportError:
        return [], [
            FileError(
                file_name=blob.file_name,
                source_archive=blob.source_archive,
                error="missing_dependency",
                detail="Install PyMuPDF and Pillow to process PDF uploads.",
            )
        ]

    try:
        document = fitz.open(stream=blob.data, filetype="pdf")
    except Exception as exc:
        return [], [
            FileError(
                file_name=blob.file_name,
                source_archive=blob.source_archive,
                error="corrupt_pdf",
                detail=str(exc),
            )
        ]

    total_pages = document.page_count
    if total_pages == 0:
        return [], [
            FileError(
                file_name=blob.file_name,
                source_archive=blob.source_archive,
                error="empty_pdf",
                detail="PDF contains no pages.",
            )
        ]

    zoom = PDF_RENDER_DPI / 72
    matrix = fitz.Matrix(zoom, zoom)
    pages: list[PageImage] = []

    for index in range(total_pages):
        try:
            page = document.load_page(index)
            text = page.get_text("text")
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            image = Image.open(BytesIO(pixmap.tobytes("png"))).convert("RGB")
            pages.append(
                PageImage(
                    file_name=blob.file_name,
                    source_archive=blob.source_archive,
                    page_number=index + 1,
                    total_pages=total_pages,
                    image=image,
                    extracted_text=text or "",
                    warnings=[],
                )
            )
        except Exception as exc:
            return pages, [
                FileError(
                    file_name=blob.file_name,
                    source_archive=blob.source_archive,
                    error="pdf_render_error",
                    detail=f"Failed to render page {index + 1}: {exc}",
                )
            ]

    return pages, []
