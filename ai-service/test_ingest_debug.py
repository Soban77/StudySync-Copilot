import asyncio
import builtins
import traceback
from io import BytesIO
from pathlib import Path

from fastapi import UploadFile

import app.rag as rag


def create_sample_pdf() -> bytes:
    content = b"BT /F1 18 Tf 72 720 Td (Ingestion diagnostic sample) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n"
        + content
        + b"\nendstream",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for object_id, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{object_id} 0 obj\n".encode())
        pdf.extend(body)
        pdf.extend(b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode())
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010} 00000 n \n".encode())
    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode()
    )
    return bytes(pdf)


async def run_ingest() -> None:
    phase = "upload preparation"
    last_write_path = None
    original_makedirs = rag.os.makedirs
    original_open = builtins.open
    original_pdf_loader = rag.PyPDFLoader
    original_vector_store = rag._vector_store

    def tracked_makedirs(*args, **kwargs):
        nonlocal phase
        phase = "directory creation"
        result = original_makedirs(*args, **kwargs)
        print(f"Directory creation succeeded: {Path(args[0]).resolve()}")
        return result

    class TrackedFile:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            self.stream.__enter__()
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def write(self, data):
            nonlocal phase
            phase = "file writing"
            written = self.stream.write(data)
            print(f"File write succeeded: {len(data)} bytes")
            phase = "PDF parsing and document processing"
            return written

    def tracked_open(path, mode="r", *args, **kwargs):
        nonlocal phase, last_write_path
        if "w" in mode and "b" in mode:
            phase = "file opening/writing"
            last_write_path = Path(path).resolve()
            print(f"Opening destination for write ({len(str(last_write_path))} characters): {last_write_path}")
            return TrackedFile(original_open(path, mode, *args, **kwargs))
        return original_open(path, mode, *args, **kwargs)

    def tracked_pdf_loader(*args, **kwargs):
        nonlocal phase
        phase = "PDF parsing"
        print(f"Loading PDF: {args[0]}")
        return original_pdf_loader(*args, **kwargs)

    def tracked_vector_store(*args, **kwargs):
        nonlocal phase
        phase = "Gemini embeddings/Chroma indexing"
        print("Starting Gemini embeddings/Chroma indexing")
        return original_vector_store(*args, **kwargs)

    rag.os.makedirs = tracked_makedirs
    rag.open = tracked_open
    rag.PyPDFLoader = tracked_pdf_loader
    rag._vector_store = tracked_vector_store
    try:
        upload = UploadFile(
            filename="ingest_debug.pdf",
            file=BytesIO(create_sample_pdf()),
        )
        print(f"Ingestion directory: {rag.INGESTION_DIR.resolve()}")
        result = await rag.ingest("test_room_123", "test_document_debug", upload)
        print(f"Ingestion succeeded: filename={result[0]}, chunks={result[1]}")
    except Exception:
        print(f"Ingestion failed during: {phase}")
        if last_write_path is not None:
            print(f"Ingestion directory still exists: {rag.INGESTION_DIR.is_dir()}")
            short_probe = rag.INGESTION_DIR / ".ingest-debug-probe"
            try:
                with original_open(short_probe, "wb") as probe:
                    probe.write(b"probe")
                print("Short-path write in the same directory succeeded")
            except Exception:
                print("Short-path write in the same directory failed")
                print(traceback.format_exc())
            finally:
                short_probe.unlink(missing_ok=True)
        print(traceback.format_exc())
    finally:
        rag.os.makedirs = original_makedirs
        del rag.open
        rag.PyPDFLoader = original_pdf_loader
        rag._vector_store = original_vector_store


if __name__ == "__main__":
    asyncio.run(run_ingest())
