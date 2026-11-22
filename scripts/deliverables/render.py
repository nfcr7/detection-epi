"""Conversion DOCX/PPTX -> PDF (Microsoft Office via COM) et PDF -> images de contrôle."""
from __future__ import annotations

from pathlib import Path


def docx_to_pdf(docx: Path, pdf: Path) -> Path:
    from docx2pdf import convert

    convert(str(docx), str(pdf))
    return pdf


def pptx_to_pdf(pptx: Path, pdf: Path) -> Path:
    import comtypes.client

    app = comtypes.client.CreateObject("PowerPoint.Application")
    try:
        pres = app.Presentations.Open(str(pptx.resolve()), WithWindow=False)
        pres.SaveAs(str(pdf.resolve()), 32)  # ppSaveAsPDF
        pres.Close()
    finally:
        app.Quit()
    return pdf


def pdf_pages(pdf: Path) -> int:
    import pypdfium2 as pdfium

    return len(pdfium.PdfDocument(str(pdf)))


def pdf_to_images(pdf: Path, out_dir: Path, prefix: str, scale: float = 1.4) -> list[Path]:
    import pypdfium2 as pdfium

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{prefix}-*.png"):
        old.unlink()
    doc = pdfium.PdfDocument(str(pdf))
    paths = []
    for i in range(len(doc)):
        p = out_dir / f"{prefix}-{i + 1:02d}.png"
        doc[i].render(scale=scale).to_pil().save(p)
        paths.append(p)
    return paths
