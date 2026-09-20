"""
Generate small synthetic PDF / HTML / DOCX / XLSX files.

These exercise the modality detection and feature-extraction paths of the
direct-file detector. They are NOT malicious and are NOT drawn from the
CIC-Trap4Phish corpus — they are structurally valid documents used only
to prove the pipeline runs end to end on every supported format.

    python docs/make_test_files.py [output_dir]
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path


def make_html(path: Path) -> None:
    path.write_text(
        "<html><head><title>Sample</title></head><body>"
        "<h1>Quarterly report</h1>"
        "<p>Please review the attached summary.</p>"
        "<a href='https://example.com/report'>Report</a>"
        "<a href='/internal/page'>Internal</a>"
        "<form action='/submit'><input name='q'></form>"
        "<script>var total = 1 + 2;</script>"
        "</body></html>",
        encoding="utf-8",
    )


def make_docx(path: Path) -> None:
    """Minimal OOXML word package (no python-docx dependency)."""

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd'
            '.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            "</Types>",
        )
        archive.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/'
            'officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            "</Relationships>",
        )
        archive.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/'
            'wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>'
            "Quarterly report attached for review."
            "</w:t></w:r></w:p></w:body></w:document>",
        )


def make_xlsx(path: Path) -> None:
    """Minimal OOXML spreadsheet package."""

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd'
            '.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            "</Types>",
        )
        archive.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/'
            'officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>",
        )
        archive.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/>'
            "</sheets></workbook>",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetData><row r="1">'
            '<c r="A1" t="n"><v>1250</v></c>'
            '<c r="B1" t="n"><v>84</v></c>'
            '<c r="C1"><f>A1*B1</f><v>105000</v></c>'
            "</row></sheetData></worksheet>",
        )


def make_pdf(path: Path) -> bool:
    """Requires pymupdf. Returns False if unavailable."""

    try:
        import pymupdf
    except ImportError:
        return False

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 96), "Quarterly report attached for review.")
    page.insert_text((72, 120), "Totals: 1250 units, 84 accounts.")
    document.set_metadata({"title": "Quarterly Report"})
    document.save(str(path))
    document.close()

    return True


def main() -> None:

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        Path(__file__).resolve().parents[1] / "docs" / "sample_files"
    )

    target.mkdir(parents=True, exist_ok=True)

    make_html(target / "sample.html")
    make_docx(target / "sample.docx")
    make_xlsx(target / "sample.xlsx")

    made_pdf = make_pdf(target / "sample.pdf")

    print(f"Sample files written to {target}")

    for item in sorted(target.iterdir()):
        print(f"  {item.name:16s} {item.stat().st_size:7d} B")

    if not made_pdf:
        print("  sample.pdf       SKIPPED (pymupdf not installed)")


if __name__ == "__main__":
    main()
