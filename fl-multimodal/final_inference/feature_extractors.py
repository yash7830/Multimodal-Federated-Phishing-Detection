"""
CIC-Trap4Phish
Direct-file feature extraction layer.

Supported formats:
    PDF
    HTML / HTM
    DOCX
    XLSX

IMPORTANT
---------
These extractors reproduce the FEATURE SCHEMA expected by the trained
MFL model. The original CIC-Trap4Phish raw-file extraction scripts
are not present in the project, so these are deployment-side
implementations of the required feature schema rather than claims
of exact reproduction of the dataset authors' original extractor.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np


# ============================================================
# EXACT MODEL FEATURE ORDER
# ============================================================

FEATURES = {
    "PDF": [
        "text_length",
        "total_filters",
        "title_chars",
        "file_size",
        "object_count",
        "stream_count",
        "endstream_count",
        "metadata_size",
        "valid_pdf_header",
        "entropy_of_streams",
    ],

    "HTML": [
        "url_punct_char_count",
        "tag_count",
        "whitespace_ratio",
        "entropy",
        "form_count",
        "embedded_js_count",
        "html_whitespace_ratio",
        "script_entropy",
        "min_link_length",
        "external_link_count",
        "total_script_characters",
        "internal_link_count",
        "url_digit_count",
    ],

    "Word": [
        "ole_object_count",
        "ole_object_type_count",
        "macro_present",
        "dde_present",
        "vba_keywords_count",
        "entropy",
        "struct_ContentType",
        "struct_PartName",
        "file_size",
        "struct_pos",
    ],

    "Excel": [
        "entropy_of_text",
        "macro_chr_count",
        "macro_vocab_size",
        "macro_arithmetic_operator_count",
        "macro_token_count",
        "macro_max_line_length",
        "remote_template_present",
        "numeric_cell_count",
        "string_cell_count",
        "avg_cell_length",
    ],
}


# ============================================================
# FILE EXTENSION MAPPING
# ============================================================

EXTENSIONS = {
    ".pdf": "PDF",
    ".html": "HTML",
    ".htm": "HTML",
    ".docx": "Word",
    ".xlsx": "Excel",
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def detect_modality(
    file_path: Path,
) -> str:
    """
    Detect modality from file extension.
    """

    extension = (
        file_path
        .suffix
        .lower()
    )

    if extension not in EXTENSIONS:

        raise ValueError(
            f"Unsupported file extension: "
            f"{extension}. "
            f"Supported formats: "
            f"PDF, HTML, DOCX, XLSX."
        )

    return EXTENSIONS[
        extension
    ]


def byte_entropy(
    data: bytes,
) -> float:
    """
    Shannon entropy of raw bytes.
    """

    if not data:
        return 0.0

    values = np.frombuffer(
        data,
        dtype=np.uint8,
    )

    counts = np.bincount(
        values,
        minlength=256,
    )

    probabilities = (
        counts[counts > 0]
        / len(values)
    )

    return float(
        -np.sum(
            probabilities
            * np.log2(
                probabilities
            )
        )
    )


def text_entropy(
    text: str,
) -> float:
    """
    Entropy of UTF-8 encoded text.
    """

    if not text:
        return 0.0

    return byte_entropy(
        text.encode(
            "utf-8",
            errors="ignore",
        )
    )


def validate_feature_dictionary(
    modality: str,
    feature_dict: Dict[str, float],
) -> np.ndarray:
    """
    Validate feature completeness and return the feature vector
    in exactly the order expected by the model.
    """

    if modality not in FEATURES:

        raise ValueError(
            f"Unknown modality: {modality}"
        )

    feature_names = FEATURES[
        modality
    ]

    missing = [
        name
        for name in feature_names
        if name not in feature_dict
    ]

    if missing:

        raise RuntimeError(
            f"{modality} extractor is missing "
            f"features: {missing}"
        )

    values = np.asarray(
        [
            feature_dict[name]
            for name in feature_names
        ],
        dtype=np.float32,
    )

    if not np.all(
        np.isfinite(values)
    ):

        raise RuntimeError(
            f"{modality} feature vector contains "
            "NaN or infinite values."
        )

    return values


# ============================================================
# PDF
# ============================================================

def extract_pdf_features(
    file_path: Path,
) -> Dict[str, float]:
    """
    Extract the 10 PDF features used by the model.
    """

    if not file_path.exists():

        raise FileNotFoundError(
            file_path
        )

    data = file_path.read_bytes()

    # --------------------------------------------------------
    # PDF text
    # --------------------------------------------------------

    text = ""

    try:

        import pymupdf

        document = pymupdf.open(
            str(file_path)
        )

        pages = []

        for page in document:

            pages.append(
                page.get_text()
            )

        text = "\n".join(
            pages
        )

        document.close()

    except Exception as exc:

        print(
            "[WARNING] PDF text extraction failed: "
            f"{exc}"
        )

    # --------------------------------------------------------
    # PDF structural patterns
    # --------------------------------------------------------

    lower = data.lower()

    object_count = len(
        re.findall(
            rb"\b\d+\s+\d+\s+obj\b",
            data,
        )
    )

    stream_count = len(
        re.findall(
            rb"\bstream\b",
            lower,
        )
    )

    endstream_count = len(
        re.findall(
            rb"\bendstream\b",
            lower,
        )
    )

    total_filters = len(
        re.findall(
            rb"/Filter\b",
            data,
        )
    )

    # --------------------------------------------------------
    # PDF title metadata
    # --------------------------------------------------------

    title_match = re.search(
        rb"/Title\s*\((.*?)\)",
        data,
        flags=re.DOTALL,
    )

    title_chars = (
        len(
            title_match.group(1)
        )
        if title_match
        else 0
    )

    # --------------------------------------------------------
    # Metadata presence proxy
    # --------------------------------------------------------

    metadata_size = (
        len(data)
        if b"/Metadata" in data
        else 0
    )

    return {
        "text_length":
            float(
                len(text)
            ),

        "total_filters":
            float(
                total_filters
            ),

        "title_chars":
            float(
                title_chars
            ),

        "file_size":
            float(
                len(data)
            ),

        "object_count":
            float(
                object_count
            ),

        "stream_count":
            float(
                stream_count
            ),

        "endstream_count":
            float(
                endstream_count
            ),

        "metadata_size":
            float(
                metadata_size
            ),

        "valid_pdf_header":
            float(
                data.startswith(
                    b"%PDF-"
                )
            ),

        "entropy_of_streams":
            float(
                byte_entropy(data)
            ),
    }


# ============================================================
# HTML
# ============================================================

def extract_urls(
    soup,
) -> List[str]:
    """
    Extract URL-like values from common HTML attributes.
    """

    urls: List[str] = []

    for tag in soup.find_all(True):

        for attribute in (
            "href",
            "src",
            "action",
            "url",
        ):

            value = tag.get(
                attribute
            )

            if value:

                urls.append(
                    str(value)
                )

    return urls


def is_external_url(
    url: str,
) -> bool:
    """
    Identify absolute/external URLs.
    """

    return bool(
        re.match(
            r"^[a-zA-Z][a-zA-Z0-9+.-]*://",
            url,
        )
    )


def extract_html_features(
    file_path: Path,
) -> Dict[str, float]:
    """
    Extract the 13 HTML features used by the model.
    """

    if not file_path.exists():

        raise FileNotFoundError(
            file_path
        )

    from bs4 import BeautifulSoup

    raw = file_path.read_text(
        encoding="utf-8",
        errors="ignore",
    )

    soup = BeautifulSoup(
        raw,
        "html.parser",
    )

    # --------------------------------------------------------
    # URLs
    # --------------------------------------------------------

    urls = extract_urls(
        soup
    )

    url_lengths = [
        len(url)
        for url in urls
        if url
    ]

    url_punct_char_count = sum(
        sum(
            not character.isalnum()
            for character in url
        )
        for url in urls
    )

    url_digit_count = sum(
        sum(
            character.isdigit()
            for character in url
        )
        for url in urls
    )

    # --------------------------------------------------------
    # Link types
    # --------------------------------------------------------

    internal_link_count = 0
    external_link_count = 0

    for url in urls:

        if is_external_url(url):

            external_link_count += 1

        else:

            internal_link_count += 1

    # --------------------------------------------------------
    # Scripts
    # --------------------------------------------------------

    scripts = soup.find_all(
        "script"
    )

    script_texts = [
        script.get_text(
            " ",
            strip=False,
        )
        for script in scripts
    ]

    total_script_characters = sum(
        len(text)
        for text in script_texts
    )

    embedded_js_count = sum(
        1
        for script in scripts
        if script.get("src") is None
    )

    script_entropy = text_entropy(
        "\n".join(
            script_texts
        )
    )

    # --------------------------------------------------------
    # Whitespace
    # --------------------------------------------------------

    total_characters = max(
        len(raw),
        1,
    )

    whitespace_count = sum(
        character.isspace()
        for character in raw
    )

    whitespace_ratio = (
        whitespace_count
        / total_characters
    )

    # --------------------------------------------------------
    # Links
    # --------------------------------------------------------

    min_link_length = (
        min(url_lengths)
        if url_lengths
        else 0
    )

    return {
        "url_punct_char_count":
            float(
                url_punct_char_count
            ),

        "tag_count":
            float(
                len(
                    soup.find_all(True)
                )
            ),

        "whitespace_ratio":
            float(
                whitespace_ratio
            ),

        "entropy":
            float(
                text_entropy(raw)
            ),

        "form_count":
            float(
                len(
                    soup.find_all(
                        "form"
                    )
                )
            ),

        "embedded_js_count":
            float(
                embedded_js_count
            ),

        "html_whitespace_ratio":
            float(
                whitespace_ratio
            ),

        "script_entropy":
            float(
                script_entropy
            ),

        "min_link_length":
            float(
                min_link_length
            ),

        "external_link_count":
            float(
                external_link_count
            ),

        "total_script_characters":
            float(
                total_script_characters
            ),

        "internal_link_count":
            float(
                internal_link_count
            ),

        "url_digit_count":
            float(
                url_digit_count
            ),
    }


# ============================================================
# OOXML HELPERS
# ============================================================

def read_zip_text(
    archive: zipfile.ZipFile,
    names: List[str],
) -> str:
    """
    Safely read multiple ZIP members as text.
    """

    chunks: List[str] = []

    for name in names:

        try:

            chunks.append(
                archive.read(
                    name
                ).decode(
                    "utf-8",
                    errors="ignore",
                )
            )

        except (
            KeyError,
            RuntimeError,
            zipfile.BadZipFile,
        ):

            continue

    return "\n".join(
        chunks
    )


# ============================================================
# WORD / DOCX
# ============================================================

def extract_word_features(
    file_path: Path,
) -> Dict[str, float]:
    """
    Extract the 10 Word features used by the model.
    """

    if not file_path.exists():

        raise FileNotFoundError(
            file_path
        )

    file_size = (
        file_path.stat()
        .st_size
    )

    try:

        with zipfile.ZipFile(
            file_path,
            "r",
        ) as archive:

            names = archive.namelist()

            xml_names = [
                name
                for name in names
                if name.endswith(
                    ".xml"
                )
            ]

            all_xml = read_zip_text(
                archive,
                xml_names,
            )

            document_xml = read_zip_text(
                archive,
                [
                    "word/document.xml"
                ],
            )

            content_types = (
                read_zip_text(
                    archive,
                    [
                        "[Content_Types].xml"
                    ],
                )
            )

    except zipfile.BadZipFile as exc:

        raise ValueError(
            f"Invalid DOCX file: {file_path}"
        ) from exc

    # --------------------------------------------------------
    # Embedded OLE objects
    # --------------------------------------------------------

    ole_files = [
        name
        for name in names
        if "embeddings/"
        in name.lower()
    ]

    ole_object_count = len(
        ole_files
    )

    ole_types = {
        Path(name).suffix.lower()
        for name in ole_files
        if Path(name).suffix
    }

    # --------------------------------------------------------
    # Macro presence
    # --------------------------------------------------------

    macro_present = any(
        name.lower().endswith(
            "vbaproject.bin"
        )
        for name in names
    )

    # --------------------------------------------------------
    # Suspicious/VBA keyword count
    # --------------------------------------------------------

    lower_xml = (
        all_xml.lower()
    )

    keywords = [
        "autoopen",
        "document_open",
        "autoexec",
        "shell",
        "createobject",
        "wscript",
        "powershell",
        "cmd",
        "execute",
        "macros",
    ]

    vba_keywords_count = sum(
        lower_xml.count(
            keyword
        )
        for keyword in keywords
    )

    # --------------------------------------------------------
    # DDE
    # --------------------------------------------------------

    dde_present = (
        "dde"
        in lower_xml
    )

    # --------------------------------------------------------
    # Structural information
    # --------------------------------------------------------

    word_parts = [
        name
        for name in names
        if name.startswith(
            "word/"
        )
    ]

    struct_part_name = len(
        word_parts
    )

    struct_pos = sum(
        index
        for index, name
        in enumerate(names)
        if name.startswith(
            "word/"
        )
    )

    return {
        "ole_object_count":
            float(
                ole_object_count
            ),

        "ole_object_type_count":
            float(
                len(ole_types)
            ),

        "macro_present":
            float(
                macro_present
            ),

        "dde_present":
            float(
                dde_present
            ),

        "vba_keywords_count":
            float(
                vba_keywords_count
            ),

        "entropy":
            float(
                text_entropy(
                    document_xml
                    + all_xml
                )
            ),

        "struct_ContentType":
            float(
                len(
                    content_types
                )
            ),

        "struct_PartName":
            float(
                struct_part_name
            ),

        "file_size":
            float(
                file_size
            ),

        "struct_pos":
            float(
                struct_pos
            ),
    }


# ============================================================
# EXCEL / XLSX
# ============================================================

def extract_excel_features(
    file_path: Path,
) -> Dict[str, float]:
    """
    Extract the 10 Excel features used by the model.
    """

    if not file_path.exists():

        raise FileNotFoundError(
            file_path
        )

    try:

        with zipfile.ZipFile(
            file_path,
            "r",
        ) as archive:

            names = archive.namelist()

            xml_names = [
                name
                for name in names
                if name.endswith(
                    ".xml"
                )
            ]

            xml_text = read_zip_text(
                archive,
                xml_names,
            )

            worksheet_names = [
                name
                for name in names
                if name.startswith(
                    "xl/worksheets/"
                )
                and name.endswith(
                    ".xml"
                )
            ]

            # ------------------------------------------------
            # Macro presence
            # ------------------------------------------------

            macro_present = any(
                name.lower().endswith(
                    "vbaproject.bin"
                )
                for name in names
            )

            # ------------------------------------------------
            # Cell statistics
            # ------------------------------------------------

            numeric_cell_count = 0

            string_cell_count = 0

            cell_lengths: List[int] = []

            for worksheet in (
                worksheet_names
            ):

                try:

                    text = (
                        archive.read(
                            worksheet
                        )
                        .decode(
                            "utf-8",
                            errors="ignore",
                        )
                    )

                except Exception:

                    continue

                numeric_cell_count += len(
                    re.findall(
                        r'<c[^>]*t="n"',
                        text,
                    )
                )

                string_cell_count += len(
                    re.findall(
                        r'<c[^>]*t="s"',
                        text,
                    )
                )

                values = re.findall(
                    r"<v>(.*?)</v>",
                    text,
                    flags=re.DOTALL,
                )

                cell_lengths.extend(
                    len(value)
                    for value in values
                )

    except zipfile.BadZipFile as exc:

        raise ValueError(
            f"Invalid XLSX file: {file_path}"
        ) from exc

    lower_xml = (
        xml_text.lower()
    )

    # --------------------------------------------------------
    # Tokenisation
    # --------------------------------------------------------

    tokens = re.findall(
        r"[A-Za-z_][A-Za-z0-9_]*",
        xml_text,
    )

    operators = re.findall(
        r"[+\-*/%^=<>]",
        xml_text,
    )

    vocabulary = {
        token.lower()
        for token in tokens
    }

    lines = (
        xml_text.splitlines()
    )

    max_line_length = max(
        (
            len(line)
            for line in lines
        ),
        default=0,
    )

    # --------------------------------------------------------
    # Macro-related values
    # --------------------------------------------------------

    macro_chr_count = (
        len(xml_text)
        if macro_present
        else 0
    )

    macro_vocab_size = (
        len(vocabulary)
        if macro_present
        else 0
    )

    macro_arithmetic_operator_count = (
        len(operators)
        if macro_present
        else 0
    )

    macro_token_count = (
        len(tokens)
        if macro_present
        else 0
    )

    macro_max_line_length = (
        max_line_length
        if macro_present
        else 0
    )

    # --------------------------------------------------------
    # External / remote template indicators
    # --------------------------------------------------------

    remote_template_present = (
        (
            "templatelink"
            in lower_xml
        )
        or (
            "external"
            in lower_xml
        )
    )

    return {
        "entropy_of_text":
            float(
                text_entropy(
                    xml_text
                )
            ),

        "macro_chr_count":
            float(
                macro_chr_count
            ),

        "macro_vocab_size":
            float(
                macro_vocab_size
            ),

        "macro_arithmetic_operator_count":
            float(
                macro_arithmetic_operator_count
            ),

        "macro_token_count":
            float(
                macro_token_count
            ),

        "macro_max_line_length":
            float(
                macro_max_line_length
            ),

        "remote_template_present":
            float(
                remote_template_present
            ),

        "numeric_cell_count":
            float(
                numeric_cell_count
            ),

        "string_cell_count":
            float(
                string_cell_count
            ),

        "avg_cell_length":
            float(
                np.mean(
                    cell_lengths
                )
                if cell_lengths
                else 0.0
            ),
    }


# ============================================================
# UNIFIED EXTRACTOR
# ============================================================

def extract_feature_dictionary(
    file_path: Path,
) -> tuple[str, Dict[str, float]]:
    """
    Detect file modality and return its feature dictionary.
    """

    file_path = Path(
        file_path
    ).expanduser().resolve()

    if not file_path.exists():

        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    modality = detect_modality(
        file_path
    )

    if modality == "PDF":

        feature_dict = (
            extract_pdf_features(
                file_path
            )
        )

    elif modality == "HTML":

        feature_dict = (
            extract_html_features(
                file_path
            )
        )

    elif modality == "Word":

        feature_dict = (
            extract_word_features(
                file_path
            )
        )

    elif modality == "Excel":

        feature_dict = (
            extract_excel_features(
                file_path
            )
        )

    else:

        raise RuntimeError(
            f"No extractor implemented for "
            f"{modality}"
        )

    validate_feature_dictionary(
        modality,
        feature_dict,
    )

    return (
        modality,
        feature_dict,
    )


def extract_feature_vector(
    file_path: Path,
) -> tuple[str, np.ndarray]:
    """
    Detect modality and return the ordered feature vector
    expected by the MFL model.
    """

    modality, feature_dict = (
        extract_feature_dictionary(
            file_path
        )
    )

    vector = (
        validate_feature_dictionary(
            modality,
            feature_dict,
        )
    )

    return (
        modality,
        vector,
    )


# ============================================================
# COMMAND-LINE TEST
# ============================================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Extract CIC-Trap4Phish model features "
            "directly from a PDF, HTML, DOCX, or XLSX file."
        )
    )

    parser.add_argument(
        "file",
        type=str,
    )

    args = parser.parse_args()

    file_path = (
        Path(
            args.file
        )
        .expanduser()
        .resolve()
    )

    modality, feature_dict = (
        extract_feature_dictionary(
            file_path
        )
    )

    vector = (
        validate_feature_dictionary(
            modality,
            feature_dict,
        )
    )

    print()
    print("=" * 80)
    print(
        "CIC-Trap4Phish FEATURE EXTRACTION"
    )
    print("=" * 80)

    print(
        f"File     : {file_path}"
    )

    print(
        f"Modality : {modality}"
    )

    print(
        f"Features : {len(vector)}"
    )

    print(
        "-" * 80
    )

    for name, value in zip(
        FEATURES[modality],
        vector,
    ):

        print(
            f"{name:<40} {float(value):.6f}"
        )

    print("=" * 80)
