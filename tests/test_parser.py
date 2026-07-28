from pathlib import Path
import pytest
from src.ingestion.parser import DocumentParser, UnsupportedFormatError


@pytest.fixture
def tmp_txt_file(tmp_path):
    file_path = tmp_path / "sample_doc.txt"
    file_path.write_text("This is a sample document for testing the research agent parser.", encoding="utf-8")
    return file_path


@pytest.fixture
def tmp_empty_file(tmp_path):
    file_path = tmp_path / "empty_doc.txt"
    file_path.write_text("", encoding="utf-8")
    return file_path


def test_parse_txt_file(tmp_txt_file):
    result = DocumentParser.parse_file(tmp_txt_file)
    assert result.file_name == "sample_doc.txt"
    assert result.file_type == "txt"
    assert len(result.pages) == 1
    assert result.pages[0].page_number == 1
    assert "sample document" in result.pages[0].text_content


def test_parse_unsupported_format(tmp_path):
    invalid_file = tmp_path / "test.xyz"
    invalid_file.write_text("data", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError):
        DocumentParser.parse_file(invalid_file)


def test_parse_empty_file(tmp_empty_file):
    with pytest.raises(ValueError, match="is empty"):
        DocumentParser.parse_file(tmp_empty_file)


def test_parse_nonexistent_file():
    with pytest.raises(FileNotFoundError):
        DocumentParser.parse_file(Path("non_existent_file.pdf"))
