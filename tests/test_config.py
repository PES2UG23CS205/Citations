import pytest
from src.config import Settings, get_settings
from src.utils.logger import setup_logger


def test_default_settings():
    settings = Settings(gemini_api_key="test_key")
    assert settings.embedding_model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.chroma_collection_name == "research_corpus"
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 100
    assert settings.top_k_vector == 25
    assert settings.top_k_rerank == 5
    assert settings.rerank_threshold == 0.35


def test_missing_api_key_validation():
    settings = Settings(gemini_api_key="")
    with pytest.raises(ValueError, match="GEMINI_API_KEY environment variable is required"):
        settings.validate_keys()


def test_logger_creation():
    logger = setup_logger("test_logger")
    assert logger.name == "test_logger"
    assert len(logger.handlers) >= 1
