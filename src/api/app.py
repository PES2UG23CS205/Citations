import sys
import os

# Ensure root workspace is in Python path for module resolution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api.routes import router
from src.config import get_settings
from src.utils.logger import logger


def create_app() -> FastAPI:
    """FastAPI application factory."""
    settings = get_settings()
    
    app = FastAPI(
        title="AI Research Agent API",
        description="Production-grade RAG AI Research Agent with Sentence-Level Deterministic Citations.",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Enable CORS for Streamlit / Frontend access
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    logger.info("FastAPI application initialized successfully.")
    return app


app = create_app()
