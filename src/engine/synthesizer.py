import json
from typing import List, Optional

from google import genai
from google.genai import types

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from src.config import get_settings
from src.engine.prompts import SYSTEM_PROMPT, build_gemini_prompt
from src.schemas.chunk import TextChunk
from src.schemas.citation import ResearchAnswer
from src.utils.logger import logger


class GeminiSynthesizer:
    """Executes research answer synthesis queries against the Google Gemini API."""

    def __init__(self, api_key: Optional[str] = None, model_name: str = "gemini-2.5-flash"):
        settings = get_settings()
        self.api_key = api_key or settings.gemini_api_key
        self.model_name = model_name
        self._client: Optional[genai.Client] = None

    @property
    def client(self) -> genai.Client:
        """Lazy initialization of Gemini client."""
        if self._client is None:
            if not self.api_key:
                raise ValueError("GEMINI_API_KEY is not configured.")
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def _call_gemini_api(self, user_prompt: str, config: types.GenerateContentConfig):
        """Invokes Gemini API with automatic exponential backoff retries."""
        return self.client.models.generate_content(
            model=self.model_name,
            contents=user_prompt,
            config=config,
        )

    def generate_answer(self, query: str, contexts: List[TextChunk]) -> ResearchAnswer:
        """Queries Google Gemini API with formatted context and returns structured ResearchAnswer."""
        if not contexts:
            return ResearchAnswer(
                summary_answer="The provided sources do not contain sufficient evidence to answer this question.",
                claims=[],
                has_sufficient_evidence=False,
            )

        user_prompt = build_gemini_prompt(query, contexts)

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.1,
        )

        try:
            logger.info(f"Invoking Gemini API ({self.model_name}) for query: '{query}'...")
            response = self._call_gemini_api(user_prompt, config)
            raw_text = response.text
            
            # Clean possible markdown block backticks if present
            cleaned_text = raw_text.strip()
            if cleaned_text.startswith("```json"):
                cleaned_text = cleaned_text[7:]
            if cleaned_text.startswith("```"):
                cleaned_text = cleaned_text[3:]
            if cleaned_text.endswith("```"):
                cleaned_text = cleaned_text[:-3]

            data = json.loads(cleaned_text.strip())
            parsed_answer = ResearchAnswer.model_validate(data)
            logger.info(f"Gemini API returned valid structured response with {len(parsed_answer.claims)} claims.")
            return parsed_answer

        except Exception as e:
            logger.error(f"Error executing Gemini API synthesis: {str(e)}")
            return ResearchAnswer(
                summary_answer="An error occurred while synthesizing the answer from context passages.",
                claims=[],
                has_sufficient_evidence=False,
            )
