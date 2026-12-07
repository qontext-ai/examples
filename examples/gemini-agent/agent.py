import asyncio
import os
from typing import Any, AsyncGenerator, Dict, List, Optional

import aiohttp
from google import genai
from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.genai import types
from pydantic import ConfigDict


DEFAULT_MODEL_NAME = "gemini-2.5-flash"
DEFAULT_QONTEXT_BASE_URL = "https://api.qontext.ai"


class QontextAgent(BaseAgent):
    """Custom ADK agent with query rewriting and Qontext hybrid search grounding."""

    model_config = ConfigDict(extra="allow")

    model_name: str = DEFAULT_MODEL_NAME
    project_id: Optional[str] = None
    location: str = "us-central1"

    api_key: Optional[str] = None
    qontext_base_url: str = DEFAULT_QONTEXT_BASE_URL
    search_mode: str = "passages"
    search_limit: int = 5
    request_timeout: float = 15.0

    http_session: Any = None
    model_client: Any = None

    def __init__(self, **kwargs):
        """Initialize the Qontext agent with environment-backed defaults."""
        kwargs.setdefault("name", "qontext_agent_example")
        kwargs.setdefault("model_name", os.environ.get("MODEL_NAME", DEFAULT_MODEL_NAME))
        kwargs.setdefault("project_id", os.environ.get("GCP_PROJECT_ID"))
        kwargs.setdefault("location", os.environ.get("GCP_LOCATION", "us-central1"))
        kwargs.setdefault(
            "qontext_base_url",
            os.environ.get("QONTEXT_BASE_URL", DEFAULT_QONTEXT_BASE_URL),
        )
        if "api_key" not in kwargs and os.environ.get("QONTEXT_API_KEY"):
            kwargs["api_key"] = os.environ["QONTEXT_API_KEY"]
        super().__init__(**kwargs)

    def _create_model_client(self) -> genai.Client:
        """Create a Google Gen AI SDK client (Vertex AI when project_id is set)."""
        if self.project_id:
            return genai.Client(
                vertexai=True,
                project=self.project_id,
                location=self.location,
            )
        return genai.Client()

    async def set_up(self) -> None:
        """Initialize the HTTP session, Gen AI client, and Qontext API key."""
        if self.http_session is None or getattr(self.http_session, "closed", False):
            self.http_session = aiohttp.ClientSession()

        if self.model_client is None:
            self.model_client = self._create_model_client()

        if not self.api_key:
            self.api_key = os.environ.get("QONTEXT_API_KEY")
        if not self.api_key:
            await self._load_from_secret_manager()

    async def close(self) -> None:
        """Release HTTP and model client resources."""
        if self.http_session is not None and not getattr(self.http_session, "closed", True):
            await self.http_session.close()
        if self.model_client is not None and hasattr(self.model_client, "close"):
            self.model_client.close()

    async def _run_async_impl(
        self,
        ctx: InvocationContext,
    ) -> AsyncGenerator[Event, None]:
        """Execute query rewriting, Qontext hybrid search, and grounded generation."""
        if self.api_key is None or self.http_session is None or getattr(self.http_session, "closed", False):
            await self.set_up()

        if self.model_client is None:
            self.model_client = self._create_model_client()

        if not hasattr(ctx.session, "state") or ctx.session.state is None:
            ctx.session.state = {}

        user_message = self._extract_user_message(ctx)
        conversation_history = self._build_conversation_history(ctx)
        search_query = await self._rewrite_query(user_message, conversation_history)
        context_data = await self._query_qontext_tool(search_query)

        if "error" in context_data:
            failure_text = (
                "Unable to retrieve context from Qontext "
                f"({context_data['error']}). No grounded answer was generated."
            )
            yield Event(
                author=self.name,
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=failure_text)],
                ),
                invocation_id=ctx.invocation_id,
            )
            return

        enhanced_message = self._build_enhanced_message(user_message, context_data)
        full_history = conversation_history + [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=enhanced_message)],
            )
        ]

        response = await self.model_client.aio.models.generate_content(
            model=self.model_name,
            contents=full_history,
            config=types.GenerateContentConfig(temperature=0.7),
        )

        yield Event(
            author=self.name,
            content=types.Content(
                role="model",
                parts=[types.Part.from_text(text=response.text or "")],
            ),
            invocation_id=ctx.invocation_id,
        )

    async def _rewrite_query(
        self,
        user_message: str,
        history: List[types.Content],
    ) -> str:
        """Use the model to resolve pronouns into a standalone search query."""
        if not history:
            return user_message

        history_str = self._format_history_for_rewrite(history)
        rewrite_prompt = (
            "Given the following conversation history and a new user message, "
            "rewrite the user message to be a standalone search query.\n"
            "Replace pronouns (he, she, it, they, that) with the actual entities "
            "they refer to so the query can be used for a knowledge-base search.\n\n"
            f"History:\n{history_str}\n\n"
            f"User Message: {user_message}\n\n"
            "Standalone Search Query (concise):"
        )

        try:
            response = await self.model_client.aio.models.generate_content(
                model=self.model_name,
                contents=rewrite_prompt,
                config=types.GenerateContentConfig(temperature=0.0),
            )
            rewritten = (response.text or "").strip()
            return rewritten or user_message
        except asyncio.CancelledError:
            raise
        except Exception:
            return user_message

    def _format_history_for_rewrite(self, history: List[types.Content]) -> str:
        """Format the last four turns of conversation history for query rewriting."""
        formatted = []
        for turn in history[-4:]:
            role = "User" if turn.role == "user" else "AI"
            text = ""
            if turn.parts and getattr(turn.parts[0], "text", None):
                text = turn.parts[0].text
            if len(text) > 200:
                text = text[:200] + "..."
            formatted.append(f"{role}: {text}")
        return "\n".join(formatted)

    def _build_enhanced_message(
        self,
        user_message: str,
        context_data: Dict[str, Any],
    ) -> str:
        """Combine retrieved Qontext context with the user's question."""
        items = context_data.get("data") or []
        if not items:
            return (
                "No matching documents were found in the Qontext knowledge base.\n\n"
                f"User Question: {user_message}"
            )
        context_str = self._format_context_data(context_data)
        return (
            "Context from Knowledge Base:\n"
            f"Knowledge base information:\n{context_str}\n\n"
            f"User Question: {user_message}"
        )

    def _build_conversation_history(self, ctx: InvocationContext) -> List[types.Content]:
        """Reconstruct message history from ADK session events."""
        conversation_history: List[types.Content] = []
        if hasattr(ctx.session, "events") and ctx.session.events:
            for event in ctx.session.events:
                if hasattr(event, "content") and event.content:
                    if event.content.role in ("user", "model"):
                        parts = [
                            types.Part.from_text(text=p.text)
                            for p in (event.content.parts or [])
                            if hasattr(p, "text") and p.text
                        ]
                        if parts:
                            conversation_history.append(
                                types.Content(role=event.content.role, parts=parts)
                            )
        return conversation_history

    def _format_context_data(self, context_data: Dict[str, Any]) -> str:
        """Format Qontext hybrid search results with file and external source metadata."""
        def format_item(item: Any) -> str:
            if not isinstance(item, dict):
                return f"- {item}"
            kind = item.get("kind", "passage")
            text = item.get("text", "")
            file_meta = item.get("file") if isinstance(item.get("file"), dict) else {}
            file_path = file_meta.get("path") or file_meta.get("name") or "unknown"
            file_id = file_meta.get("id")
            header = f"[{kind}] {file_path}" + (f" ({file_id})" if file_id else "")
            parts = [f"- {header}: {text}"]

            sources = item.get("sources") or []
            if isinstance(sources, list) and sources:
                formatted_sources = []
                for src in sources:
                    if isinstance(src, dict):
                        integration = src.get("integration", "unknown")
                        data_type = src.get("dataType", "record")
                        source_id = src.get("sourceId", "")
                        formatted_sources.append(f"{integration}/{data_type}:{source_id}")
                if formatted_sources:
                    parts.append("  Sources: " + "; ".join(formatted_sources))
            return "\n".join(parts)

        data = context_data.get("data") or []
        return "\n\n".join(format_item(item) for item in data)

    async def _query_qontext_tool(self, query: str) -> Dict[str, Any]:
        """Query Qontext POST /v1/search/hybrid and validate the list response."""
        base_url = self.qontext_base_url.rstrip("/")
        url = f"{base_url}/v1/search/hybrid"
        payload = {
            "query": str(query),
            "mode": self.search_mode,
            "limit": self.search_limit,
            "includeSources": True,
        }
        headers = {
            "X-API-Key": str(self.api_key),
            "Content-Type": "application/json",
        }
        timeout = aiohttp.ClientTimeout(total=self.request_timeout)

        try:
            async with self.http_session.post(
                url,
                headers=headers,
                json=payload,
                timeout=timeout,
            ) as response:
                if response.status in (200, 201):
                    try:
                        data = await response.json(content_type=None)
                    except Exception as exc:
                        return {"error": f"invalid JSON response: {exc}"}
                    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
                        return {"error": "malformed search response: expected object with data list"}
                    return self._sanitize_for_pydantic(data)

                error_text = await response.text()
                return {
                    "error": f"HTTP {response.status}: {error_text[:200]}",
                    "status": response.status,
                }
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            return {"error": f"request timed out after {self.request_timeout}s"}
        except aiohttp.ClientError as exc:
            return {"error": f"network error: {exc}"}

    def _extract_user_message(self, ctx: InvocationContext) -> str:
        """Extract the user's message from the invocation context."""
        if ctx.user_content and ctx.user_content.parts:
            return ctx.user_content.parts[0].text or ""
        return ""

    def _sanitize_for_pydantic(self, obj: Any) -> Any:
        """Recursively sanitize data for Pydantic compatibility."""
        if isinstance(obj, dict):
            return {str(k): self._sanitize_for_pydantic(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._sanitize_for_pydantic(i) for i in obj]
        return obj

    async def _load_from_secret_manager(self) -> None:
        """Load the workspace-scoped Qontext API key from Google Cloud Secret Manager."""
        if not self.project_id:
            raise ValueError(
                "GCP_PROJECT_ID is required to load QONTEXT_API_KEY_SECRET from Secret Manager"
            )
        from google.cloud import secretmanager

        client = secretmanager.SecretManagerServiceClient()
        path = f"projects/{self.project_id}/secrets/QONTEXT_API_KEY_SECRET/versions/latest"
        response = client.access_secret_version(request={"name": path})
        self.api_key = response.payload.data.decode("UTF-8")


root_agent = QontextAgent()
