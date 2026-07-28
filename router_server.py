import asyncio
import json
import os
import time
from typing import Any, Dict, List, Optional


def load_dotenv(env_path: str = ".env") -> None:
    if not os.path.isfile(env_path):
        return

    with open(env_path, "r", encoding="utf-8") as env_file:
        for line in env_file:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            if "=" not in stripped:
                continue

            key, value = stripped.split("=", 1)
            key = key.strip()
            value = value.strip()

            if value.startswith("\"") and value.endswith("\""):
                value = value[1:-1]
            elif value.startswith("'") and value.endswith("'"):
                value = value[1:-1]

            if key and key not in os.environ:
                os.environ[key] = value


def _safe_list_models() -> List[str]:
    if ollama is None:
        return []

    try:
        models = ollama.list()
        if isinstance(models, dict):
            items = models.get("models", [])
        elif isinstance(models, list):
            items = models
        else:
            return []

        resolved: List[str] = []
        for item in items:
            if isinstance(item, dict):
                name = item.get("name") or item.get("model")
                if isinstance(name, str) and name:
                    resolved.append(name)
            elif isinstance(item, str):
                resolved.append(item)
        return resolved
    except Exception:
        return []

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse, StreamingResponse
    import ollama
except ImportError:  # pragma: no cover - graceful fallback for environments without dependencies
    from typing import Any

    class FastAPI:  # type: ignore[override]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.router = []

        def get(self, *args: Any, **kwargs: Any):
            def decorator(func):
                return func

            return decorator

        def post(self, *args: Any, **kwargs: Any):
            def decorator(func):
                return func

            return decorator

        def add_middleware(self, *args: Any, **kwargs: Any):
            return None

    class HTTPException(Exception):
        def __init__(self, status_code: int, detail: str) -> None:
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

    class Request:  # type: ignore[override]
        pass

    class JSONResponse:  # type: ignore[override]
        def __init__(self, content: Any, status_code: int = 200) -> None:
            self.body = content
            self.status_code = status_code

    class StreamingResponse:  # type: ignore[override]
        def __init__(self, content: Any, media_type: str = "text/plain") -> None:
            self.body = content
            self.media_type = media_type

    ollama = None

load_dotenv()

app = FastAPI(
    title="Local AI Model Router",
    description="Routes prompts to specialized local Ollama models based on intent classification.",
    version="1.0.0",
)

try:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
except Exception:
    pass

MODEL_MAPPING: Dict[str, str] = {
    "Coding": os.getenv("MODEL_CODING", "qwen2.5-coder"),
    "Speech": os.getenv("MODEL_SPEECH", "legraphista/Orpheus"),
    "Screen": os.getenv("MODEL_SCREEN", "llava"),
    "Camera": os.getenv("MODEL_CAMERA", "llava"),
    "General": os.getenv("MODEL_GENERAL", "llama3.1"),
    "Research": os.getenv("MODEL_RESEARCH", "qwen2.5"),
    "Reasoning": os.getenv("MODEL_REASONING", "deepseek-r1"),
    "Documents": os.getenv("MODEL_DOCUMENTS", "qwen2.5"),
    "Creative": os.getenv("MODEL_CREATIVE", "mistral"),
    "Brainstorming": os.getenv("MODEL_BRAINSTORMING", "gemma2"),
}

PRIORITY_FALLBACKS: Dict[str, List[str]] = {
    "Coding": ["qwen2.5-coder", "llama3.1", "qwen2.5"],
    "Speech": ["legraphista/Orpheus", "llama3.1"],
    "Screen": ["llava", "llama3.1"],
    "Camera": ["llava", "llama3.1"],
    "General": ["llama3.1", "qwen2.5", "gemma2"],
    "Research": ["qwen2.5", "llama3.1"],
    "Reasoning": ["deepseek-r1", "qwen2.5", "llama3.1"],
    "Documents": ["qwen2.5", "llama3.1"],
    "Creative": ["mistral", "llama3.1"],
    "Brainstorming": ["gemma2", "llama3.1"],
}

ROUTER_PROMPT = """
You are an intent classification engine. Analyze the user prompt and respond with ONLY a JSON object indicating the primary domain.
Categories: [Coding, Speech, Screen, Camera, General, Research, Reasoning, Documents, Creative, Brainstorming]
JSON Schema: {"intent": "CATEGORY_NAME"}
"""


def get_target_model(intent: str) -> str:
    return MODEL_MAPPING.get(intent, os.getenv("DEFAULT_OLLAMA_MODEL", "llama3.1"))


def get_keep_alive_setting(model_name: str) -> str:
    if "deepseek" in model_name.lower() or "r1" in model_name.lower():
        return "0s"
    return os.getenv("DEFAULT_KEEP_ALIVE", "5m")


def resolve_model_for_request(model_name: str, available_models: List[str], intent: Optional[str] = None) -> str:
    if model_name in available_models:
        return model_name

    if intent:
        for candidate in PRIORITY_FALLBACKS.get(intent, []):
            if candidate in available_models:
                return candidate

    fallback_model = os.getenv("FALLBACK_MODEL", "llama3.1")
    if fallback_model in available_models:
        return fallback_model

    if available_models:
        return available_models[0]
    return model_name


async def get_available_models() -> List[str]:
    return _safe_list_models()


def get_model_status() -> Dict[str, Any]:
    available_models = _safe_list_models()
    required_models = [os.getenv("ROUTER_MODEL", "phi4-mini"), *MODEL_MAPPING.values()]
    required_models = list(dict.fromkeys(required_models))

    missing = [model for model in required_models if model not in available_models]
    return {
        "available_models": available_models,
        "required_models": required_models,
        "missing_models": missing,
        "ready": not missing,
    }


def extract_last_user_message(messages: List[Dict[str, Any]]) -> str:
    if not isinstance(messages, list):
        return ""

    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content", "")
            if isinstance(content, str):
                return content
            return str(content)
    return ""


def normalize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role", "user")
        content = message.get("content", "")
        if isinstance(content, list):
            content = "\n".join([str(item) for item in content])
        elif not isinstance(content, str):
            content = str(content)
        normalized.append({"role": role, "content": content})
    return normalized


async def classify_intent(user_message: str) -> str:
    if not user_message.strip():
        return "General"

    if ollama is None:
        return "General"

    try:
        response = ollama.chat(
            model=os.getenv("ROUTER_MODEL", "phi4-mini"),
            messages=[
                {"role": "system", "content": ROUTER_PROMPT},
                {"role": "user", "content": user_message},
            ],
            options={"temperature": 0.0},
            format="json",
        )
        payload = response.get("message", {}).get("content", "") if isinstance(response, dict) else ""
        parsed = json.loads(payload)
        intent = parsed.get("intent", "General")
        return intent if isinstance(intent, str) else "General"
    except Exception:
        return "General"


def build_sse_chunk(content: str, model_name: str, chunk_id: str, role: Optional[str] = None) -> Dict[str, Any]:
    delta: Dict[str, str] = {}
    if role:
        delta["role"] = role
    if content:
        delta["content"] = content

    return {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_name,
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
    }


@app.get("/health")
async def health() -> Dict[str, Any]:
    status = get_model_status()
    return {
        "status": "ok" if status["ready"] else "degraded",
        "service": "local-ai-router",
        "models": status,
    }


@app.get("/v1/models")
async def list_models() -> Dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {"id": "phi4-mini", "object": "model", "owned_by": "local"},
            {"id": "qwen2.5-coder", "object": "model", "owned_by": "local"},
            {"id": "legraphista/Orpheus", "object": "model", "owned_by": "local"},
            {"id": "llava", "object": "model", "owned_by": "local"},
            {"id": "llama3.1", "object": "model", "owned_by": "local"},
            {"id": "qwen2.5", "object": "model", "owned_by": "local"},
            {"id": "deepseek-r1", "object": "model", "owned_by": "local"},
            {"id": "mistral", "object": "model", "owned_by": "local"},
            {"id": "gemma2", "object": "model", "owned_by": "local"},
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON body") from exc

    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise HTTPException(status_code=400, detail="messages must be a non-empty list")

    normalized_messages = normalize_messages(messages)
    last_user_message = extract_last_user_message(normalized_messages)
    intent = await classify_intent(last_user_message)
    target_model = get_target_model(intent)

    available_models = await get_available_models()
    target_model = resolve_model_for_request(target_model, available_models, intent)

    keep_alive_setting = get_keep_alive_setting(target_model)
    stream = body.get("stream", True)

    if not stream:
        if ollama is None:
            return JSONResponse({"error": "Ollama Python client is not installed"}, status_code=503)

        try:
            response = await asyncio.to_thread(
                ollama.chat,
                model=target_model,
                messages=normalized_messages,
                keep_alive=keep_alive_setting,
            )
            content = response.get("message", {}).get("content", "") if isinstance(response, dict) else ""
            return JSONResponse(
                {
                    "id": "chatcmpl-local-router",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": target_model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                }
            )
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=502)

    async def stream_generator():
        routing_message = f"*(Routed to: {intent} via `{target_model}`)*\n\n"
        yield f"data: {json.dumps(build_sse_chunk(routing_message, target_model, 'chatcmpl-local-router', role='assistant'))}\n\n"

        if ollama is None:
            error_chunk = build_sse_chunk("\n[error] Ollama Python client is not installed", target_model, 'chatcmpl-local-router')
            yield f"data: {json.dumps(error_chunk)}\n\n"
            yield "data: [DONE]\n\n"
            return

        try:
            stream = await asyncio.to_thread(
                ollama.chat,
                model=target_model,
                messages=normalized_messages,
                stream=True,
                keep_alive=keep_alive_setting,
            )

            while True:
                try:
                    chunk = await asyncio.to_thread(next, stream)
                except StopIteration:
                    break
                content = chunk.get("message", {}).get("content", "") if isinstance(chunk, dict) else ""
                if content:
                    yield f"data: {json.dumps(build_sse_chunk(content, target_model, 'chatcmpl-local-router'))}\n\n"
        except Exception as exc:
            error_chunk = build_sse_chunk(f"\n[error] {exc}", target_model, 'chatcmpl-local-router')
            yield f"data: {json.dumps(error_chunk)}\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(stream_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
