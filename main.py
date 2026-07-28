import importlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from html import escape as html_escape
from pathlib import Path
from typing import Any, Dict, List, Optional

REQUIRED_PYTHON_PACKAGES = [
    "PySide6>=6.6.0",
    "ollama>=0.1.0",
    "faster-whisper>=1.0.0",
    "psutil>=5.9.0",
]
DEFAULT_OLLAMA_MODEL = os.getenv("DEFAULT_OLLAMA_MODEL", "llama3.1")
ROUTER_MODEL = os.getenv("ROUTER_MODEL", "phi4-mini")
STT_MODEL = os.getenv("STT_MODEL", "deepdml/faster-whisper-large-v3-turbo")
STT_DEVICE = os.getenv("STT_DEVICE", "cuda")
STT_COMPUTE_TYPE = os.getenv("STT_COMPUTE_TYPE", "int8")
STT_INITIAL_PROMPT = os.getenv("STT_INITIAL_PROMPT", "Ù…Ø­Ø§Ø¯Ø«Ø© Ø¨Ø§Ù„Ø¹Ø§Ù…ÙŠØ© Ø§Ù„Ù…ØµØ±ÙŠØ©")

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


def is_interactive() -> bool:
    return sys.stdin.isatty() and os.environ.get("TERM", "") != "dumb"


def prompt_yes_no(question: str, default: bool = True) -> bool:
    if not is_interactive():
        return default

    prompt = " [Y/n] " if default else " [y/N] "
    answer = input(question + prompt).strip().lower()
    if answer == "":
        return default
    return answer in {"y", "yes"}


def install_python_package(package: str) -> None:
    print(f"Installing missing dependency: {package}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])


def _import_name_from_requirement(requirement: str) -> str:
    import_name = requirement.split("[", 1)[0]
    for separator in ["==", ">=", "<=", "!=", ">", "<", "="]:
        if separator in import_name:
            import_name = import_name.split(separator, 1)[0]
            break
    return import_name.strip().replace("-", "_")


def ensure_python_dependencies() -> None:
    missing_packages = []
    for requirement in REQUIRED_PYTHON_PACKAGES:
        import_name = _import_name_from_requirement(requirement)
        if not import_name:
            continue
        if importlib.util.find_spec(import_name) is None:
            missing_packages.append(requirement)

    if not missing_packages:
        return

    for requirement in missing_packages:
        install = True
        if is_interactive():
            install = prompt_yes_no(
                f"Python dependency '{requirement}' is missing. Install it now?",
                default=True,
            )

        if not install:
            raise RuntimeError(
                f"Required dependency '{requirement}' is missing and must be installed before running the application."
            )

        install_python_package(requirement)

    importlib.invalidate_caches()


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
            if (value.startswith('"') and value.endswith('"')) or (
                value.startswith("'") and value.endswith("'")
            ):
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value


def ensure_env_file() -> None:
    env_path = ".env"
    example_path = ".env.example"
    if os.path.exists(env_path) or not os.path.exists(example_path):
        return

    with open(example_path, "r", encoding="utf-8") as example_file:
        example_data = example_file.read()

    with open(env_path, "w", encoding="utf-8") as env_file:
        env_file.write(example_data)
    print("Created .env from .env.example")


def get_keep_alive_setting(model_name: str) -> str:
    if "deepseek" in model_name.lower() or "r1" in model_name.lower():
        return "0s"
    return os.getenv("DEFAULT_KEEP_ALIVE", "5m")


def extract_last_user_message(messages: List[Dict[str, Any]]) -> str:
    if not isinstance(messages, list):
        return ""
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content", "")
            if isinstance(content, str):
                return content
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


def get_target_model(intent: str) -> str:
    return MODEL_MAPPING.get(intent, DEFAULT_OLLAMA_MODEL)


def resolve_model_for_request(model_name: str, available_models: List[str], intent: Optional[str] = None) -> str:
    if model_name in available_models:
        return model_name
    if intent:
        for candidate in PRIORITY_FALLBACKS.get(intent, []):
            if candidate in available_models:
                return candidate
    fallback_model = os.getenv("FALLBACK_MODEL", DEFAULT_OLLAMA_MODEL)
    if fallback_model in available_models:
        return fallback_model
    if available_models:
        return available_models[0]
    return model_name


def get_available_models(ollama_module: Any) -> List[str]:
    default_models = [
        DEFAULT_OLLAMA_MODEL,
        "qwen2.5-coder",
        "legraphista/Orpheus",
        "llava",
        "qwen2.5",
        "deepseek-r1",
        "mistral",
        "gemma2",
    ]
    if ollama_module is None:
        return default_models
    try:
        models = ollama_module.list()
        candidates: List[str] = []
        if isinstance(models, dict):
            items = models.get("models", [])
        elif isinstance(models, list):
            items = models
        else:
            return default_models
        for item in items:
            if isinstance(item, dict):
                name = item.get("name") or item.get("model")
            elif isinstance(item, str):
                name = item
            else:
                name = None
            if isinstance(name, str) and name:
                candidates.append(name)
        if candidates:
            return candidates
    except Exception:
        pass
    return default_models


def extract_response_content(response: Any) -> str:
    if isinstance(response, dict):
        message = response.get("message")
        if isinstance(message, dict):
            return str(message.get("content", "") or "")
        return str(response)

    if hasattr(response, "message"):
        message = getattr(response, "message")
        if isinstance(message, dict):
            return str(message.get("content", "") or "")
        if hasattr(message, "content"):
            return str(getattr(message, "content", "") or "")
        return str(message)

    return str(response) if response is not None else ""


def classify_intent(user_message: str, ollama_module: Any) -> str:
    if not user_message.strip() or ollama_module is None:
        return "General"
    try:
        response = ollama_module.chat(
            model=ROUTER_MODEL,
            messages=[
                {"role": "system", "content": ROUTER_PROMPT},
                {"role": "user", "content": user_message},
            ],
            options={"temperature": 0.0},
            format="json",
        )
        payload = extract_response_content(response)
        parsed = json.loads(payload) if payload else {}
        intent = parsed.get("intent", "General")
        return intent if isinstance(intent, str) else "General"
    except Exception as exc:
        print(f"Intent classification failed: {exc}")
        return "General"


def get_whisper_model(faster_whisper_module: Any) -> Any:
    if faster_whisper_module is None:
        raise RuntimeError("Speech-to-text support requires the faster-whisper package.")
    return faster_whisper_module.WhisperModel(
        STT_MODEL,
        device=STT_DEVICE,
        compute_type=STT_COMPUTE_TYPE,
    )


class AssistantBackend:
    def __init__(self) -> None:
        self.ollama = importlib.import_module("ollama") if importlib.util.find_spec("ollama") else None
        self.faster_whisper = importlib.import_module("faster_whisper") if importlib.util.find_spec("faster_whisper") else None
        self.psutil = importlib.import_module("psutil") if importlib.util.find_spec("psutil") else None
        self._whisper_model: Optional[Any] = None
        self.preferred_model = "Auto route"
        self.status: Dict[str, Any] = {
            "status": "initializing",
            "active_model": DEFAULT_OLLAMA_MODEL,
            "routing": "Auto",
            "mode": "GUI",
            "active_task": "None",
            "queued_tasks": 0,
            "connection": "connected",
            "progress": 0,
            "cpu_usage": None,
            "memory_usage": None,
            "gpu_usage": None,
        }
        self.available_models = get_available_models(self.ollama)
        self.status["status"] = "ready"

    def _set_status(self, **values: Any) -> None:
        self.status.update(values)

    def refresh_status(self) -> Dict[str, Any]:
        cpu_usage = None
        memory_usage = None
        gpu_usage = None
        if self.psutil is not None:
            try:
                cpu_usage = self.psutil.cpu_percent(interval=0.0)
                memory = self.psutil.virtual_memory()
                memory_usage = {
                    "used": getattr(memory, "used", None),
                    "total": getattr(memory, "total", None),
                    "percent": getattr(memory, "percent", None),
                }
            except Exception:
                cpu_usage = None
                memory_usage = None

        try:
            completed = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.total,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if completed.returncode == 0:
                lines = completed.stdout.strip().splitlines()
                gpu_usage = [
                    {
                        "utilization_percent": int(values[0].strip()),
                        "memory_total_mb": int(values[1].strip()),
                        "memory_used_mb": int(values[2].strip()),
                    }
                    for values in (line.split(",") for line in lines)
                    if len(values) >= 3
                ]
        except Exception:
            gpu_usage = None

        self.status.update(
            {
                "cpu_usage": cpu_usage,
                "memory_usage": memory_usage,
                "gpu_usage": gpu_usage,
            }
        )
        return self.status.copy()

    def refresh_model_list(self) -> List[str]:
        self.available_models = get_available_models(self.ollama)
        return self.available_models

    def get_tool_actions(self) -> List[Dict[str, str]]:
        return [
            {"key": "summarize", "label": "Summarize conversation", "description": "Create a concise summary of the chat."},
            {"key": "grammar", "label": "Grammar check", "description": "Proofread and polish your message."},
            {"key": "translate", "label": "Translate to Arabic", "description": "Translate the conversation to Arabic."},
            {"key": "review_code", "label": "Review code", "description": "Provide a code review for code snippets."},
            {"key": "extract", "label": "Extract bullet list", "description": "Turn the conversation into actionable bullets."},
        ]

    def _select_model(self, messages: List[Dict[str, Any]]) -> str:
        if self.preferred_model != "Auto route":
            self._set_status(status="selecting model", active_task="Chat", progress=15)
            self.status["routing"] = self.preferred_model
            return self.preferred_model
        self._set_status(status="analyzing request", active_task="Chat", progress=10)
        intent = classify_intent(extract_last_user_message(messages), self.ollama)
        target_model = get_target_model(intent)
        self.status["routing"] = intent
        self._set_status(status="selecting model", active_task="Chat", progress=20)
        available_models = self.refresh_model_list()
        selected_model = resolve_model_for_request(target_model, available_models, intent)
        self._set_status(status=f"routed to {selected_model}", active_task="Chat", progress=25, active_model=selected_model)
        return selected_model

    def chat(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        if self.ollama is None:
            raise RuntimeError("The Ollama package is not installed. Please install it to use chat features.")
        normalized = normalize_messages(messages)
        if not normalized:
            raise ValueError("Conversation must contain at least one message.")

        self._set_status(status="analyzing request", active_task="Chat", progress=5)
        model_name = self._select_model(normalized)
        keep_alive_setting = get_keep_alive_setting(model_name)
        self._set_status(status=f"routed to {model_name}", active_task="GeneratingResponse", active_model=model_name, progress=25)
        try:
            response = self.ollama.chat(
                model=model_name,
                messages=normalized,
                keep_alive=keep_alive_setting,
            )
            content = extract_response_content(response)
            return {"content": content, "model": model_name, "intent": self.status.get("routing", "Auto")}
        finally:
            self._set_status(status="ready", active_task="None", progress=0)

    def smart_compose(self, prompt: str) -> str:
        if self.ollama is None:
            raise RuntimeError("The Ollama package is not installed. Smart compose requires Ollama.")
        if not prompt.strip():
            raise ValueError("A prompt is required for smart compose.")
        self._set_status(status="busy", active_task="Smart compose", progress=15)
        try:
            response = self.ollama.chat(
                model=DEFAULT_OLLAMA_MODEL,
                messages=[
                    {"role": "system", "content": "You are a smart writing assistant. Improve and expand the user's draft while keeping the original meaning."},
                    {"role": "user", "content": prompt},
                ],
            )
            return extract_response_content(response)
        finally:
            self._set_status(status="ready", active_task="None", progress=0)

    def execute_tool(self, action: str, messages: List[Dict[str, Any]]) -> str:
        if self.ollama is None:
            raise RuntimeError("The Ollama package is not installed. Tool actions require Ollama.")
        prompts = {
            "summarize": "Please provide a concise summary of the following conversation:",
            "grammar": "Please rewrite the last user message with polished grammar and improved clarity:",
            "translate": "Translate the conversation below to Arabic, preserving meaning:",
            "review_code": "Review the conversation and code snippets, then give actionable feedback:",
            "extract": "Extract the conversation into a bulleted action list:",
        }
        if action not in prompts:
            raise ValueError(f"Unsupported tool action: {action}")
        normalized = normalize_messages(messages)
        combined = "\n".join(item.get("content", "") for item in normalized)
        self._set_status(status="busy", active_task=f"Tool: {action}", progress=20)
        try:
            response = self.ollama.chat(
                model=DEFAULT_OLLAMA_MODEL,
                messages=[
                    {"role": "system", "content": prompts[action]},
                    {"role": "user", "content": combined},
                ],
            )
            return extract_response_content(response)
        finally:
            self._set_status(status="ready", active_task="None", progress=0)

    def upload_file(self, path: str) -> Dict[str, Any]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")
        stats = os.stat(path)
        metadata = {
            "filename": os.path.basename(path),
            "path": str(Path(path).resolve()),
            "size_bytes": stats.st_size,
            "content_type": "application/octet-stream",
        }
        return {"uploaded": True, "metadata": metadata}

    def process_image(self, path: str) -> Dict[str, Any]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")
        stats = os.stat(path)
        return {
            "processed": True,
            "filename": os.path.basename(path),
            "path": str(Path(path).resolve()),
            "size_bytes": stats.st_size,
            "message": "Image loaded successfully. Future image features will be integrated here.",
        }

    def transcribe_audio(self, path: str, language: str = "ar") -> Dict[str, Any]:
        if self.faster_whisper is None:
            raise RuntimeError("Speech-to-text support requires the faster-whisper package.")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Audio file not found: {path}")
        if self._whisper_model is None:
            try:
                self._whisper_model = get_whisper_model(self.faster_whisper)
            except Exception:
                if STT_DEVICE.lower().startswith("cuda"):
                    self._whisper_model = self.faster_whisper.WhisperModel(
                        STT_MODEL,
                        device="cpu",
                        compute_type=STT_COMPUTE_TYPE,
                    )
                else:
                    raise
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(path).suffix or ".wav") as audio_file:
            audio_file.write(Path(path).read_bytes())
            audio_path = audio_file.name
        try:
            segments, info = self._whisper_model.transcribe(
                audio_path,
                initial_prompt=STT_INITIAL_PROMPT,
                language=language,
                task="transcribe",
            )
            text = " ".join(getattr(segment, "text", "") for segment in segments if getattr(segment, "text", ""))
            return {
                "text": text,
                "language": language,
                "model": STT_MODEL,
                "initial_prompt": STT_INITIAL_PROMPT,
                "duration": getattr(info, "duration", None),
                "segments": [
                    {
                        "start": getattr(segment, "start", None),
                        "end": getattr(segment, "end", None),
                        "text": getattr(segment, "text", ""),
                    }
                    for segment in segments
                ],
            }
        finally:
            try:
                os.unlink(audio_path)
            except Exception:
                pass


class NativeAssistantApp:
    LIGHT_STYLESHEET = """
        QWidget { background: #f4f6fb; color: #111827; font-family: Segoe UI, Arial, sans-serif; }
        QFrame#sidebar { background: #ffffff; border: 1px solid rgba(15, 23, 42, 0.08); border-radius: 20px; }
        QPushButton { border: none; border-radius: 14px; padding: 12px 16px; background: #eef2ff; color: #0f172a; }
        QPushButton:hover { background: #dbeafe; }
        QPushButton:pressed { background: #bfdbfe; }
        QPushButton#primary { background: #2563eb; color: #ffffff; }
        QPushButton#primary:hover { background: #1d4ed8; }
        QPlainTextEdit, QTextEdit { background: #f8fafc; border: 1px solid rgba(15, 23, 42, 0.08); border-radius: 16px; padding: 14px; }
        QScrollArea { border: none; }
        QLabel#statusChip { background: rgba(37, 99, 235, 0.12); color: #1d4ed8; border-radius: 999px; padding: 8px 14px; }
        QLabel#statusCardTitle { color: #667085; font-size: 0.88rem; }
        QLabel#statusCardValue { font-size: 1rem; font-weight: 600; }
        QWidget#bubbleUser { background: #e0f2fe; border-radius: 20px; padding: 14px; }
        QWidget#bubbleAssistant { background: #111827; color: #ffffff; border-radius: 20px; padding: 14px; }
    """
    DARK_STYLESHEET = """
        QWidget { background: #070b18; color: #e2e8f0; font-family: Segoe UI, Arial, sans-serif; }
        QFrame#sidebar { background: #090e1c; border: 1px solid rgba(148, 163, 184, 0.12); border-radius: 20px; }
        QPushButton { border: none; border-radius: 14px; padding: 12px 16px; background: #1f2937; color: #e2e8f0; }
        QPushButton:hover { background: #374151; }
        QPushButton:pressed { background: #4b5563; }
        QPushButton#primary { background: #2563eb; color: #ffffff; }
        QPushButton#primary:hover { background: #1d4ed8; }
        QPlainTextEdit, QTextEdit { background: #0f172a; border: 1px solid rgba(148, 163, 184, 0.16); border-radius: 16px; padding: 14px; color: #e2e8f0; }
        QScrollArea { border: none; }
        QLabel#statusChip { background: rgba(96, 165, 250, 0.14); color: #93c5fd; border-radius: 999px; padding: 8px 14px; }
        QLabel#statusCardTitle { color: #94a3b8; font-size: 0.88rem; }
        QLabel#statusCardValue { font-size: 1rem; font-weight: 600; }
        QWidget#bubbleUser { background: #1e293b; border-radius: 20px; padding: 14px; }
        QWidget#bubbleAssistant { background: #1f2937; color: #f8fafc; border-radius: 20px; padding: 14px; }
    """

    def __init__(self, backend: AssistantBackend) -> None:
        from PySide6 import QtCore, QtGui, QtWidgets

        self.QtCore = QtCore
        self.QtGui = QtGui
        self.QtWidgets = QtWidgets
        self.backend = backend
        self.app = QtWidgets.QApplication(sys.argv)
        self.app.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling)
        self.app.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps)

        class AssistantMainWindow(QtWidgets.QMainWindow):
            def __init__(self, host: "NativeAssistantApp") -> None:
                super().__init__()
                self._host = host

            def dragEnterEvent(self, event: Any) -> None:
                self._host.dragEnterEvent(event)

            def dropEvent(self, event: Any) -> None:
                self._host.dropEvent(event)

            def closeEvent(self, event: Any) -> None:
                if getattr(self._host, "tray_icon", None) is not None:
                    self.hide()
                    self._host._show_notification("Minimized to tray", "The assistant continues running from the system tray.")
                    event.ignore()
                else:
                    event.accept()

        self.window = AssistantMainWindow(self)
        self.window.setWindowTitle("Local AI Assistant")
        self.window.resize(1200, 800)
        self.window.setMinimumSize(1000, 700)
        self.window.setAcceptDrops(True)
        self._setup_ui()
        self._apply_theme("light")
        self._setup_tray()
        self.refresh_status()
        self.status_timer = QtCore.QTimer(self.window)
        self.status_timer.timeout.connect(self.refresh_status)
        self.status_timer.start(2500)

    def _setup_ui(self) -> None:
        QtWidgets = self.QtWidgets
        QtCore = self.QtCore

        central = QtWidgets.QWidget()
        root_layout = QtWidgets.QHBoxLayout(central)
        root_layout.setContentsMargins(16, 16, 16, 16)
        root_layout.setSpacing(16)

        sidebar = QtWidgets.QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setMinimumWidth(280)
        sidebar_layout = QtWidgets.QVBoxLayout(sidebar)
        sidebar_layout.setSpacing(18)
        sidebar_layout.setContentsMargins(18, 18, 18, 18)

        brand_label = QtWidgets.QLabel("<strong>Local Assistant</strong><br><span style='color: #6b7280;'>A native AI assistant with chat, tools, and voice support.</span>")
        brand_label.setTextFormat(QtCore.Qt.RichText)
        brand_label.setWordWrap(True)
        sidebar_layout.addWidget(brand_label)

        self.new_chat_button = QtWidgets.QPushButton("New Chat")
        self.new_chat_button.clicked.connect(self._new_chat)
        self.new_chat_button.setCursor(QtCore.Qt.PointingHandCursor)
        sidebar_layout.addWidget(self.new_chat_button)

        self.open_tools_button = QtWidgets.QPushButton("Tool Actions")
        self.open_tools_button.clicked.connect(self._open_tools)
        self.open_tools_button.setCursor(QtCore.Qt.PointingHandCursor)
        sidebar_layout.addWidget(self.open_tools_button)

        self.open_settings_button = QtWidgets.QPushButton("Settings")
        self.open_settings_button.clicked.connect(self._open_settings)
        self.open_settings_button.setCursor(QtCore.Qt.PointingHandCursor)
        sidebar_layout.addWidget(self.open_settings_button)

        self.upload_file_button = QtWidgets.QPushButton("Upload File")
        self.upload_file_button.clicked.connect(self._upload_file)
        self.upload_file_button.setCursor(QtCore.Qt.PointingHandCursor)
        sidebar_layout.addWidget(self.upload_file_button)

        self.upload_image_button = QtWidgets.QPushButton("Image Input")
        self.upload_image_button.clicked.connect(self._upload_image)
        self.upload_image_button.setCursor(QtCore.Qt.PointingHandCursor)
        sidebar_layout.addWidget(self.upload_image_button)

        self.voice_input_button = QtWidgets.QPushButton("Voice Input")
        self.voice_input_button.clicked.connect(self._voice_input)
        self.voice_input_button.setCursor(QtCore.Qt.PointingHandCursor)
        sidebar_layout.addWidget(self.voice_input_button)

        sidebar_layout.addSpacing(6)
        sidebar_layout.addWidget(QtWidgets.QLabel("<strong>Status</strong>"))

        status_grid = QtWidgets.QGridLayout()
        status_grid.setHorizontalSpacing(12)
        status_grid.setVerticalSpacing(12)
        self.status_labels = {}
        status_keys = ["Application", "Model", "Mode", "Routing", "Task", "Queue", "CPU", "Memory", "GPU"]
        for row, label_text in enumerate(status_keys):
            title = QtWidgets.QLabel(label_text)
            title.setObjectName("statusCardTitle")
            value = QtWidgets.QLabel("â€”")
            value.setObjectName("statusCardValue")
            status_grid.addWidget(title, row, 0, QtCore.Qt.AlignLeft)
            status_grid.addWidget(value, row, 1, QtCore.Qt.AlignRight)
            self.status_labels[label_text.lower()] = value
        sidebar_layout.addLayout(status_grid)
        sidebar_layout.addStretch(1)

        self.theme_button = QtWidgets.QPushButton("Switch Theme")
        self.theme_button.clicked.connect(self._toggle_theme)
        self.theme_button.setCursor(QtCore.Qt.PointingHandCursor)
        sidebar_layout.addWidget(self.theme_button)

        root_layout.addWidget(sidebar, 0)

        main_frame = QtWidgets.QFrame()
        main_layout = QtWidgets.QVBoxLayout(main_frame)
        main_layout.setSpacing(14)
        main_layout.setContentsMargins(18, 18, 18, 18)

        header_layout = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("<h1>Chat with the assistant</h1>")
        title.setTextFormat(QtCore.Qt.RichText)
        title.setWordWrap(True)
        header_layout.addWidget(title)

        self.status_chip = QtWidgets.QLabel("Ready")
        self.status_chip.setObjectName("statusChip")
        header_layout.addWidget(self.status_chip, 0, QtCore.Qt.AlignRight)
        main_layout.addLayout(header_layout)

        model_layout = QtWidgets.QHBoxLayout()
        model_label = QtWidgets.QLabel("Model:")
        self.model_selector = QtWidgets.QComboBox()
        self.model_selector.addItem("Auto route")
        for model in self.backend.available_models:
            self.model_selector.addItem(model)
        self.model_selector.setCurrentText("Auto route")
        self.model_selector.currentTextChanged.connect(self._change_model)
        model_layout.addWidget(model_label)
        model_layout.addWidget(self.model_selector)
        model_layout.addStretch(1)
        self.smart_compose_button = QtWidgets.QPushButton("Smart Compose")
        self.smart_compose_button.setObjectName("primary")
        self.smart_compose_button.clicked.connect(self._smart_compose)
        self.smart_compose_button.setCursor(QtCore.Qt.PointingHandCursor)
        model_layout.addWidget(self.smart_compose_button)
        main_layout.addLayout(model_layout)

        self.messages_area = QtWidgets.QScrollArea()
        self.messages_area.setWidgetResizable(True)
        self.messages_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.messages_container = QtWidgets.QWidget()
        self.messages_layout = QtWidgets.QVBoxLayout(self.messages_container)
        self.messages_layout.setAlignment(QtCore.Qt.AlignTop)
        self.messages_layout.setSpacing(12)
        self.messages_area.setWidget(self.messages_container)
        main_layout.addWidget(self.messages_area, 1)

        input_layout = QtWidgets.QVBoxLayout()
        self.prompt_edit = QtWidgets.QTextEdit()
        self.prompt_edit.setPlaceholderText("Type a message, then press Ctrl+Enter to send.")
        input_layout.addWidget(self.prompt_edit)

        bottom_row = QtWidgets.QHBoxLayout()
        bottom_row.addWidget(QtWidgets.QLabel("Shift+Enter adds a newline."))
        bottom_row.addStretch(1)
        self.send_button = QtWidgets.QPushButton("Send Message")
        self.send_button.setObjectName("primary")
        self.send_button.clicked.connect(self._send_message)
        self.send_button.setCursor(QtCore.Qt.PointingHandCursor)
        bottom_row.addWidget(self.send_button)
        input_layout.addLayout(bottom_row)
        main_layout.addLayout(input_layout)

        root_layout.addWidget(main_frame, 1)

        self.window.setCentralWidget(central)

        send_shortcut = self.QtGui.QShortcut(self.QtGui.QKeySequence("Ctrl+Return"), self.window)
        send_shortcut.activated.connect(self._send_message)
        new_chat_shortcut = self.QtGui.QShortcut(self.QtGui.QKeySequence("Ctrl+N"), self.window)
        new_chat_shortcut.activated.connect(self._new_chat)
        settings_shortcut = self.QtGui.QShortcut(self.QtGui.QKeySequence("Ctrl+S"), self.window)
        settings_shortcut.activated.connect(self._open_settings)
        tools_shortcut = self.QtGui.QShortcut(self.QtGui.QKeySequence("Ctrl+T"), self.window)
        tools_shortcut.activated.connect(self._open_tools)

        self.conversation = []
        self._current_theme = "light"
        self._messages_animations = []

    def _apply_theme(self, theme: str) -> None:
        self._current_theme = theme
        self.window.setStyleSheet(self.LIGHT_STYLESHEET if theme == "light" else self.DARK_STYLESHEET)
        self.theme_button.setText("Switch to Dark" if theme == "light" else "Switch to Light")

    def _toggle_theme(self) -> None:
        self._apply_theme("dark" if self._current_theme == "light" else "light")

    def _setup_tray(self) -> None:
        QtWidgets = self.QtWidgets
        tray_icon = QtWidgets.QSystemTrayIcon(self.window)
        icon = self.window.windowIcon() or self.app.style().standardIcon(QtWidgets.QStyle.SP_ComputerIcon)
        tray_icon.setIcon(icon)
        tray_menu = QtWidgets.QMenu()
        restore_action = tray_menu.addAction("Restore")
        restore_action.triggered.connect(self.window.showNormal)
        tray_menu.addAction("Exit", self.app.quit)
        tray_icon.setContextMenu(tray_menu)
        tray_icon.activated.connect(self._on_tray_activated)
        tray_icon.show()
        self.tray_icon = tray_icon

    def _on_tray_activated(self, reason: Any) -> None:
        if reason == self.QtWidgets.QSystemTrayIcon.Trigger:
            self.window.showNormal()
            self.window.activateWindow()

    def _new_chat(self) -> None:
        self.conversation.clear()
        self._clear_messages()
        self._show_notification("New chat created", "A fresh conversation is ready.")

    def _clear_messages(self) -> None:
        while self.messages_layout.count():
            item = self.messages_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _add_message(self, role: str, content: str) -> None:
        QtWidgets = self.QtWidgets
        bubble_frame = QtWidgets.QFrame()
        bubble_frame.setObjectName("bubbleUser" if role == "user" else "bubbleAssistant")
        bubble_layout = QtWidgets.QVBoxLayout(bubble_frame)
        bubble_layout.setContentsMargins(14, 12, 14, 12)
        bubble_text = QtWidgets.QLabel(html_escape(content).replace("\n", "<br>"))
        bubble_text.setTextFormat(self.QtCore.Qt.RichText)
        bubble_text.setWordWrap(True)
        bubble_layout.addWidget(bubble_text)
        caption = QtWidgets.QLabel("You" if role == "user" else "Assistant")
        caption.setStyleSheet("color: rgba(100, 116, 139, 0.85); font-size: 0.85rem;")
        bubble_layout.addWidget(caption, 0, self.QtCore.Qt.AlignRight)
        row = QtWidgets.QHBoxLayout()
        if role == "assistant":
            row.addWidget(bubble_frame, 0)
            row.addStretch(1)
        else:
            row.addStretch(1)
            row.addWidget(bubble_frame, 0)
        self.messages_layout.addLayout(row)
        self.messages_area.verticalScrollBar().setValue(self.messages_area.verticalScrollBar().maximum())
        self._animate_widget(bubble_frame)

    def _animate_widget(self, widget: Any) -> None:
        effect = self.QtWidgets.QGraphicsOpacityEffect(widget)
        widget.setGraphicsEffect(effect)
        animation = self.QtCore.QPropertyAnimation(effect, b"opacity", widget)
        animation.setDuration(220)
        animation.setStartValue(0.0)
        animation.setEndValue(1.0)
        animation.start(self.QtCore.QAbstractAnimation.DeleteWhenStopped)
        self._messages_animations.append(animation)

    def _send_message(self) -> None:
        prompt = self.prompt_edit.toPlainText().strip()
        if not prompt:
            self._show_error("Please enter a message before sending.")
            return
        self.conversation.append({"role": "user", "content": prompt})
        self._add_message("user", prompt)
        self.prompt_edit.clear()
        self._set_status("Routing...", active_task="Sending")
        self.send_button.setEnabled(False)
        self._run_in_thread(lambda: self.backend.chat(self.conversation), self._on_chat_complete)

    def _on_chat_complete(self, result: Optional[Dict[str, Any]], error: Optional[Exception]) -> None:
        self.send_button.setEnabled(True)
        if error:
            self._set_status("Error", active_task="None")
            self._show_error(str(error))
            self.conversation.append({"role": "assistant", "content": f"[error] {error}"})
            self._add_message("assistant", f"[error] {error}")
            return
        content = result.get("content", "")
        self.conversation.append({"role": "assistant", "content": content})
        self._add_message("assistant", content)
        self._set_status("Ready", active_task="Idle")
        self._show_notification("Chat response received", "Assistant reply is ready.")

    def _smart_compose(self) -> None:
        prompt = self.prompt_edit.toPlainText().strip() or extract_last_user_message(self.conversation)
        if not prompt:
            self._show_error("Enter a prompt or select a recent message for smart compose.")
            return
        self._set_status("Smart composeâ€¦", active_task="Smart compose")
        self._run_in_thread(lambda: self.backend.smart_compose(prompt), self._on_smart_compose_complete)

    def _on_smart_compose_complete(self, result: Optional[str], error: Optional[Exception]) -> None:
        self._set_status("Ready", active_task="Idle")
        if error:
            self._show_error(str(error))
            return
        self.prompt_edit.setPlainText(result or "")
        self._show_notification("Smart compose complete", "Suggestion loaded into the composer.")

    def _open_settings(self) -> None:
        dialog = SettingsDialog(self.backend, self)
        if dialog.exec() == self.QtWidgets.QDialog.Accepted:
            self._apply_theme(dialog.selected_theme)
            self.model_selector.setCurrentText(dialog.selected_model)
            self._show_notification("Settings updated", "Your preferences are saved.")

    def _open_tools(self) -> None:
        dialog = ToolsDialog(self.backend, self)
        if dialog.exec() == self.QtWidgets.QDialog.Accepted and dialog.result_text:
            self.conversation.append({"role": "assistant", "content": dialog.result_text})
            self._add_message("assistant", dialog.result_text)
            self._show_notification("Tool action complete", "Tool output has been added to the conversation.")

    def _upload_file(self) -> None:
        path, _ = self.QtWidgets.QFileDialog.getOpenFileName(self.window, "Select a file to upload")
        if not path:
            return
        self._run_in_thread(lambda: self.backend.upload_file(path), self._on_file_upload_complete)

    def _on_file_upload_complete(self, result: Optional[Dict[str, Any]], error: Optional[Exception]) -> None:
        if error:
            self._show_error(str(error))
            return
        message = f"File uploaded: {result['metadata']['filename']}"
        self.conversation.append({"role": "assistant", "content": message})
        self._add_message("assistant", message)
        self._show_notification("File upload complete", "The file metadata has been recorded.")

    def _upload_image(self) -> None:
        path, _ = self.QtWidgets.QFileDialog.getOpenFileName(self.window, "Select an image", filter="Images (*.png *.jpg *.jpeg *.bmp *.webp)")
        if not path:
            return
        self._run_in_thread(lambda: self.backend.process_image(path), self._on_image_upload_complete)

    def _on_image_upload_complete(self, result: Optional[Dict[str, Any]], error: Optional[Exception]) -> None:
        if error:
            self._show_error(str(error))
            return
        message = f"Image processed: {result['filename']}"
        self.conversation.append({"role": "assistant", "content": message})
        self._add_message("assistant", message)
        self._show_notification("Image input complete", "The image has been accepted.")

    def _voice_input(self) -> None:
        path, _ = self.QtWidgets.QFileDialog.getOpenFileName(self.window, "Select an audio file", filter="Audio (*.wav *.mp3 *.m4a *.ogg)")
        if not path:
            return
        self._run_in_thread(lambda: self.backend.transcribe_audio(path), self._on_transcription_complete)

    def _on_transcription_complete(self, result: Optional[Dict[str, Any]], error: Optional[Exception]) -> None:
        if error:
            self._show_error(str(error))
            return
        transcript = result.get("text", "")
        self.conversation.append({"role": "assistant", "content": f"Transcription result:\n{transcript}"})
        self._add_message("assistant", f"Transcription result:\n{transcript}")
        self._show_notification("Voice input complete", "The audio has been transcribed.")

    def _change_model(self, model_name: str) -> None:
        self.backend.preferred_model = model_name
        self._set_status("Ready", active_model=model_name if model_name != "Auto route" else DEFAULT_OLLAMA_MODEL)

    def _set_status(self, label: str, active_task: str = "Idle", active_model: Optional[str] = None) -> None:
        self.backend._set_status(status=label, active_task=active_task, active_model=active_model or self.backend.status.get("active_model"))
        self.status_chip.setText(label)
        self.status_labels["application"].setText(label)
        self.status_labels["task"].setText(active_task)
        if active_model is not None:
            self.status_labels["model"].setText(active_model)

    def refresh_status(self) -> None:
        status = self.backend.refresh_status()
        current_status = status.get("status", "Unknown")
        self.status_chip.setText(current_status)
        self.status_labels["application"].setText(current_status)
        self.status_labels["model"].setText(status.get("active_model", DEFAULT_OLLAMA_MODEL))
        self.status_labels["mode"].setText(status.get("mode", "GUI"))
        self.status_labels["routing"].setText(status.get("routing", "Auto"))
        self.status_labels["task"].setText(status.get("active_task", "Idle"))
        self.status_labels["queue"].setText(str(status.get("queued_tasks", 0)))
        self.status_labels["cpu"].setText(f"{status.get('cpu_usage', '--')}%" if status.get("cpu_usage") is not None else "--")
        memory = status.get("memory_usage") or {}
        self.status_labels["memory"].setText(f"{memory.get('percent', '--')}%" if memory else "--")
        gpu = status.get("gpu_usage")
        self.status_labels["gpu"].setText(
            ", ".join(f"{gpu_item.get('utilization_percent', '--')}%" for gpu_item in gpu)
            if gpu
            else "--"
        )

    def _run_in_thread(self, func: Any, callback: Any) -> None:
        def target() -> None:
            try:
                result = func()
                error = None
            except Exception as exc:
                result = None
                error = exc
            self.QtCore.QTimer.singleShot(0, lambda: callback(result, error))
        thread = threading.Thread(target=target, daemon=True)
        thread.start()

    def _show_error(self, message: str) -> None:
        self.QtWidgets.QMessageBox.critical(self.window, "Error", message)
        self.statusBar().showMessage(message, 5000)

    def _show_notification(self, title: str, message: str) -> None:
        if hasattr(self, "tray_icon") and self.tray_icon.isVisible():
            self.tray_icon.showMessage(title, message, self.QtWidgets.QSystemTrayIcon.Information, 3000)
        self.statusBar().showMessage(message, 5000)

    def statusBar(self) -> Any:
        status_bar = self.window.statusBar()
        if status_bar is None:
            self.window.setStatusBar(self.QtWidgets.QStatusBar(self.window))
        return self.window.statusBar()

    def run(self) -> int:
        self.window.show()
        return self.app.exec()

    def dragEnterEvent(self, event: Any) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: Any) -> None:
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if not path:
                continue
            if path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
                self._run_in_thread(lambda: self.backend.process_image(path), self._on_image_upload_complete)
            elif path.lower().endswith((".wav", ".mp3", ".m4a", ".ogg")):
                self._run_in_thread(lambda: self.backend.transcribe_audio(path), self._on_transcription_complete)
            else:
                self._run_in_thread(lambda: self.backend.upload_file(path), self._on_file_upload_complete)


class SettingsDialog:
    def __init__(self, backend: AssistantBackend, parent: Any) -> None:
        from PySide6 import QtCore, QtWidgets
        self.QtWidgets = QtWidgets
        self.dialog = QtWidgets.QDialog(parent.window)
        self.dialog.setWindowTitle("Settings")
        self.dialog.setMinimumWidth(420)
        layout = QtWidgets.QVBoxLayout(self.dialog)

        layout.addWidget(QtWidgets.QLabel("Model selection:"))
        self.model_combo = QtWidgets.QComboBox()
        self.model_combo.addItem("Auto route")
        for model in backend.available_models:
            self.model_combo.addItem(model)
        self.model_combo.setCurrentText(backend.preferred_model)
        layout.addWidget(self.model_combo)

        layout.addWidget(QtWidgets.QLabel("Theme:"))
        self.theme_combo = QtWidgets.QComboBox()
        self.theme_combo.addItems(["light", "dark"])
        self.theme_combo.setCurrentText(parent._current_theme)
        layout.addWidget(self.theme_combo)

        layout.addWidget(QtWidgets.QLabel("Speech-to-text model:"))
        stt_label = QtWidgets.QLabel(f"{STT_MODEL} ({STT_DEVICE}, {STT_COMPUTE_TYPE})")
        layout.addWidget(stt_label)

        button_row = QtWidgets.QHBoxLayout()
        button_row.addStretch(1)
        apply_button = QtWidgets.QPushButton("Save")
        apply_button.clicked.connect(self.dialog.accept)
        cancel_button = QtWidgets.QPushButton("Cancel")
        cancel_button.clicked.connect(self.dialog.reject)
        button_row.addWidget(cancel_button)
        button_row.addWidget(apply_button)
        layout.addLayout(button_row)

        self.selected_model = backend.preferred_model
        self.selected_theme = parent._current_theme
        self.backend = backend

    def exec(self) -> int:
        result = self.dialog.exec()
        if result == self.QtWidgets.QDialog.Accepted:
            self.selected_model = self.model_combo.currentText()
            self.selected_theme = self.theme_combo.currentText()
            self.backend.preferred_model = self.selected_model
        return result


class ToolsDialog:
    def __init__(self, backend: AssistantBackend, parent: Any) -> None:
        from PySide6 import QtCore, QtWidgets
        self.QtWidgets = QtWidgets
        self.dialog = QtWidgets.QDialog(parent.window)
        self.dialog.setWindowTitle("Tool Actions")
        self.dialog.setMinimumWidth(520)
        layout = QtWidgets.QVBoxLayout(self.dialog)
        layout.setSpacing(14)

        self.result_text = ""
        self.backend = backend
        self.parent = parent

        for action in backend.get_tool_actions():
            action_frame = QtWidgets.QFrame()
            action_layout = QtWidgets.QHBoxLayout(action_frame)
            info = QtWidgets.QLabel(f"<strong>{html_escape(action['label'])}</strong><br><span style='color: #94a3b8;'>{html_escape(action['description'])}</span>")
            info.setTextFormat(QtCore.Qt.RichText)
            action_button = QtWidgets.QPushButton("Run")
            action_button.setCursor(QtCore.Qt.PointingHandCursor)
            action_button.clicked.connect(lambda checked=False, key=action['key']: self._run_tool(key))
            action_layout.addWidget(info, 1)
            action_layout.addWidget(action_button)
            layout.addWidget(action_frame)

        close_button = QtWidgets.QPushButton("Close")
        close_button.clicked.connect(self.dialog.accept)
        layout.addWidget(close_button, 0, QtCore.Qt.AlignRight)

    def _run_tool(self, key: str) -> None:
        self.parent._set_status("Running toolâ€¦", active_task=f"Tool: {key}")
        self.parent._run_in_thread(lambda: self.backend.execute_tool(key, self.parent.conversation), self._on_tool_complete)

    def _on_tool_complete(self, result: Optional[str], error: Optional[Exception]) -> None:
        self.parent._set_status("Ready", active_task="Idle")
        if error:
            self.parent._show_error(str(error))
            return
        self.result_text = result or ""
        self.dialog.accept()

    def exec(self) -> int:
        return self.dialog.exec()


def run_cli(backend: AssistantBackend) -> None:
    print("Native GUI is unavailable. Falling back to CLI mode.")
    print("Type '/help' for commands. Enter a message to chat.")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return
        if not line:
            continue
        if line.startswith("/"):
            command, *args = line[1:].split(maxsplit=1)
            arg = args[0] if args else ""
            if command == "help":
                print("Commands: /help, /exit, /model <name>, /smart <text>, /tool <action>, /file <path>, /image <path>, /voice <path>")
            elif command == "exit":
                print("Exiting CLI fallback.")
                return
            elif command == "model":
                name = arg or "Auto route"
                backend.preferred_model = name
                print(f"Selected model: {name}")
            elif command == "smart":
                try:
                    suggestion = backend.smart_compose(arg)
                    print(suggestion)
                except Exception as exc:
                    print(f"Error: {exc}")
            elif command == "tool":
                try:
                    result = backend.execute_tool(arg, [{"role": "user", "content": arg}])
                    print(result)
                except Exception as exc:
                    print(f"Error: {exc}")
            elif command == "file":
                try:
                    response = backend.upload_file(arg)
                    print(response)
                except Exception as exc:
                    print(f"Error: {exc}")
            elif command == "image":
                try:
                    response = backend.process_image(arg)
                    print(response)
                except Exception as exc:
                    print(f"Error: {exc}")
            elif command == "voice":
                try:
                    response = backend.transcribe_audio(arg)
                    print(response.get("text", ""))
                except Exception as exc:
                    print(f"Error: {exc}")
            else:
                print(f"Unknown command: {command}")
        else:
            backend.status["mode"] = "CLI"
            try:
                result = backend.chat([{"role": "user", "content": line}])
                print(result.get("content", ""))
            except Exception as exc:
                print(f"Error: {exc}")


def main() -> None:
    ensure_env_file()
    load_dotenv()
    try:
        ensure_python_dependencies()
    except Exception as exc:
        print(f"Dependency installation failed: {exc}")
        backend = AssistantBackend()
        run_cli(backend)
        return

    backend = AssistantBackend()
    try:
        from PySide6 import QtWidgets  # noqa: F401
        app = NativeAssistantApp(backend)
        sys.exit(app.run())
    except Exception as exc:
        print(f"Unable to start native GUI: {exc}")
        run_cli(backend)


if __name__ == "__main__":
    main()
