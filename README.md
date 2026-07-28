# Local AI Assistant Desktop

This repository now ships a native Python desktop application built with PySide6. Running `main.py` launches a standalone assistant interface with local chat, model selection, smart compose, tool actions, file and image import, voice transcription, and real-time status indicators.

## Features

- Native desktop GUI (no browser, web server, or local web page required)
- Chat interface with conversation history and assistant bubbles
- Settings window and tool actions panel
- Smart compose and model selection
- File upload and image input support
- Voice transcription using `faster-whisper` with Egyptian Arabic default prompt
- Light/dark theme switching
- System tray integration and desktop notifications
- Drag-and-drop file support
- CLI fallback if the GUI cannot start

## Start the app

On Windows PowerShell:

```powershell
cd C:\Users\Ahmed\Documents\tests
py main.py
```

The application automatically checks for missing Python dependencies and installs them before launching the native GUI. If the desktop UI fails to initialize, it gracefully falls back to a CLI mode so you can continue using the assistant.

## Environment variables

The app still supports configuration through `.env`:

- `DEFAULT_OLLAMA_MODEL`: default model for chat when explicit routing is not selected
- `ROUTER_MODEL`: model used for intent classification
- `DEFAULT_KEEP_ALIVE`: default keep-alive duration for models
- `MODEL_CODING`, `MODEL_SPEECH`, `MODEL_SCREEN`, etc.: override model mappings
- `STT_MODEL`: faster-whisper model
- `STT_DEVICE`: device for speech transcription (`cuda` or `cpu`)
- `STT_COMPUTE_TYPE`: quantization type for speech transcription
- `STT_INITIAL_PROMPT`: initial prompt for Egyptian Arabic speech transcription
