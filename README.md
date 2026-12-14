# VoxType

**Multilingual AI-Powered Windows Desktop Voice Typing Assistant**

VoxType is an offline-first, privacy-focused Windows 10/11 desktop application built with Python and PySide6. It captures microphone audio locally, transcribes multilingual speech offline using `faster-whisper`, and inserts Unicode text into focused Windows applications without requiring a physical keyboard.

> **Current Stage:** Phase 5 — Optional local Ollama text correction (automated tests pass; live model validation is pending).
>
> Voice Commands are reserved for Phase 6.

---

## Project Structure

```text
voxtype/
├── main.py                       # Application entry point
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
├── PHASE_STATUS.md               # Phase-by-phase progress tracker
├── PROJECT_SPECIFICATION.md.txt  # Master specification
├── config/                       # Configuration models & persistence
│   └── settings.py
├── app/                          # Core application & state machine
│   ├── application.py
│   └── state.py
├── audio/                        # Microphone capture, buffering & preprocessing
│   ├── __init__.py
│   ├── audio_buffer.py
│   ├── audio_manager.py
│   ├── audio_preprocessor.py
│   ├── device_manager.py
│   └── recorder.py
├── speech/                       # Speech recognition, models & language detection
│   ├── __init__.py
│   ├── language_detector.py
│   ├── model_manager.py
│   ├── speech_engine.py
│   ├── transcription_result.py
│   └── whisper_engine.py
├── automation/                   # Windows target tracking, security & text insertion
│   ├── __init__.py
│   ├── automation_manager.py
│   ├── clipboard_manager.py
│   ├── exceptions.py
│   ├── security_guard.py
│   ├── text_inserter.py
│   └── window_tracker.py
├── services/                     # Background Qt service coordinators
│   ├── __init__.py
│   ├── ollama_service.py
│   └── speech_service.py
├── ui/                           # PySide6 desktop UI & floating widget
│   ├── floating_widget.py
│   ├── icons.py
│   ├── main_window.py
│   ├── theme.py
│   └── pages/
│       ├── dashboard_page.py
│       └── navigation_pages.py
├── tray/                         # Windows system tray integration
│   └── tray_manager.py
├── utils/                        # Logging & environment diagnostics
│   ├── environment.py
│   └── logging_manager.py
├── tests/                        # Automated pytest suite
│   ├── test_phase1.py
│   ├── test_phase2.py
│   ├── test_phase3.py
│   └── test_phase4.py
│   └── test_phase5.py
├── ai/                           # Ollama client and local AI integration
├── commands/                     # Reserved for Phase 6 (Voice Commands)
├── database/                     # Reserved for Phase 7 (SQLite)
├── assets/                       # Application icons & static resources
└── scripts/                      # Build & packaging scripts (Phase 9)
```

---

## Setup & Installation (Windows)

1. **Create and activate the virtual environment** (already created in `venv/`):

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:

   ```powershell
   .\venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. **Run VoxType**:

   ```powershell
   .\venv\Scripts\python.exe main.py
   ```

4. **Run automated tests**:

   ```powershell
   .\venv\Scripts\python.exe -m pytest -v
   ```

---

## Implemented Features

### Phase 1 — Project Setup & Desktop UI
- Reactive Qt `ApplicationStateManager` (`IDLE`, `LISTENING`, `PROCESSING`, `INSERTING`, `PAUSED`, `ERROR`), Light/Dark PySide6 dashboard, non-focus-stealing `FloatingMicWidget`, `SystemTrayManager`, rotating logging, and Pydantic JSON settings.

### Phase 2 — Microphone Integration
- `sounddevice` input device enumeration & default detection, missing/disconnected microphone handling, thread-safe `AudioBuffer`, `scipy.signal.resample_poly` 16 kHz mono preprocessing, modular `EnergyVAD`, clipping detection, and live audio level meter & floating waveform animation.

### Phase 3 — Speech Recognition (`faster-whisper`)
- `SpeechEngine` abstraction + `FasterWhisperEngine` (`cpu/int8` with optional CUDA fallback), `WhisperModelManager` (local cache check + explicit single-model download with progress), `LanguageDetector` (auto/manual/override for English, Telugu, Hindi, and extended languages), and `SpeechService` background worker.

### Phase 4 — Windows-Wide Text Automation (`automation/`)
- **Target Window Tracking (`automation/window_tracker.py`):** Continuously tracks the last external Windows application (`GetForegroundWindow`, `GetGUIThreadInfo`, `QueryFullProcessImageNameW`), ignores VoxType and shell taskbar windows, and restores focus cleanly (`SW_RESTORE`, `AttachThreadInput`, `SetForegroundWindow`, Alt-key fallback).
- **Unicode Text Insertion (`automation/text_inserter.py`, `automation/clipboard_manager.py`):** Inserts English, Telugu, Hindi, newlines, and surrogate-pair Unicode text via Windows `SendInput` (`KEYEVENTF_UNICODE`), with automatic `Ctrl+V` clipboard fallback and clipboard preservation.
- **Security Guard (`automation/security_guard.py`):** Blocks insertion into Win32 `ES_PASSWORD` / `EM_GETPASSWORDCHAR` fields, Windows credential/UAC dialogs (`CredentialUIBroker.exe`, `consent.exe`), and elevated UIPI-protected windows.
- **UI & Mouse-Only Controls:** Non-focus-stealing floating microphone widget, **Auto-insert after transcription** toggle in **Voice Typing** & **AI Settings**, **Insert Text** manual control, visible **Stop / Cancel** button during `PROCESSING`/`INSERTING`, and preserved transcription text on insertion errors.

### Phase 5 — Optional Local AI Text Correction
- Ollama is an optional post-processing step after `faster-whisper`; VoxType sends recognized text only and never sends audio. The client only permits loopback Ollama endpoints and does not translate text.
- The AI Settings page provides connection/model status, a connection test, correction enable/disable, grammar/punctuation/sentence-formatting/filler-word options, and a request timeout. Transcript review shows the original and corrected versions with controls to use or restore the original.
- Correction runs in a background worker. Failures retain the original transcription for review and insertion. Requests constrain generation to a 2,048-token context, at most 512 output tokens, and a one-minute model keep-alive; this does not assume the model fits in VRAM.
- To enable the optional feature, install Ollama, download `llama3.2:3b` (for example, `ollama pull llama3.2:3b`), start its local service, and enable AI correction in VoxType. No additional Python package is required.
- Automated coverage passes, but Ollama is not installed/running in the development environment. Live model output, latency/memory benchmarking on the target hardware, and real-model multilingual quality have not been verified.

Voice Commands are not part of this phase; Phase 6 has not started.

---

## Manual Testing Checklist (Windows Desktop, Mouse-Only Workflow)

Launch `.\venv\Scripts\python.exe main.py` from your Windows desktop session (non-sandboxed), ensure a Whisper model (`base` or `small`) is downloaded, and test using only your mouse + the floating widget:

1. **Windows Notepad:** Open Notepad and click inside the document area. Click the floating microphone button (do not touch the keyboard), speak in English / Telugu / Hindi, then click Stop. Verify focus stays/restores to Notepad and Unicode text inserts cleanly.
2. **Microsoft Word:** Click inside a Word document, dictate via the floating widget, and verify text inserts at the cursor.
3. **Google Chrome Address / Search Field:** Click the Chrome address bar or Google search box, dictate via the floating widget, and verify text inserts cleanly.
4. **YouTube Search Field:** Click the YouTube search input in Chrome/Edge, dictate a query via the floating widget, and verify text inserts cleanly.
5. **WhatsApp Desktop:** Click a chat message input box in WhatsApp Desktop, dictate a message (including Telugu/Hindi), and verify text inserts without auto-sending.
6. **VS Code Editor:** Click inside a VS Code editor tab, dictate a comment or text, and verify insertion at the cursor.
7. **Manual Insertion & Auto-Insert Toggle:** Uncheck **Auto-insert after transcription** on **Voice Typing**, dictate, edit text in the panel, click another app, then click **Insert Text into Target**.
8. **Cancel & Protected/Closed Window Handling:** Close a target window before clicking **Insert Text** (verify clear error while text remains in VoxType), and test **Cancel** during active processing/insertion.
