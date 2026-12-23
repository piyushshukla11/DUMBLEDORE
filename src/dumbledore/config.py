from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

DEFAULT_MODEL = "qwen2.5:7b"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_VISION_MODEL = "qwen2.5vl:7b"
DEFAULT_BASE_URL = "http://localhost:11434/v1"


def default_data_dir() -> Path:
    return Path.home() / ".local" / "share" / "dumbledore"


def default_config_file() -> Path:
    return Path.home() / ".config" / "dumbledore" / "config.toml"


def default_allowed_roots() -> list[Path]:
    cwd = Path.cwd().resolve()
    home = Path.home().resolve()
    if cwd == home or cwd == Path("/"):
        return []
    return [cwd]


class Settings(BaseModel):
    model: str = DEFAULT_MODEL
    embed_model: str = DEFAULT_EMBED_MODEL
    base_url: str = DEFAULT_BASE_URL
    backend: Literal["ollama", "openai"] = "ollama"
    # Optional small, fast model that answers first; `model` is the stronger one it hands
    # hard tasks to. `fast_base_url` is for a model served somewhere else (default: same).
    fast_model: str | None = None
    fast_base_url: str | None = None
    # Tiny model (for example qwen2.5:0.5b) for greetings and thanks in voice only. Anything
    # else, and any doubt, goes to `model`.
    chat_model: str | None = None
    # Shell commands and every tool by voice (as `voice listen --allow-actions`). Each
    # action is still asked aloud, twice for anything that may not be undoable.
    voice_allow_actions: bool = False
    # Spoken requests: questions get a model with no tools, tasks one forced tool call,
    # and only the rest the full agent. `brain_model` is the model for those two jobs
    # (unset: `model`); a small one such as qwen2.5:0.5b suits a laptop with no GPU.
    voice_router: bool = True
    brain_model: str | None = None
    # The model that turns a spoken task into one tool call, when it should not be the
    # brain: a model trained only on that job (training/make_router_data.py) picks tools
    # well but may answer questions worse, so questions stay with brain_model.
    router_model: str | None = None
    # "short" for a router model trained on the job: a 150-token prompt instead of the
    # full tool descriptions.
    router_prompt: Literal["full", "short"] = "full"
    data_dir: Path = Field(default_factory=default_data_dir)
    config_file: Path = Field(default_factory=default_config_file)
    allowed_roots: list[Path] = Field(default_factory=default_allowed_roots)
    auto_run_safe: bool = False
    # Local models on a CPU can take minutes before the first word, so this is a safety net
    # for a hung server, not a speed limit.
    timeout: float = Field(default=300.0, gt=0)
    screen_capture: bool = False
    # Watch the screen while voice runs: a short description each time it changes, kept
    # in memory only, so "what just happened on my screen" can be answered.
    screen_watch: bool = False
    screen_watch_seconds: float = Field(default=20.0, ge=5.0, le=600.0)
    plugins_dir: Path | None = None
    test_command: str | None = None
    memory_enabled: bool = True
    record_traces: bool = False
    wake_model: Path | None = None
    wake_word: str = "hey_jarvis"
    wake_threshold: float = Field(default=0.5, gt=0, le=1)
    whisper_model: str = "base.en"
    # Names speech to text should expect (a hint, not a limit). Measured on test speech
    # with base.en: word errors 6% without, 4% with the default list.
    speech_words: list[str] = Field(
        default_factory=lambda: [
            "Dumbledore",
            "Brave",
            "Chromium",
            "YouTube",
            "Spotify",
            "Google",
        ]
    )
    # Which microphone to record from: part of its name from `dumbledore voice devices`
    # (for example "Digital Microphone"), or unset for the system default.
    mic_device: str | None = None
    # "word": a trained wake word (default "hey jarvis"). "name": say a name such as
    # "Dumbledore"; speech is turned into text on this machine to catch it.
    wake_mode: Literal["word", "name"] = "word"
    wake_name: str = Field(default="dumbledore", min_length=3, max_length=30)
    # The speech model that listens for the name. Unset, it is the same as whisper_model
    # and one loaded model does both jobs, so the request is not transcribed twice.
    name_wake_model: str | None = None
    # Show the purple orb while listening, thinking and speaking (needs quickshell).
    orb: bool = True
    # After the wake word, keep listening (and keep the orb on screen) until told to go
    # away ("thank you", "that's all"...). Turn off to go back to a short follow-up window.
    stay_active: bool = True
    # With stay_active: stop after this many minutes with nothing said (0 = never).
    session_timeout_minutes: float = Field(default=0.0, ge=0, le=1440)
    # When a voice is enrolled (`dumbledore voice enroll`), only that voice may give requests.
    voice_lock: bool = True
    voice_match_threshold: float = Field(default=0.70, ge=0.2, le=0.95)
    speak_replies: bool = False
    piper_model: Path | None = None
    silence_ms: int = Field(default=700, ge=200, le=5000)
    max_listen_seconds: float = Field(default=20.0, gt=1, le=120)
    # After an answer, keep listening this long for a follow-up without the wake word.
    follow_up_seconds: float = Field(default=6.0, ge=0, le=30)
    # Say "one moment" when an answer takes longer than this (0 = never).
    ack_after_seconds: float = Field(default=1.5, ge=0, le=30)
    # Start loading the model when the wake word is heard, and keep it loaded this long (0 = off).
    keep_model_loaded_minutes: float = Field(default=30.0, ge=0, le=1440)
    desktop_control: bool = False
    desktop_max_actions: int = Field(default=20, ge=1, le=200)
    desktop_countdown: float = Field(default=3.0, ge=0, le=30)
    vision_model: str = DEFAULT_VISION_MODEL
    context_tokens: int = Field(default=6000, ge=500)
    # The model server's window. Tool output is shortened so a request fits in it; a server
    # drops what does not fit without saying so. 4096 is Ollama's default; 0 turns this off.
    context_window: int = Field(default=4096, ge=0)
    # Let the model server force every step to name a real tool with valid arguments.
    constrain_tools: bool = True
    # Answer plain requests ("git status", "ls", "read x.py") without asking the model.
    fast_paths: bool = True
    # Websites the assistant can open by name (added to the built-in ones) and extra domains
    # that open without asking. Anything else asks first.
    site_shortcuts: dict[str, str] = Field(default_factory=dict)
    trusted_sites: list[str] = Field(default_factory=list)
    # Programs, beyond the everyday ones, that open by name without asking.
    trusted_apps: list[str] = Field(default_factory=list)
    # Short sounds when it hears you and when something fails (voice only).
    voice_sounds: bool = True
    # Sampling temperature for the agent (low = steady tool calls) and the most tokens one
    # reply may use. None for the temperature means the server's own default.
    temperature: float | None = Field(default=0.2, ge=0, le=2)
    max_reply_tokens: int = Field(default=2048, ge=64)

    @field_validator("base_url")
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")

    @field_validator("fast_base_url")
    @classmethod
    def _strip_fast_slash(cls, value: str | None) -> str | None:
        return value.rstrip("/") if value else None

    @field_validator(
        "fast_model",
        "chat_model",
        "brain_model",
        "router_model",
        "name_wake_model",
        mode="before",
    )
    @classmethod
    def _blank_fast_model(cls, value: str | None) -> str | None:
        return value or None

    @field_validator("plugins_dir", mode="before")
    @classmethod
    def _expand_plugins(cls, value: str | Path | None) -> Path | None:
        return Path(value).expanduser() if value else None

    @property
    def name_listener_model(self) -> str:
        return self.name_wake_model or self.whisper_model

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def plugin_folder(self) -> Path:
        return self.plugins_dir or (self.config_file.parent / "plugins")

    @field_validator("piper_model", "wake_model", mode="before")
    @classmethod
    def _expand_model(cls, value: str | Path | None) -> Path | None:
        return Path(value).expanduser() if value else None

    @field_validator("data_dir", "config_file", mode="before")
    @classmethod
    def _expand_path(cls, value: str | Path) -> Path:
        return Path(value).expanduser()

    @field_validator("allowed_roots", mode="before")
    @classmethod
    def _normalize_roots(cls, value: list[str | Path] | str) -> list[Path]:
        if isinstance(value, str):
            parts = [p for p in value.split(os.pathsep) if p]
            return [Path(p).expanduser().resolve() for p in parts]
        return [Path(p).expanduser().resolve() for p in value]


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    # Allow either flat top-level keys or a [dumbledore] section.
    if isinstance(raw.get("dumbledore"), dict):
        nested = dict(raw["dumbledore"])
        for key, value in raw.items():
            if key != "dumbledore" and key not in nested:
                nested[key] = value
        return nested
    return raw


def load_settings(config_file: Path | None = None) -> Settings:
    env_config = os.environ.get("DUMBLEDORE_CONFIG_FILE")
    resolved_config = (
        Path(config_file).expanduser()
        if config_file is not None
        else Path(env_config).expanduser()
        if env_config
        else default_config_file()
    )

    values: dict[str, Any] = _read_toml(resolved_config)
    values["config_file"] = resolved_config

    env_map = {
        "DUMBLEDORE_MODEL": "model",
        "DUMBLEDORE_EMBED_MODEL": "embed_model",
        "DUMBLEDORE_BASE_URL": "base_url",
        "DUMBLEDORE_BACKEND": "backend",
        "DUMBLEDORE_FAST_MODEL": "fast_model",
        "DUMBLEDORE_FAST_BASE_URL": "fast_base_url",
        "DUMBLEDORE_CHAT_MODEL": "chat_model",
        "DUMBLEDORE_BRAIN_MODEL": "brain_model",
        "DUMBLEDORE_VOICE_ROUTER": "voice_router",
        "DUMBLEDORE_VOICE_ALLOW_ACTIONS": "voice_allow_actions",
        "DUMBLEDORE_DATA_DIR": "data_dir",
        "DUMBLEDORE_ALLOWED_ROOTS": "allowed_roots",
        "DUMBLEDORE_AUTO_RUN_SAFE": "auto_run_safe",
        "DUMBLEDORE_TIMEOUT": "timeout",
        "DUMBLEDORE_CONTEXT_TOKENS": "context_tokens",
        "DUMBLEDORE_CONTEXT_WINDOW": "context_window",
        "DUMBLEDORE_CONSTRAIN_TOOLS": "constrain_tools",
        "DUMBLEDORE_FAST_PATHS": "fast_paths",
        "DUMBLEDORE_VOICE_SOUNDS": "voice_sounds",
        "DUMBLEDORE_TEMPERATURE": "temperature",
        "DUMBLEDORE_MAX_REPLY_TOKENS": "max_reply_tokens",
        "DUMBLEDORE_SCREEN_CAPTURE": "screen_capture",
        "DUMBLEDORE_SCREEN_WATCH": "screen_watch",
        "DUMBLEDORE_SCREEN_WATCH_SECONDS": "screen_watch_seconds",
        "DUMBLEDORE_VISION_MODEL": "vision_model",
        "DUMBLEDORE_PLUGINS_DIR": "plugins_dir",
        "DUMBLEDORE_TEST_COMMAND": "test_command",
        "DUMBLEDORE_MEMORY": "memory_enabled",
        "DUMBLEDORE_TRACES": "record_traces",
        "DUMBLEDORE_WAKE_MODEL": "wake_model",
        "DUMBLEDORE_WAKE_WORD": "wake_word",
        "DUMBLEDORE_WAKE_THRESHOLD": "wake_threshold",
        "DUMBLEDORE_WHISPER_MODEL": "whisper_model",
        "DUMBLEDORE_MIC_DEVICE": "mic_device",
        "DUMBLEDORE_ROUTER_MODEL": "router_model",
        "DUMBLEDORE_ROUTER_PROMPT": "router_prompt",
        "DUMBLEDORE_WAKE_MODE": "wake_mode",
        "DUMBLEDORE_WAKE_NAME": "wake_name",
        "DUMBLEDORE_NAME_WAKE_MODEL": "name_wake_model",
        "DUMBLEDORE_ORB": "orb",
        "DUMBLEDORE_STAY_ACTIVE": "stay_active",
        "DUMBLEDORE_SESSION_TIMEOUT_MINUTES": "session_timeout_minutes",
        "DUMBLEDORE_VOICE_LOCK": "voice_lock",
        "DUMBLEDORE_VOICE_MATCH_THRESHOLD": "voice_match_threshold",
        "DUMBLEDORE_SPEAK_REPLIES": "speak_replies",
        "DUMBLEDORE_PIPER_MODEL": "piper_model",
        "DUMBLEDORE_SILENCE_MS": "silence_ms",
        "DUMBLEDORE_MAX_LISTEN_SECONDS": "max_listen_seconds",
        "DUMBLEDORE_FOLLOW_UP_SECONDS": "follow_up_seconds",
        "DUMBLEDORE_ACK_AFTER_SECONDS": "ack_after_seconds",
        "DUMBLEDORE_KEEP_MODEL_LOADED_MINUTES": "keep_model_loaded_minutes",
        "DUMBLEDORE_DESKTOP_CONTROL": "desktop_control",
        "DUMBLEDORE_DESKTOP_MAX_ACTIONS": "desktop_max_actions",
        "DUMBLEDORE_DESKTOP_COUNTDOWN": "desktop_countdown",
    }
    for env_key, field_name in env_map.items():
        env_val = os.environ.get(env_key)
        if env_val is not None and env_val != "":
            values[field_name] = env_val

    return Settings(**values)
