"""Language normalization, priority language registry, and display formatting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class LanguageInfo:
    """Metadata for a Whisper-supported spoken language."""

    code: str
    name: str
    native_name: str
    is_priority: bool = False

    @property
    def display_label(self) -> str:
        if self.native_name and self.native_name != self.name:
            return f"{self.name} — {self.native_name} ({self.code})"
        return f"{self.name} ({self.code})"


PRIORITY_LANGUAGES: tuple[LanguageInfo, ...] = (
    LanguageInfo(code="en", name="English", native_name="English", is_priority=True),
    LanguageInfo(code="te", name="Telugu", native_name="తెలుగు", is_priority=True),
    LanguageInfo(code="hi", name="Hindi", native_name="हिन्दी", is_priority=True),
)

EXTENDED_LANGUAGES: tuple[LanguageInfo, ...] = (
    LanguageInfo(code="ta", name="Tamil", native_name="தமிழ்"),
    LanguageInfo(code="kn", name="Kannada", native_name="ಕನ್ನಡ"),
    LanguageInfo(code="ml", name="Malayalam", native_name="മലയാളം"),
    LanguageInfo(code="mr", name="Marathi", native_name="मराठी"),
    LanguageInfo(code="bn", name="Bengali", native_name="বাংলা"),
    LanguageInfo(code="gu", name="Gujarati", native_name="ગુજરાતી"),
    LanguageInfo(code="pa", name="Punjabi", native_name="ਪੰਜਾਬੀ"),
    LanguageInfo(code="ur", name="Urdu", native_name="اردو"),
    LanguageInfo(code="es", name="Spanish", native_name="Español"),
    LanguageInfo(code="fr", name="French", native_name="Français"),
    LanguageInfo(code="de", name="German", native_name="Deutsch"),
    LanguageInfo(code="ja", name="Japanese", native_name="日本語"),
    LanguageInfo(code="ko", name="Korean", native_name="한국어"),
    LanguageInfo(code="zh", name="Chinese", native_name="中文"),
)

_LANGUAGE_BY_CODE: Dict[str, LanguageInfo] = {
    lang.code: lang for lang in (*PRIORITY_LANGUAGES, *EXTENDED_LANGUAGES)
}

_ALIASES: Dict[str, str] = {
    "auto": "auto",
    "auto-detect": "auto",
    "english": "en",
    "telugu": "te",
    "hindi": "hi",
    "tamil": "ta",
    "kannada": "kn",
    "malayalam": "ml",
    "marathi": "mr",
    "bengali": "bn",
    "gujarati": "gu",
    "punjabi": "pa",
    "urdu": "ur",
}


class LanguageDetector:
    """Resolves manual/auto/override language settings and formats detected labels."""

    @staticmethod
    def list_supported_languages() -> List[LanguageInfo]:
        """Return priority languages followed by common multilingual options."""
        return list((*PRIORITY_LANGUAGES, *EXTENDED_LANGUAGES))

    @staticmethod
    def normalize_language_code(selection: Optional[str]) -> Optional[str]:
        """Return a Whisper ISO code, or `None` when automatic detection is requested."""
        if selection is None:
            return None
        cleaned = selection.strip().lower()
        if not cleaned or cleaned in ("auto", "auto-detect"):
            return None
        if cleaned in _ALIASES:
            mapped = _ALIASES[cleaned]
            return None if mapped == "auto" else mapped
        return cleaned

    @classmethod
    def resolve_task_language(
        cls,
        configured_language: str = "auto",
        override_language: Optional[str] = None,
    ) -> tuple[Optional[str], str]:
        """Determine the target Whisper language parameter and selection mode.

        Returns `(whisper_language_or_None, mode)` where `mode` is `"auto"`,
        `"manual"`, or `"override"`. Never forces English unless selected.
        """
        if override_language is not None and override_language.strip():
            norm_override = cls.normalize_language_code(override_language)
            if norm_override is None:
                return None, "auto"
            return norm_override, "override"

        norm_cfg = cls.normalize_language_code(configured_language)
        if norm_cfg is None:
            return None, "auto"
        return norm_cfg, "manual"

    @staticmethod
    def get_language_info(code: Optional[str]) -> Optional[LanguageInfo]:
        if not code:
            return None
        return _LANGUAGE_BY_CODE.get(code.strip().lower())

    @classmethod
    def format_detected_language(
        cls,
        code: Optional[str],
        probability: Optional[float] = None,
        mode: str = "auto",
    ) -> str:
        """Build a readable Unicode display label for the detected/selected language."""
        if not code or code == "unknown":
            return "Unknown"
        norm = code.strip().lower()
        info = cls.get_language_info(norm)
        base = info.display_label if info else norm.upper()
        parts = [base]
        if probability is not None and probability > 0.0 and mode == "auto":
            parts.append(f"{probability * 100:.0f}%")
        elif mode in ("manual", "override"):
            parts.append(mode)
        return " • ".join(parts)
