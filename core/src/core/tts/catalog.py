"""Curated local TTS model catalog featuring AfriSpeech/africa-tts (92 African langs + English)."""

from __future__ import annotations

from core.tts.base import TTSLanguageOption, TTSModelSpec

# Curated core languages from AfriSpeech/africa-tts (92 African languages + English;
# users can also pass any of the 92 ISO/africa-g2p language codes directly).
AFRICA_TTS_LANGUAGES: list[TTSLanguageOption] = [
    TTSLanguageOption(code="en", label="English", region="Global / Africa"),
    TTSLanguageOption(code="swh", label="Swahili", region="East Africa"),
    TTSLanguageOption(code="twi", label="Twi / Akan", region="West Africa"),
    TTSLanguageOption(code="yor", label="Yoruba", region="West Africa"),
    TTSLanguageOption(code="hau", label="Hausa", region="West Africa"),
    TTSLanguageOption(code="ibo", label="Igbo", region="West Africa"),
    TTSLanguageOption(code="zul", label="Zulu", region="Southern Africa"),
    TTSLanguageOption(code="xho", label="Xhosa", region="Southern Africa"),
    TTSLanguageOption(code="lug", label="Luganda", region="East Africa"),
    TTSLanguageOption(code="amh", label="Amharic", region="Horn of Africa"),
    TTSLanguageOption(code="kin", label="Kinyarwanda", region="East Africa"),
    TTSLanguageOption(code="run", label="Kirundi", region="East Africa"),
    TTSLanguageOption(code="sna", label="Shona", region="Southern Africa"),
    TTSLanguageOption(code="lin", label="Lingala", region="Central Africa"),
    TTSLanguageOption(code="nso", label="Sepedi", region="Southern Africa"),
    TTSLanguageOption(code="ssw", label="Swati", region="Southern Africa"),
    TTSLanguageOption(code="ven", label="Venda", region="Southern Africa"),
    TTSLanguageOption(code="tso", label="Changana", region="Southern Africa"),
    TTSLanguageOption(code="wol", label="Wolof", region="West Africa"),
    TTSLanguageOption(code="ewe", label="Ewe", region="West Africa"),
    TTSLanguageOption(code="fon", label="Fon", region="West Africa"),
    TTSLanguageOption(code="fat", label="Fante", region="West Africa"),
    TTSLanguageOption(code="gaa", label="Ga", region="West Africa"),
    TTSLanguageOption(code="kri", label="Krio", region="West Africa"),
    TTSLanguageOption(code="nya", label="Cinyanja / Chichewa", region="Southern Africa"),
    TTSLanguageOption(code="bem", label="Cibemba", region="Southern Africa"),
    TTSLanguageOption(code="mlg", label="Malagasy", region="Southern Africa"),
    TTSLanguageOption(code="kik", label="Kikuyu", region="East Africa"),
    TTSLanguageOption(code="tir", label="Tigrinya", region="Horn of Africa"),
    TTSLanguageOption(code="kab", label="Kabyle", region="North Africa"),
    TTSLanguageOption(code="dga", label="Dagaare", region="West Africa"),
    TTSLanguageOption(code="bin", label="Edo", region="West Africa"),
    TTSLanguageOption(code="tiv", label="Tiv", region="West Africa"),
    TTSLanguageOption(code="din", label="Dinka", region="East Africa"),
]


def default_builtin_tts_models() -> list[TTSModelSpec]:
    """Return built-in modular TTS models ordered for fast real-time local CPU synthesis."""
    return [
        TTSModelSpec(
            id="africa-tts",
            name="Africa TTS · Real-Time",
            repo_id="AfriSpeech/africa-tts",
            model_variant="africa-tts",
            backend="africa_tts",
            use_case="Real-Time Neural · 92 African Langs + EN",
            description=(
                "AfriSpeech Pocket-TTS FlowLM (440 MB) with true 80ms frame streaming "
                "(~220ms TTFA, 2× faster than real-time on CPU), 92 African languages + English, "
                "and 3–10s zero-shot voice cloning."
            ),
            size_label="440 MB · 24 kHz · ~220ms TTFA",
            homepage_url="https://huggingface.co/AfriSpeech/africa-tts",
            sample_rate=24000,
            default_language="en",
            languages=list(AFRICA_TTS_LANGUAGES),
            supports_voice_cloning=True,
            supports_streaming=True,
            recommended=True,
        ),
        TTSModelSpec(
            id="pocket-tts-18m",
            name="Pocket TTS 18M · Ultra-Fast EN",
            repo_id="kyutai/pocket-tts-without-voice-cloning",
            model_variant="english_18m_2026-10",
            backend="pocket_tts",
            use_case="Ultra-Fast Neural English (~36 MB)",
            description=(
                "Kyutai's tiny 18.2M parameter drifting FlowLM English voice built into "
                "pocket-tts (~36 MB weights, sub-150ms TTFA, 4–5× faster than real time on CPU)."
            ),
            size_label="18M · ~36 MB · 24 kHz",
            homepage_url="https://huggingface.co/kyutai/pocket-tts-without-voice-cloning",
            sample_rate=24000,
            default_language="en",
            languages=[TTSLanguageOption(code="en", label="English", region="Global")],
            supports_voice_cloning=False,
            supports_streaming=True,
            recommended=True,
        ),
        TTSModelSpec(
            id="espeak-instant",
            name="eSpeak-NG · Instant Zero-Load",
            repo_id="local/espeak-ng",
            model_variant="en-us",
            backend="espeak_instant",
            use_case="Instant ~50ms · 0 MB RAM",
            description=(
                "Zero-load native system speech synthesizer (~50ms TTFA, 0 MB RAM, always ready "
                "immediately without downloads or warmup) across English, Swahili, and 100+ langs."
            ),
            size_label="0 MB · 22 kHz · ~50ms TTFA",
            homepage_url=None,
            sample_rate=22050,
            default_language="en",
            languages=[
                TTSLanguageOption(code="en", label="English (US)", region="Global"),
                TTSLanguageOption(code="en-gb", label="English (UK)", region="Global"),
                TTSLanguageOption(code="sw", label="Swahili", region="East Africa"),
                TTSLanguageOption(code="af", label="Afrikaans", region="Southern Africa"),
                TTSLanguageOption(code="fr", label="French", region="Global"),
                TTSLanguageOption(code="de", label="German", region="Global"),
                TTSLanguageOption(code="es", label="Spanish", region="Global"),
                TTSLanguageOption(code="pt", label="Portuguese", region="Global"),
            ],
            supports_voice_cloning=False,
            supports_streaming=True,
            recommended=False,
        ),
    ]
