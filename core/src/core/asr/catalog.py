"""Built-in curated ASR model catalog and language definitions (English-first fast defaults)."""

from __future__ import annotations

from core.asr.base import ASRLanguageOption, ASRModelSpec

# 51 African languages + African-accented English & French supported by Sunbird SunflowerASR
SUNFLOWER_LANGUAGES: list[ASRLanguageOption] = [
    ASRLanguageOption(code="eng", label="English (African-accented)", whisper_code="en"),
    ASRLanguageOption(code="auto", label="Auto-detect"),
    ASRLanguageOption(code="swa", label="Swahili", whisper_code="sw"),
    ASRLanguageOption(code="lug", label="Luganda", whisper_code="sd"),
    ASRLanguageOption(code="ach", label="Acholi", whisper_code="su"),
    ASRLanguageOption(code="hau", label="Hausa", whisper_code="ha"),
    ASRLanguageOption(code="yor", label="Yoruba", whisper_code="yo"),
    ASRLanguageOption(code="ibo", label="Igbo"),
    ASRLanguageOption(code="zul", label="Zulu"),
    ASRLanguageOption(code="xho", label="Xhosa"),
    ASRLanguageOption(code="afr", label="Afrikaans", whisper_code="af"),
    ASRLanguageOption(code="amh", label="Amharic", whisper_code="am"),
    ASRLanguageOption(code="som", label="Somali", whisper_code="so"),
    ASRLanguageOption(code="orm", label="Oromo"),
    ASRLanguageOption(code="kin", label="Kinyarwanda"),
    ASRLanguageOption(code="run", label="Kirundi"),
    ASRLanguageOption(code="lin", label="Lingala", whisper_code="ln"),
    ASRLanguageOption(code="sna", label="Shona", whisper_code="sn"),
    ASRLanguageOption(code="tsn", label="Tswana"),
    ASRLanguageOption(code="sot", label="Sotho"),
    ASRLanguageOption(code="nde", label="Ndebele"),
    ASRLanguageOption(code="wol", label="Wolof"),
    ASRLanguageOption(code="bam", label="Bambara"),
    ASRLanguageOption(code="aka", label="Akan / Twi"),
    ASRLanguageOption(code="ewe", label="Ewe"),
    ASRLanguageOption(code="ful", label="Fulani"),
    ASRLanguageOption(code="nya", label="Chichewa"),
    ASRLanguageOption(code="bem", label="Bemba"),
    ASRLanguageOption(code="mlg", label="Malagasy", whisper_code="mg"),
    ASRLanguageOption(code="nyn", label="Runyankole"),
    ASRLanguageOption(code="cgg", label="Rukiga"),
    ASRLanguageOption(code="ttj", label="Rutooro"),
    ASRLanguageOption(code="xog", label="Lusoga"),
    ASRLanguageOption(code="myx", label="Lumasaba"),
    ASRLanguageOption(code="teo", label="Ateso"),
    ASRLanguageOption(code="lgg", label="Lugbara"),
    ASRLanguageOption(code="kik", label="Kikuyu"),
    ASRLanguageOption(code="luo", label="Luo"),
    ASRLanguageOption(code="luy", label="Luhya"),
    ASRLanguageOption(code="kln", label="Kalenjin"),
    ASRLanguageOption(code="pcm", label="Nigerian Pidgin"),
    ASRLanguageOption(code="dag", label="Dagbani"),
    ASRLanguageOption(code="dga", label="Dagaare"),
    ASRLanguageOption(code="ber", label="Berber"),
    ASRLanguageOption(code="kab", label="Kabyle"),
    ASRLanguageOption(code="kau", label="Kanuri"),
    ASRLanguageOption(code="rwm", label="Kwamba"),
    ASRLanguageOption(code="led", label="Lendu"),
    ASRLanguageOption(code="koo", label="Rukonjo"),
    ASRLanguageOption(code="ruc", label="Ruruuli"),
    ASRLanguageOption(code="kpo", label="Ikposo"),
    ASRLanguageOption(code="lth", label="Thur"),
    ASRLanguageOption(code="fra", label="French (African-accented)", whisper_code="fr"),
]

# 14 languages natively supported by CohereLabs/cohere-transcribe-2.0-nano (English first)
COHERE_NANO_LANGUAGES: list[ASRLanguageOption] = [
    ASRLanguageOption(code="en", label="English"),
    ASRLanguageOption(code="auto", label="Auto-detect"),
    ASRLanguageOption(code="fr", label="French"),
    ASRLanguageOption(code="de", label="German"),
    ASRLanguageOption(code="es", label="Spanish"),
    ASRLanguageOption(code="it", label="Italian"),
    ASRLanguageOption(code="pt", label="Portuguese"),
    ASRLanguageOption(code="nl", label="Dutch"),
    ASRLanguageOption(code="pl", label="Polish"),
    ASRLanguageOption(code="el", label="Greek"),
    ASRLanguageOption(code="ar", label="Arabic"),
    ASRLanguageOption(code="zh", label="Mandarin Chinese"),
    ASRLanguageOption(code="ja", label="Japanese"),
    ASRLanguageOption(code="ko", label="Korean"),
    ASRLanguageOption(code="vi", label="Vietnamese"),
]

ENGLISH_ONLY_LANGUAGES: list[ASRLanguageOption] = [
    ASRLanguageOption(code="en", label="English"),
]

WHISPER_COMMON_LANGUAGES: list[ASRLanguageOption] = [
    ASRLanguageOption(code="en", label="English"),
    ASRLanguageOption(code="auto", label="Auto-detect"),
    ASRLanguageOption(code="sw", label="Swahili"),
    ASRLanguageOption(code="af", label="Afrikaans"),
    ASRLanguageOption(code="yo", label="Yoruba"),
    ASRLanguageOption(code="ha", label="Hausa"),
    ASRLanguageOption(code="am", label="Amharic"),
    ASRLanguageOption(code="so", label="Somali"),
    ASRLanguageOption(code="sn", label="Shona"),
    ASRLanguageOption(code="fr", label="French"),
    ASRLanguageOption(code="de", label="German"),
    ASRLanguageOption(code="es", label="Spanish"),
    ASRLanguageOption(code="pt", label="Portuguese"),
    ASRLanguageOption(code="it", label="Italian"),
    ASRLanguageOption(code="nl", label="Dutch"),
    ASRLanguageOption(code="pl", label="Polish"),
    ASRLanguageOption(code="ar", label="Arabic"),
    ASRLanguageOption(code="zh", label="Chinese"),
    ASRLanguageOption(code="ja", label="Japanese"),
    ASRLanguageOption(code="ko", label="Korean"),
]


def default_builtin_models() -> list[ASRModelSpec]:
    """Return the default modular ASR model catalog ordered by CPU readiness & use case."""
    return [
        ASRModelSpec(
            id="cohere-transcribe-2-nano",
            name="Cohere Transcribe 2.0 Nano",
            repo_id="CohereLabs/cohere-transcribe-2.0-nano",
            backend="cohere_transcribe",
            use_case="Fast English & European (14)",
            description=(
                "Compact 450M FastConformer ASR model kept hot in RAM (~0.6s warm on CPU) "
                "with clean/verbatim dictation modes across English & 13 European/global langs."
            ),
            size_label="450M · ~870 MB · FastConformer",
            homepage_url="https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano",
            supports_auto_language=True,
            default_language="en",
            languages=list(COHERE_NANO_LANGUAGES),
            supports_transcript_mode=True,
            default_transcript_mode="clean",
            requires_hf_auth=False,
            recommended=True,
        ),
        ASRModelSpec(
            id="distil-small-en",
            name="Distil-Whisper Small · English",
            repo_id="Systran/faster-distil-whisper-small.en",
            backend="faster_whisper",
            use_case="Ultra-Fast English CPU",
            description=(
                "Distilled 166M CTranslate2 INT8 English-only ASR (~170 MB). "
                "Sub-second accurate English dictation on laptop CPUs."
            ),
            size_label="166M · ~170 MB · CTranslate2 INT8",
            homepage_url="https://huggingface.co/Systran/faster-distil-whisper-small.en",
            supports_auto_language=False,
            default_language="en",
            languages=list(ENGLISH_ONLY_LANGUAGES),
            supports_transcript_mode=False,
            compute_type="int8",
            requires_hf_auth=False,
            recommended=True,
        ),
        ASRModelSpec(
            id="sunflower-51-fast",
            name="Sunflower ASR 51 · Fast CPU",
            repo_id="Sunbird/faster-whisper-51-african-languages",
            backend="faster_whisper",
            use_case="African Languages (51) · Fast CPU",
            description=(
                "Official CTranslate2 INT8 build of Sunbird Sunflower ASR for high-accuracy "
                "local CPU transcription across 51 African languages + African-accented English."
            ),
            size_label="CTranslate2 INT8 · 51 African langs",
            homepage_url="https://huggingface.co/Sunbird/faster-whisper-51-african-languages",
            supports_auto_language=False,
            default_language="eng",
            languages=[lang for lang in SUNFLOWER_LANGUAGES if lang.code != "auto"],
            supports_transcript_mode=False,
            compute_type="int8",
            requires_hf_auth=False,
            recommended=True,
        ),
        ASRModelSpec(
            id="whisper-small",
            name="Whisper Small · Fast CPU",
            repo_id="Systran/faster-whisper-small",
            backend="faster_whisper",
            use_case="Compact Multilingual (99)",
            description=(
                "Lightweight 244M CTranslate2 INT8 Whisper checkpoint for fast local CPU "
                "transcription across English and 99 languages."
            ),
            size_label="244M · ~250 MB · CTranslate2 INT8",
            homepage_url="https://huggingface.co/Systran/faster-whisper-small",
            supports_auto_language=True,
            default_language="en",
            languages=list(WHISPER_COMMON_LANGUAGES),
            supports_transcript_mode=False,
            compute_type="int8",
            requires_hf_auth=False,
            recommended=False,
        ),
        ASRModelSpec(
            id="sunflower-51",
            name="Sunflower ASR 51 · Full PyTorch",
            repo_id="Sunbird/SunflowerASR-51-african-languages",
            backend="sunflower_whisper",
            use_case="African Languages (51) · GPU / Full",
            description=(
                "Full PyTorch Whisper-v3 checkpoint (~3.4 GB) of Sunbird's GRPO-tuned "
                "Sunflower ASR. Best on GPU; use Sunflower ASR 51 · Fast CPU on laptop CPUs."
            ),
            size_label="1.55B · ~3.4 GB · PyTorch",
            homepage_url="https://huggingface.co/Sunbird/SunflowerASR-51-african-languages",
            supports_auto_language=True,
            default_language="eng",
            languages=list(SUNFLOWER_LANGUAGES),
            supports_transcript_mode=False,
            requires_hf_auth=False,
            recommended=False,
        ),
    ]
