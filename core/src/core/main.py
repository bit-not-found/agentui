"""FastAPI application entrypoint for Local Agent Core."""

from __future__ import annotations

import hmac
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from core import __version__
from core.agent.approvals import ApprovalManager
from core.agent.loop import RunManager
from core.agent.resources import read_available_memory_mb
from core.api.asr import openai_audio_router
from core.api.asr import router as asr_router
from core.api.chat import router as chat_router
from core.api.files import router as files_router
from core.api.memory import router as memory_router
from core.api.models import router as models_router
from core.api.skills import router as skills_router
from core.api.templates import router as templates_router
from core.api.tools import router as tools_router
from core.api.tts import openai_tts_router
from core.api.tts import router as tts_router
from core.asr.service import ASRService
from core.config import Settings, get_settings
from core.files.pdf_studio import PdfStudyStore
from core.files.storage import FileStore
from core.llm.models import ModelManager
from core.llm.ollama import OllamaClient
from core.memory.council_memory import CouncilMemberMemoryPool
from core.memory.encoder import HybridLatentEncoder
from core.memory.store import MemoryStore
from core.rag.crawler import WebCrawler
from core.rag.retriever import WebRagStore
from core.rag.search import WebSearchClient
from core.skills.runtime import SkillRegistry, register_skill_tools
from core.store.db import Database
from core.store.repo import Repository
from core.templates.registry import MarkdownTemplateRegistry
from core.tools.council import register_council_tool
from core.tools.documents import register_document_tools
from core.tools.media_curator import MediaCuratorClient, register_media_curator_tools
from core.tools.native import register_native_tools
from core.tools.registry import ToolRegistry
from core.tools.research import register_research_tool
from core.tools.todo import register_todo_tools
from core.tts.service import TTSService

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Keep httpx quiet at INFO so request URLs/bodies are not noisily logged.
    logging.getLogger("httpx").setLevel(logging.WARNING)


def create_app(
    *,
    settings: Settings | None = None,
    ollama_client: OllamaClient | None = None,
    search_client: WebSearchClient | None = None,
    crawler: WebCrawler | None = None,
    media_client: MediaCuratorClient | None = None,
    asr_service: ASRService | None = None,
    tts_service: TTSService | None = None,
    register_default_tools: bool = True,
) -> FastAPI:
    """Create and wire the FastAPI application.

    Accepts optional overrides for deterministic testing.
    """
    cfg = settings or get_settings()
    _configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        db = Database(cfg.db_path)
        await db.open()
        repo = Repository(db)
        orphaned = await repo.fail_orphaned_running_runs()
        if orphaned:
            logging.getLogger(__name__).info(
                "Recovered %d orphaned running run(s) from prior process",
                orphaned,
            )
        purged_inc = await repo.purge_incognito_conversations()
        if purged_inc:
            logging.getLogger(__name__).info(
                "Purged %d ephemeral incognito conversation(s) on startup",
                purged_inc,
            )
        await repo.ensure_default_preset(
            default_model=cfg.default_model,
            default_num_ctx=cfg.default_num_ctx,
            default_keep_alive=cfg.default_keep_alive,
            default_max_steps=cfg.default_max_steps,
        )

        rag_store = WebRagStore(db)
        ollama = ollama_client or OllamaClient(base_url=cfg.ollama_url)
        latent_encoder = HybridLatentEncoder(
            ollama=ollama if cfg.embedding_model else None,
            embedding_model=cfg.embedding_model,
        )
        memory_store = MemoryStore(
            db,
            knowledge_dir=cfg.resolved_knowledge_dir,
            encoder=latent_encoder,
        )
        council_memory_pool = CouncilMemberMemoryPool(
            cfg.resolved_council_memory_dir,
            encoder=latent_encoder,
        )
        model_manager = ModelManager(ollama)
        active_search_client = search_client or WebSearchClient(
            searxng_url=cfg.searxng_url,
            timeout_seconds=cfg.web_fetch_timeout_seconds,
        )
        web_crawler = crawler or WebCrawler(
            crawl4ai_url=cfg.crawl4ai_url,
            crawl4ai_api_token=cfg.crawl4ai_api_token,
            timeout_seconds=cfg.web_fetch_timeout_seconds,
        )
        registry = ToolRegistry()
        file_store = FileStore(db, cfg.resolved_files_dir, max_upload_mb=cfg.max_upload_mb)
        pdf_study_store = PdfStudyStore(db)
        skills_state_path = cfg.db_path.expanduser().resolve().parent / "skills_state.json"
        skill_registry = SkillRegistry(cfg.skills_dirs, state_path=skills_state_path)
        active_media_client: MediaCuratorClient | None = media_client
        if register_default_tools:
            register_native_tools(
                registry,
                settings=cfg,
                rag_store=rag_store,
                memory_store=memory_store,
                search_client=active_search_client,
                crawler=web_crawler,
            )
            register_research_tool(
                registry,
                settings=cfg,
                rag_store=rag_store,
                memory_store=memory_store,
                search_client=active_search_client,
                crawler=web_crawler,
            )
            register_document_tools(registry, file_store=file_store)
            register_todo_tools(registry, repo=repo)
            register_council_tool(
                registry,
                settings=cfg,
                ollama=ollama,
                model_manager=model_manager,
                search_client=active_search_client,
                crawler=web_crawler,
                council_memory_pool=council_memory_pool,
            )
            register_skill_tools(registry, skill_registry)
            if skill_registry.get("media-curator") is not None or media_client is not None:
                active_media_client = register_media_curator_tools(
                    registry,
                    settings=cfg,
                    memory_store=memory_store,
                    crawler=web_crawler,
                    search_client=search_client,
                    media_client=media_client,
                )
        approvals = ApprovalManager()
        avail_ram_mb = read_available_memory_mb()
        ram_ok_for_preload = (
            not cfg.cooperative_ram_shedding or avail_ram_mb is None or avail_ram_mb >= 5500
        )
        if not ram_ok_for_preload and not os.environ.get("PYTEST_CURRENT_TEST"):
            logging.getLogger(__name__).info(
                "Skipping heavy startup ASR/TTS preload (MemAvailable=%sMB < 5500MB); "
                "models will load cleanly on demand",
                avail_ram_mb,
            )
        effective_asr_preload = (
            cfg.asr_preload_on_startup
            and ram_ok_for_preload
            and not os.environ.get("PYTEST_CURRENT_TEST")
        )
        active_asr_service = asr_service or ASRService(
            default_model_id=cfg.asr_default_model,
            device=cfg.asr_device,
            cpu_threads=cfg.asr_cpu_threads,
            cpu_int8=cfg.asr_cpu_int8,
            preload_on_startup=effective_asr_preload,
            keep_alive_seconds=cfg.asr_keep_alive_seconds,
            max_audio_mb=cfg.asr_max_audio_mb,
            max_duration_seconds=cfg.asr_max_duration_seconds,
            max_loaded_models=cfg.asr_max_loaded_models,
            cache_dir=cfg.asr_cache_dir,
            hf_token=cfg.hf_token,
            models_path=cfg.resolved_asr_models_path,
            state_path=cfg.resolved_asr_state_path,
        )
        await active_asr_service.start()
        effective_tts_preload = (
            cfg.tts_preload_on_startup
            and ram_ok_for_preload
            and not os.environ.get("PYTEST_CURRENT_TEST")
        )
        active_tts_service = tts_service or TTSService(
            default_model_id=cfg.tts_default_model,
            device=cfg.tts_device,
            cpu_threads=cfg.tts_cpu_threads,
            quantize=cfg.tts_quantize,
            preload_on_startup=effective_tts_preload,
            keep_alive_seconds=cfg.tts_keep_alive_seconds,
            max_loaded_models=cfg.tts_max_loaded_models,
            cache_dir=cfg.tts_cache_dir,
            hf_token=cfg.hf_token,
            models_path=cfg.resolved_tts_models_path,
            state_path=cfg.resolved_tts_state_path,
            voices_dir=cfg.resolved_tts_voices_dir,
        )
        await active_tts_service.start()
        run_manager = RunManager(
            settings=cfg,
            repo=repo,
            ollama=ollama,
            model_manager=model_manager,
            registry=registry,
            approvals=approvals,
            memory_store=memory_store,
            skill_registry=skill_registry,
            file_store=file_store,
            asr_service=active_asr_service,
            tts_service=active_tts_service,
        )

        app.state.settings = cfg
        app.state.db = db
        app.state.repo = repo
        app.state.rag_store = rag_store
        app.state.memory_store = memory_store
        app.state.council_memory_pool = council_memory_pool
        app.state.crawler = web_crawler
        app.state.ollama = ollama
        app.state.model_manager = model_manager
        app.state.registry = registry
        app.state.skill_registry = skill_registry
        app.state.template_registry = MarkdownTemplateRegistry(cfg.templates_dir)
        app.state.file_store = file_store
        app.state.pdf_study_store = pdf_study_store
        app.state.media_client = active_media_client
        app.state.asr_service = active_asr_service
        app.state.tts_service = active_tts_service
        app.state.approvals = approvals
        app.state.run_manager = run_manager

        try:
            yield
        finally:
            await run_manager.cancel_all()
            await repo.purge_incognito_conversations()
            await file_store.purge_incognito_files()
            if ollama_client is None:
                await ollama.aclose()
            if media_client is None and active_media_client is not None:
                await active_media_client.aclose()
            if asr_service is None:
                await active_asr_service.close()
            if tts_service is None:
                await active_tts_service.close()
            await council_memory_pool.close_all()
            await db.close()

    app = FastAPI(
        title="Local Agent Core",
        version=__version__,
        lifespan=lifespan,
    )

    if cfg.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    if cfg.auth_token:
        expected_token = cfg.auth_token

        @app.middleware("http")
        async def bearer_auth_middleware(request: Request, call_next):
            path = request.url.path
            if path.startswith("/api/") and path != "/api/health":
                auth = request.headers.get("Authorization", "")
                if not auth.startswith("Bearer "):
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "Missing Bearer token"},
                    )
                provided = auth.removeprefix("Bearer ").strip()
                if not hmac.compare_digest(provided, expected_token):
                    return JSONResponse(
                        status_code=403,
                        content={"detail": "Invalid Bearer token"},
                    )
            return await call_next(request)

    app.include_router(chat_router)
    app.include_router(models_router)
    app.include_router(tools_router)
    app.include_router(memory_router)
    app.include_router(skills_router)
    app.include_router(templates_router)
    app.include_router(files_router)
    app.include_router(asr_router)
    app.include_router(openai_audio_router)
    app.include_router(tts_router)
    app.include_router(openai_tts_router)

    @app.get("/", include_in_schema=False)
    @app.get("/spike", include_in_schema=False)
    async def spike_page() -> FileResponse:
        """Serve the C0 single-file HTML streaming spike."""
        return FileResponse(STATIC_DIR / "spike.html")

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    return app


app = create_app()


def main() -> None:
    """Run Local Agent Core bound to 127.0.0.1 by default."""
    import uvicorn

    cfg = get_settings()
    uvicorn.run(
        "core.main:app",
        host=cfg.host,
        port=cfg.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
