"""FastAPI application entrypoint for Local Agent Core."""

from __future__ import annotations

import hmac
import logging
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
from core.api.chat import router as chat_router
from core.api.memory import router as memory_router
from core.api.models import router as models_router
from core.api.tools import router as tools_router
from core.config import Settings, get_settings
from core.llm.models import ModelManager
from core.llm.ollama import OllamaClient
from core.memory.encoder import HybridLatentEncoder
from core.memory.store import MemoryStore
from core.rag.crawler import WebCrawler
from core.rag.retriever import WebRagStore
from core.rag.search import WebSearchClient
from core.store.db import Database
from core.store.repo import Repository
from core.tools.native import register_native_tools
from core.tools.registry import ToolRegistry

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
        model_manager = ModelManager(ollama)
        web_crawler = crawler or WebCrawler(
            crawl4ai_url=cfg.crawl4ai_url,
            crawl4ai_api_token=cfg.crawl4ai_api_token,
            timeout_seconds=cfg.web_fetch_timeout_seconds,
        )
        registry = ToolRegistry()
        if register_default_tools:
            register_native_tools(
                registry,
                settings=cfg,
                rag_store=rag_store,
                memory_store=memory_store,
                search_client=search_client,
                crawler=web_crawler,
            )
        approvals = ApprovalManager()
        run_manager = RunManager(
            settings=cfg,
            repo=repo,
            ollama=ollama,
            model_manager=model_manager,
            registry=registry,
            approvals=approvals,
            memory_store=memory_store,
        )

        app.state.settings = cfg
        app.state.db = db
        app.state.repo = repo
        app.state.rag_store = rag_store
        app.state.memory_store = memory_store
        app.state.crawler = web_crawler
        app.state.ollama = ollama
        app.state.model_manager = model_manager
        app.state.registry = registry
        app.state.approvals = approvals
        app.state.run_manager = run_manager

        try:
            yield
        finally:
            await run_manager.cancel_all()
            if ollama_client is None:
                await ollama.aclose()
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
