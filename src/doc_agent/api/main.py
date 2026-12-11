from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from doc_agent.api.deps import get_doc_agent
from doc_agent.api.schemas import (
    ChatRequest,
    ChatResponse,
    DeleteDocumentResponse,
    DeleteThreadResponse,
    DocumentListResponse,
    HealthResponse,
    ProviderListResponse,
    ThreadDetail,
    ThreadListResponse,
    UploadDocumentResponse,
)
from doc_agent.app_service import (
    DocAgentApp,
    DocumentTooLargeError,
    ProviderRequestError,
    UnsupportedDocumentTypeError,
)
from doc_agent.config import Settings, load_settings
from doc_agent.logging_config import configure_logging
from doc_agent.services import Services, build_services
from doc_agent.services.errors import DemoModeError


def create_app(services: Services | None = None, settings: Settings | None = None) -> FastAPI:
    """Build the HTTP API, optionally with preconstructed offline or test services."""
    if (services is None) != (settings is None):
        raise ValueError("services and settings must be provided together")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        active_settings = settings if settings is not None else load_settings()
        configure_logging(active_settings.log_level)
        if app.state.doc_agent is None:
            app.state.doc_agent = DocAgentApp(build_services(active_settings), active_settings)
        try:
            yield
        finally:
            app.state.doc_agent.close()

    app = FastAPI(lifespan=lifespan)
    app.state.doc_agent = (
        DocAgentApp(services, settings) if services is not None and settings is not None else None
    )

    # Demo mode refuses API uploads, deletions, chat and thread listing: the API has no sessions.
    @app.exception_handler(DemoModeError)
    def demo_mode_error(request: Request, error: DemoModeError) -> JSONResponse:
        return JSONResponse(status_code=403, content={"detail": str(error)})

    @app.get("/health", response_model=HealthResponse)
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/documents", response_model=UploadDocumentResponse)
    async def upload_document(
        file: Annotated[UploadFile, File()],
        service: Annotated[DocAgentApp, Depends(get_doc_agent)],
    ) -> dict[str, str | int]:
        content = await file.read(service.max_upload_bytes + 1)
        try:
            return service.upload_document(file.filename or "", content)
        except UnsupportedDocumentTypeError as error:
            raise HTTPException(status_code=415, detail=str(error)) from error
        except DocumentTooLargeError as error:
            raise HTTPException(status_code=413, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        finally:
            await file.close()

    @app.get("/documents", response_model=DocumentListResponse)
    def list_documents(
        service: Annotated[DocAgentApp, Depends(get_doc_agent)],
    ) -> dict[str, list[str]]:
        return {"documents": service.list_documents()}

    @app.delete("/documents/{source}", response_model=DeleteDocumentResponse)
    def delete_document(
        source: str, service: Annotated[DocAgentApp, Depends(get_doc_agent)]
    ) -> dict[str, int]:
        return {"removed": service.delete_document(source)}

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest, service: Annotated[DocAgentApp, Depends(get_doc_agent)]) -> dict:
        try:
            return service.chat(request.thread_id, request.message, request.provider, request.model)
        except ProviderRequestError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.get("/providers", response_model=ProviderListResponse)
    def list_providers(
        service: Annotated[DocAgentApp, Depends(get_doc_agent)],
    ) -> dict[str, list[dict[str, str]]]:
        return {"providers": service.list_providers()}

    @app.get("/threads", response_model=ThreadListResponse)
    def list_threads(
        service: Annotated[DocAgentApp, Depends(get_doc_agent)],
    ) -> dict[str, list[dict[str, str | None]]]:
        return {"threads": service.list_threads()}

    @app.get("/threads/{thread_id}", response_model=ThreadDetail)
    def get_thread(thread_id: str, service: Annotated[DocAgentApp, Depends(get_doc_agent)]) -> dict:
        thread = service.get_thread(thread_id)
        if thread is None:
            raise HTTPException(status_code=404, detail="thread not found")
        return thread

    @app.delete("/threads/{thread_id}", response_model=DeleteThreadResponse)
    def delete_thread(
        thread_id: str, service: Annotated[DocAgentApp, Depends(get_doc_agent)]
    ) -> dict[str, str | bool]:
        if not service.delete_thread(thread_id):
            raise HTTPException(status_code=404, detail="thread not found")
        return {"thread_id": thread_id, "deleted": True}

    return app


app = create_app()
