import logging
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.pdf_utils import HIGHLIGHTS_DIR
from backend.rag.logging_utils import set_request_context
from backend.routes.common import api_payload
from backend.startup import application_lifespan

from .routes.analytics import router as analytics_router
from .routes.auth import router as auth_router
from .routes.chat_history import router as chat_history_router
from .routes.documents import router as documents_router
from .routes.evaluate import router as evaluate_router
from .routes.health import router as health_router
from .routes.hr_requests import router as hr_requests_router
from .routes.query import router as query_router
from .routes.system import router as system_router
from .routes.upload import router as upload_router
from .routes.voice_ws import router as voice_ws_router

logger = logging.getLogger(__name__)

ADMIN_API_PREFIXES = (
    "/admin",
    "/analytics",
    "/documents",
    "/upload",
    "/chat-history",
    "/hr",
    "/system",
)


def _is_admin_api(path: str) -> bool:
    return any(path.startswith(prefix) for prefix in ADMIN_API_PREFIXES)


def _error_response(status_code: int, message: str, request_id: str | None = None):
    payload = api_payload(
        success=False,
        data={"request_id": request_id or ""},
        error=message,
    )
    return JSONResponse(status_code=status_code, content=payload)


app = FastAPI(title="PolicyGPT", lifespan=application_lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_admin_api_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    set_request_context(request_id=request_id)
    path = request.url.path
    is_admin_api = _is_admin_api(path)
    started_at = time.perf_counter()

    if is_admin_api:
        logger.info(
            "admin_api_request_started | request_id=%s method=%s path=%s query=%s",
            request_id,
            request.method,
            path,
            str(request.url.query or ""),
        )

    try:
        response = await call_next(request)
    except Exception:
        if is_admin_api:
            logger.exception(
                "admin_api_request_crashed | request_id=%s method=%s path=%s",
                request_id,
                request.method,
                path,
            )
        raise

    response.headers["X-Request-Id"] = request_id

    if is_admin_api:
        logger.info(
            "admin_api_request_completed | request_id=%s method=%s path=%s status=%s duration_ms=%.2f",
            request_id,
            request.method,
            path,
            response.status_code,
            (time.perf_counter() - started_at) * 1000,
        )

    return response


@app.exception_handler(HTTPException)
async def fastapi_http_exception_handler(request: Request, exc: HTTPException):
    request_id = getattr(request.state, "request_id", "")
    logger.warning(
        "http_exception | method=%s path=%s request_id=%s status=%s detail=%s",
        request.method,
        request.url.path,
        request_id,
        exc.status_code,
        exc.detail,
    )
    return _error_response(exc.status_code, str(exc.detail or "Request failed."), request_id)


@app.exception_handler(StarletteHTTPException)
async def starlette_http_exception_handler(request: Request, exc: StarletteHTTPException):
    request_id = getattr(request.state, "request_id", "")
    logger.warning(
        "starlette_http_exception | method=%s path=%s request_id=%s status=%s detail=%s",
        request.method,
        request.url.path,
        request_id,
        exc.status_code,
        exc.detail,
    )
    return _error_response(exc.status_code, str(exc.detail or "Request failed."), request_id)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    request_id = getattr(request.state, "request_id", "")
    logger.warning(
        "validation_exception | method=%s path=%s request_id=%s errors=%s",
        request.method,
        request.url.path,
        request_id,
        exc.errors(),
    )
    return _error_response(422, "Request validation failed.", request_id)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "")
    logger.error(
        "internal_server_error | method=%s path=%s request_id=%s error=%s",
        request.method,
        request.url.path,
        request_id,
        str(exc),
        exc_info=exc,
    )
    return _error_response(500, "Internal Server Error", request_id)


app.include_router(auth_router)
app.include_router(health_router)
app.include_router(system_router)
app.include_router(query_router)
app.include_router(evaluate_router)
app.include_router(chat_history_router)
app.include_router(documents_router)
app.include_router(analytics_router)
app.include_router(hr_requests_router)
app.include_router(upload_router)
app.include_router(voice_ws_router)
app.mount("/highlights", StaticFiles(directory=str(HIGHLIGHTS_DIR)), name="highlights")
