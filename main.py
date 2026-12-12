"""FastAPI application and static single-page dashboard."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.exc import IntegrityError

from backend.database import create_tables
from backend.routes.api import router

AUTHOR = "Muskan Girish Chandwani"
VERSION = "1.0.0"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    Path("data").mkdir(parents=True, exist_ok=True)
    Path("models").mkdir(parents=True, exist_ok=True)
    create_tables()
    yield


app = FastAPI(
    title="PredictiveGuard API",
    version=VERSION,
    description=(
        "Workspace-isolated predictive maintenance, evaluation, and feedback API. "
        f"Built by {AUTHOR}."
    ),
    lifespan=lifespan,
    openapi_tags=[
        {"name": "workspaces", "description": "Workspace registration, login and identity."},
        {"name": "model", "description": "Upload workspace data, train, and inspect its model."},
        {"name": "predictions", "description": "Workspace-scoped predictions and actual outcomes."},
    ],
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router, tags=["workspaces", "model", "predictions"])
app.mount("/static", StaticFiles(directory="frontend"), name="static")


@app.get("/health", tags=["health"])
def health() -> dict[str, str]:
    return {"status": "ok", "version": VERSION}


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse("frontend/index.html")


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    details = []
    for error in exc.errors():
        location = " -> ".join(str(part) for part in error["loc"])
        details.append(f"{location}: {error['msg']}")
    return JSONResponse(status_code=422, content={"detail": "; ".join(details)})


@app.exception_handler(IntegrityError)
async def integrity_error(request: Request, exc: IntegrityError) -> JSONResponse:
    logger.info("Database constraint rejected request path=%s", request.url.path)
    return JSONResponse(status_code=409, content={"detail": "A record with these details already exists."})


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled request error path=%s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected server error occurred. Check the server logs for details."},
    )
