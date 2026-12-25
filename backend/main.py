"""FastAPI serving layer: adaptive hybrid search API for the React UI."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from elastic_transport import ConnectionError, ConnectionTimeout
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.search_service import SearchService, SearchUnavailable  # noqa: E402

import contextlib  # noqa: E402


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    # Backend running  -> refresh_interval = 1s (docs visible promptly while testing)
    # Backend stopping -> refresh_interval = -1 (no periodic refresh load on the server)
    try:
        print("startup: refresh_interval ->", service.set_refresh_interval(True))
    except Exception as exc:  # never block startup on ES settings
        print(f"startup: could not set refresh_interval=1s ({exc})")
    try:
        yield
    finally:
        try:
            print("shutdown: refresh_interval ->", service.set_refresh_interval(False))
        except Exception as exc:
            print(f"shutdown: could not set refresh_interval=-1 ({exc})")


app = FastAPI(title="rv_transactions semantic search", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

service = SearchService()


@app.exception_handler(SearchUnavailable)
@app.exception_handler(ConnectionTimeout)
@app.exception_handler(ConnectionError)
async def search_unavailable(request, exc):
    return JSONResponse(status_code=503, content={"detail": "Search temporarily unavailable"})


class SearchRequest(BaseModel):
    q: str = Field(min_length=1, max_length=500)
    mode: str = Field(default="auto", pattern="^(auto|keyword|hybrid|semantic)$")
    index_scope: str = Field(default="both", pattern="^(rv|maharashtra|both)$")
    size: int = Field(default=10, ge=1, le=50)
    offset: int = Field(default=0, ge=0, le=500)
    facets: bool = False
    property_type: list[str] | None = None
    property_category: list[str] | None = None
    district_name: list[str] | None = None
    taluka: list[str] | None = None
    village: list[str] | None = None
    pincode: list[str] | None = None
    year: list[str] | None = None
    min_market_value: float | None = None
    max_market_value: float | None = None


@app.get("/api/health")
def health():
    return service.health()


class RefreshIntervalRequest(BaseModel):
    enabled: bool


@app.get("/api/refresh-interval")
def get_refresh_interval():
    return service.get_refresh_interval()


@app.post("/api/refresh-interval")
def set_refresh_interval(req: RefreshIntervalRequest):
    return service.set_refresh_interval(req.enabled)


@app.post("/api/search")
def search(req: SearchRequest):
    filters = {k: v for k, v in req.model_dump().items()
               if k in ("property_type", "property_category", "district_name", "taluka", "village",
                        "pincode", "year", "min_market_value", "max_market_value") and v not in (None, [])}
    return service.search(req.q, mode=req.mode, filters=filters, size=req.size, offset=req.offset,
                          facets=req.facets, index_scope=req.index_scope)


@app.get("/api/search")
def search_get(
    q: str = Query(min_length=1, max_length=500),
    mode: str = Query(default="auto"),
    index_scope: str = Query(default="both"),
    size: int = Query(default=10, ge=1, le=50),
    offset: int = Query(default=0, ge=0),
):
    return service.search(q, mode=mode if mode in ("auto", "keyword", "hybrid", "semantic") else "auto",
                          index_scope=index_scope if index_scope in ("rv", "maharashtra", "both") else "both",
                          size=size, offset=offset)
