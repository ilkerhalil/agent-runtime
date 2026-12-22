"""POST, GET and DELETE /v1/boxes."""

import asyncio
import contextlib
import hmac
import logging
import re
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import Body, Depends, FastAPI, Header, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from kubernetes.client.rest import ApiException
from platform_contracts import ContractError, validate

from agent_box.package import PackageError

from .boxes import Boxes, EarlierBoxAlive, StaleAttempt, UnknownModel
from .litellm import KeyServiceError
from .provider import BoxState

log = logging.getLogger(__name__)


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, run_id: str | None = None) -> None:
        super().__init__(message)
        self.status, self.code, self.message, self.run_id = status, code, message, run_id


def _error(status: int, code: str, message: str, run_id: str | None = None) -> JSONResponse:
    error: dict[str, Any] = {"code": code, "message": message, "status": status}
    if run_id and _is_run_id(run_id):
        error["run_id"] = run_id
    return JSONResponse({"error": error}, status_code=status)


def _box(state: BoxState) -> dict[str, Any]:
    return {
        "run_id": state.run_id,
        "phase": state.phase,
        "reason": state.reason,
        "created_at": state.created_at.isoformat() if state.created_at else None,
    }


def create_app(boxes: Boxes) -> FastAPI:
    token = boxes.settings.service_token.get_secret_value()

    def service(authorization: Annotated[str, Header()] = "") -> None:
        if not hmac.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise ApiError(401, "unauthorized", "a service token is required")

    async def reconcile() -> None:
        while True:
            try:
                await asyncio.to_thread(boxes.reconcile)
            except Exception:
                log.warning("reconcile failed", exc_info=True)
            await asyncio.sleep(boxes.settings.reconcile_seconds)

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(reconcile())
        yield
        task.cancel()

    app = FastAPI(title="runtime-controller", lifespan=lifespan)

    @app.exception_handler(ApiError)
    async def api_error(_: Request, exc: ApiError) -> JSONResponse:
        return _error(exc.status, exc.code, exc.message, exc.run_id)

    @app.exception_handler(RequestValidationError)
    async def bad_body(_: Request, exc: RequestValidationError) -> JSONResponse:
        # The default answer echoes the input, which holds the run token.
        return _error(422, "invalid_request", "the body is not a JSON object")

    @app.exception_handler(ApiException)
    async def kubernetes_error(_: Request, exc: ApiException) -> JSONResponse:
        log.error("Kubernetes API answered %s", exc.status)
        return _error(503, "kubernetes_unavailable", "the Kubernetes API call failed")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/boxes", status_code=201, dependencies=[Depends(service)])
    def create(body: Annotated[dict[str, Any], Body()], response: Response) -> dict[str, Any]:
        try:
            validate("box-request", body)
        except ContractError:
            # The message of a schema error can quote the value, also the token.
            raise ApiError(422, "invalid_request", "the body is not a BoxRequest") from None
        run_id = body["run_id"]
        try:
            state, created = boxes.open(body)
        except PackageError as exc:
            status = 503 if exc.code == "package_unavailable" else 422
            raise ApiError(status, exc.code, str(exc), run_id) from None
        except StaleAttempt:
            raise ApiError(409, "stale_attempt", "a later attempt has a box", run_id) from None
        except EarlierBoxAlive:
            message = "the box of the attempt before is still closing"
            raise ApiError(503, "box_unavailable", message, run_id) from None
        except UnknownModel:
            raise ApiError(422, "model_unpriced", "the model has no price", run_id) from None
        except (KeyServiceError, LookupError) as exc:
            log.warning("box of %s not opened: %s", run_id, exc)
            raise ApiError(503, "box_unavailable", "the box cannot be opened now", run_id) from None
        response.status_code = 201 if created else 200
        return _box(state)

    @app.get("/v1/boxes/{run_id}", dependencies=[Depends(service)])
    def get(run_id: str) -> dict[str, Any]:
        state = boxes.get(run_id) if _is_run_id(run_id) else None
        if state is None:
            raise ApiError(404, "box_not_found", "the run has no box", run_id)
        return _box(state)

    @app.delete("/v1/boxes/{run_id}", status_code=204, dependencies=[Depends(service)])
    def delete(run_id: str) -> None:
        if not (_is_run_id(run_id) and boxes.close(run_id)):
            raise ApiError(404, "box_not_found", "the run has no box", run_id)

    return app


def _is_run_id(value: str) -> bool:
    return re.fullmatch(r"run_[0-9a-f]{32}", value) is not None
