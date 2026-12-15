"""Unified structured error codes and exceptions for Cast Runtime."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ErrorCode(str, Enum):
    # Synchronous HTTP / submission / control errors
    INVALID_INPUT = "INVALID_INPUT"
    NOT_FOUND = "NOT_FOUND"
    NO_MATCH = "NO_MATCH"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    MISSING_RESOURCE = "MISSING_RESOURCE"
    IDEMPOTENCY_CONFLICT = "IDEMPOTENCY_CONFLICT"
    INVALID_STATE = "INVALID_STATE"
    UNKNOWN_STATE = "UNKNOWN_STATE"

    # Asynchronous execution terminal errors
    OUT_OF_MEMORY = "OUT_OF_MEMORY"
    BACKEND_FAILED = "BACKEND_FAILED"
    INVALID_OUTPUT = "INVALID_OUTPUT"
    CANCELLED = "CANCELLED"


HTTP_STATUS_BY_CODE: dict[ErrorCode, int] = {
    ErrorCode.INVALID_INPUT: 400,
    ErrorCode.NOT_FOUND: 404,
    ErrorCode.NO_MATCH: 422,
    ErrorCode.BUDGET_EXCEEDED: 422,
    ErrorCode.MISSING_RESOURCE: 409,
    ErrorCode.IDEMPOTENCY_CONFLICT: 409,
    ErrorCode.INVALID_STATE: 409,
    ErrorCode.UNKNOWN_STATE: 409,
    ErrorCode.OUT_OF_MEMORY: 500,
    ErrorCode.BACKEND_FAILED: 500,
    ErrorCode.INVALID_OUTPUT: 500,
    ErrorCode.CANCELLED: 409,
}

DEFAULT_RETRYABLE_BY_CODE: dict[ErrorCode, bool] = {
    ErrorCode.INVALID_INPUT: False,
    ErrorCode.NOT_FOUND: False,
    ErrorCode.NO_MATCH: False,
    ErrorCode.BUDGET_EXCEEDED: False,
    ErrorCode.MISSING_RESOURCE: True,
    ErrorCode.IDEMPOTENCY_CONFLICT: False,
    ErrorCode.INVALID_STATE: False,
    ErrorCode.UNKNOWN_STATE: False,
    ErrorCode.OUT_OF_MEMORY: True,
    ErrorCode.BACKEND_FAILED: True,
    ErrorCode.INVALID_OUTPUT: True,
    ErrorCode.CANCELLED: True,
}


class ErrorPayload(BaseModel):
    code: ErrorCode
    step_id: str | None = None
    message: str
    hint: str = ""
    retryable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class CastError(Exception):
    """Structured domain exception mapped cleanly to sync HTTP or async run errors."""

    def __init__(
        self,
        code: ErrorCode | str,
        message: str,
        *,
        step_id: str | None = None,
        hint: str = "",
        retryable: bool | None = None,
        details: dict[str, Any] | None = None,
        http_status: int | None = None,
    ) -> None:
        self.code = ErrorCode(code) if not isinstance(code, ErrorCode) else code
        self.message = message
        self.step_id = step_id
        self.hint = hint
        self.retryable = (
            DEFAULT_RETRYABLE_BY_CODE.get(self.code, False)
            if retryable is None
            else retryable
        )
        self.details: dict[str, Any] = dict(details or {})
        self.http_status = (
            HTTP_STATUS_BY_CODE.get(self.code, 500)
            if http_status is None
            else http_status
        )
        super().__init__(f"[{self.code.value}] {self.message}")

    def to_payload(self) -> ErrorPayload:
        return ErrorPayload(
            code=self.code,
            step_id=self.step_id,
            message=self.message,
            hint=self.hint,
            retryable=self.retryable,
            details=self.details,
        )

    def to_dict(self) -> dict[str, Any]:
        return self.to_payload().model_dump(mode="json")
