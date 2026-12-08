"""The exception that carries an error code.

Deliberately free of any web framework, and since 2026-12-08 free of HTTP
altogether. An :class:`AppError` used to carry an ``http_status`` chosen from a
per-enum status map, and the module beside it rendered one into a FastAPI
response. Every service that served HTTP left API with the ML research archive
(tag ``archive/2026-12-08-ml-research``), and with them the FastAPI handlers,
the response body helper and the status maps: the tools that remain report a
refusal to a person through a terminal, never as a response to a request.

THE VOCABULARY LIVES NEXT DOOR, in :mod:`platform_core.error_codes`, and is
re-exported here. It was split out on 2026-09-04 when this file reached the
600-line ceiling: eight service enums were growing here beside machinery that
does not grow, which is two roles in one file. The re-export is why that split
cost no importer anything -- ``from platform_core.errors import Hpc3ErrorCode``
still resolves.

Names re-exported rather than moved-and-rewritten because the alternative was
a mechanical edit to hundreds of files in a tree several sessions write at
once, to buy a shorter import line and nothing else.
"""

from __future__ import annotations

from typing import Generic, TypeVar

from platform_core.error_codes import ErrorCode, ErrorCodeBase
from platform_core.error_codes_fleet import FleetErrorCode
from platform_core.error_codes_tooling import Hpc3ErrorCode

ErrorCodeType = TypeVar("ErrorCodeType", bound=ErrorCodeBase)


class AppError(Exception, Generic[ErrorCodeType]):
    """Base application error with a structured error code.

    Attributes:
        code: Machine-readable error code
        message: Human-readable error message

    Example:
        >>> raise AppError(code=ErrorCode.CONFIG_ERROR, message="missing key")
    """

    def __init__(self, code: ErrorCodeType, message: str) -> None:
        """Initialize AppError.

        Args:
            code: Error code enum value
            message: Human-readable error message
        """
        super().__init__(message)
        self.code = code
        self.message = message


__all__ = [
    "AppError",
    "ErrorCode",
    "ErrorCodeBase",
    "FleetErrorCode",
    "Hpc3ErrorCode",
]
