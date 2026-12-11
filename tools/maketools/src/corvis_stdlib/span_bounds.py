"""Separately bounded spans of a ``make check`` (board task 8bee7131).

Pure-stdlib constants shared by ``maketools.check_spans`` (which records and
judges spans) and ``instructions_check.renderers`` (which renders the
``check-budget`` documentation block).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

#: The disposable deploy's span (:mod:`maketools.fleet.disposable`).
REHEARSAL_SPAN: Final[str] = "deploy rehearsal"

#: Its bound, in seconds.
REHEARSAL_BOUND_SECONDS: Final[int] = 1200

#: The netboot install's span (board task d387271d).
NETBOOT_SPAN: Final[str] = "netboot install"

#: Its bound, in seconds.
NETBOOT_BOUND_SECONDS: Final[int] = 1800

#: The checkout image's span (board task 5fd7c8bb).
CHECKOUT_IMAGE_SPAN: Final[str] = "checkout image build"

#: Its bound, in seconds.
CHECKOUT_IMAGE_BOUND_SECONDS: Final[int] = 360

#: The optional mutation diagnostic's span (board task a48b5236).
MUTATION_SPAN: Final[str] = "mutation testing"

#: The aarch64 SD image's span (board task afa9857e).
SD_IMAGE_SPAN: Final[str] = "aarch64 image build"

#: Its bound, in seconds.
SD_IMAGE_BOUND_SECONDS: Final[int] = 900

#: The checks' preparation span (board task 97e2c1ee).
CHECK_INPUTS_SPAN: Final[str] = "check inputs"

#: Its bound, in seconds.
CHECK_INPUTS_BOUND_SECONDS: Final[int] = 3000

#: Every span bounded on its own, with its bound in seconds. A name not here
#: cannot be recorded.
SEPARATE_BOUNDS: Final[Mapping[str, int | None]] = {
    REHEARSAL_SPAN: REHEARSAL_BOUND_SECONDS,
    NETBOOT_SPAN: NETBOOT_BOUND_SECONDS,
    CHECKOUT_IMAGE_SPAN: CHECKOUT_IMAGE_BOUND_SECONDS,
    MUTATION_SPAN: None,
    SD_IMAGE_SPAN: SD_IMAGE_BOUND_SECONDS,
    CHECK_INPUTS_SPAN: CHECK_INPUTS_BOUND_SECONDS,
}

__all__: Final[list[str]] = [
    "CHECKOUT_IMAGE_BOUND_SECONDS",
    "CHECKOUT_IMAGE_SPAN",
    "CHECK_INPUTS_BOUND_SECONDS",
    "CHECK_INPUTS_SPAN",
    "MUTATION_SPAN",
    "NETBOOT_BOUND_SECONDS",
    "NETBOOT_SPAN",
    "REHEARSAL_BOUND_SECONDS",
    "REHEARSAL_SPAN",
    "SD_IMAGE_BOUND_SECONDS",
    "SD_IMAGE_SPAN",
    "SEPARATE_BOUNDS",
]
