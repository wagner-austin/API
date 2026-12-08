"""What the SERVICES return: one enum per service, and the base they share.

SPLIT OUT OF :mod:`platform_core.errors` ON 2026-09-04, and the reason is a
guard rather than taste. That module reached the monorepo's 600-line ceiling,
and it had reached it by accumulating VOCABULARY -- enums naming what can go
wrong in several services -- alongside the MACHINERY that carries a code to a
caller. Those are two roles, and only one of them grows every time a service
learns a new failure.

SPLIT AGAIN ON 2026-09-06, when this module hit the same ceiling two days
later. The half that left is :mod:`platform_core.error_codes_tooling`, and the
boundary is observable rather than a matter of taste: everything there belongs
to a ``tools/*`` package and NONE of it is ever rendered as an HTTP status,
while everything here is a service's or the platform's own vocabulary. The
asymmetry was already visible next door -- ``errors.py`` has a status map for
:class:`ErrorCode` and none for the tooling enums, because a command line's
refusal to a person is not a response to a request.

So the rule for a new code, and it needs no judgement: does a ``tools/*``
package raise it, and does it reach a human through a terminal rather than a
response body? Then it belongs in ``error_codes_tooling``. Otherwise here.

THE SERVICE ENUMS LEFT WITH THEIR SERVICES. ``ModelTrainerErrorCode`` and
``StatisticalPowerErrorCode`` were archived on 2026-12-08 with Model-Trainer,
covenant-radar-api and the power helpers only they called, at the tag
``archive/2026-12-08-ml-research``. What stays is the shared base and the
platform's own :class:`ErrorCode`.

WHY NOT ONE MODULE PER SERVICE. Because the ban that makes this vocabulary
worth having is ``monorepo_guards.error_rules.ErrorsRule``, which forbids a
local error module anywhere outside ``platform_core``. Scattering these back
into per-service files would satisfy the line ceiling by reintroducing exactly
what that rule exists to prevent, and a reader looking for "what can this
service return" would be back to grepping. Two modules inside the package are
not that; forty scattered across the monorepo would be.

IMPORTERS DO NOT MOVE, still. ``platform_core.errors`` re-exports every name
here and pulls the two tooling enums it already re-exported from their new
home, so the files importing through it keep working untouched. No re-export
was added to THIS module for the names that left: the nineteen lines that
imported them from here directly now name the real module. A re-export that
exists only so stale imports keep resolving is not an interface, and this
workspace does not keep one.
"""

from __future__ import annotations

from enum import StrEnum


class ErrorCodeBase(StrEnum):
    """Base class for service error codes.

    A :class:`enum.StrEnum`, so a member IS its own string value: ``str(code)``
    and any f-string render the code itself rather than
    ``ClassName.MEMBER``. Under the older ``(str, Enum)`` spelling those two
    disagreed -- concatenation gave the value while ``str()`` gave the
    qualified name -- which is why the previous docstring had to tell callers
    to write ``code if isinstance(code, str) else str(code)``. They can now
    just use it.
    """


class ErrorCode(ErrorCodeBase):
    """The platform's own error codes, which no single tool owns.

    It held twenty request-shaped codes, one per HTTP status a service could
    answer with. The services left with the ML research archive on 2026-12-08,
    and the one code anything still raised is the one kept.
    """

    # A configuration value missing or malformed: an env file line, a
    # session label, a checkout setting.
    CONFIG_ERROR = "CONFIG_ERROR"


__all__ = [
    "ErrorCode",
    "ErrorCodeBase",
]
