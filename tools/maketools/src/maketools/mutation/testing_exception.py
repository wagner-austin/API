"""The pytest plugin defining cosmic-ray's testing exception where a mutant's tests run.

Board task 7f22835f. cosmic-ray's ExceptionReplacer mutates a handler by
writing the bare name ``CosmicRayTestingException`` in place of one
exception it catches, so that the handler stops catching it. cosmic-ray
declares that class in ``cosmic_ray.exceptions`` and, in 8.7.0 and 8.9.0
alike, binds it nowhere a mutated module could find it, and the step's
tests run in a pytest process of their own. So the first exception to reach
a mutated handler made Python evaluate its clause and raise NameError
instead: the mutant was counted killed whether or not any test told the two
exceptions apart. On loki at 8.9.0, ``except (OSError,
CosmicRayTestingException)`` reached by a missing program's
FileNotFoundError still catches it and changes nothing a test can see, and
the step reported it killed.

Every test run the step starts names this module with ``-p``
(:func:`.trials.pytest_script`), so pytest imports it while it reads its
arguments, in each xdist worker as well, and calls
:func:`pytest_load_initial_conftests` before any conftest or test module is
imported. That binds cosmic-ray's own class into ``builtins`` under its own
name, the one ExceptionReplacer writes, where a mutated handler finds it.
The unmutated runs load it too, being the same command, and an unmutated
module never names it.
"""

from __future__ import annotations

import builtins
from typing import Protocol

#: The module cosmic-ray declares its testing exception in.
EXCEPTIONS_MODULE = "cosmic_ray.exceptions"


class CosmicRayExceptions(Protocol):
    """The part of ``cosmic_ray.exceptions`` this plugin reads.

    Attributes:
        CosmicRayTestingException: The class whose ``__name__``
            ExceptionReplacer writes into a mutated handler.
    """

    CosmicRayTestingException: type[Exception]


def pytest_load_initial_conftests() -> None:
    """Bind cosmic-ray's testing exception into ``builtins`` before any conftest is imported.

    cosmic-ray is in the package's environment beside the interpreter the
    tests run with, since the step runs it from there.

    Raises:
        ModuleNotFoundError: When cosmic-ray is not installed for the
            interpreter running the tests.
        AttributeError: When cosmic-ray no longer declares the exception
            there.
    """
    exceptions: CosmicRayExceptions = __import__(
        EXCEPTIONS_MODULE, fromlist=["CosmicRayTestingException"]
    )
    testing = exceptions.CosmicRayTestingException
    setattr(builtins, testing.__name__, testing)


__all__ = ["EXCEPTIONS_MODULE", "CosmicRayExceptions", "pytest_load_initial_conftests"]
