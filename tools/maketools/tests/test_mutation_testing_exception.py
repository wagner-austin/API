"""The plugin binds cosmic-ray's own testing exception into builtins (MCPs task 7f22835f).

The module and the name are written here as cosmic-ray 8.9.0 spells them
(``cosmic_ray/exceptions.py`` declares the class; ExceptionReplacer writes
its ``__name__`` into the handler), not read from the plugin.

The binding is left in place: it is cosmic-ray's own class under its own
name, as every run the step starts has it, and removing it would make a
mutated handler in this package raise NameError in a later test of the
same process when the step runs this suite.
"""

from __future__ import annotations

import builtins
from types import ModuleType

from maketools.mutation.testing_exception import (
    CosmicRayExceptions,
    pytest_load_initial_conftests,
)


def test_the_hook_binds_cosmic_rays_own_class_under_the_name_its_operator_writes() -> None:
    declared: CosmicRayExceptions = __import__(
        "cosmic_ray.exceptions", fromlist=["CosmicRayTestingException"]
    )

    pytest_load_initial_conftests()
    host: ModuleType = builtins
    bound: CosmicRayExceptions = host

    assert bound.CosmicRayTestingException is declared.CosmicRayTestingException
    assert declared.CosmicRayTestingException.__name__ == "CosmicRayTestingException"
