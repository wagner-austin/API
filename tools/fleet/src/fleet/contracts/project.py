"""What one project costs to build, declared rather than discovered.

THE FIELD THAT MATTERS IS ``worker_ram_gb`` ON THE BUDGET, NOT HERE. A node
declares what a worker costs it; a project declares what it needs. The two
meet in :func:`~fleet.core.capacity.plan_dispatch`, and keeping them apart is
what lets one project be dispatchable to a small node and another not.

WHY ``command`` IS NOT A FIELD. Every project here is built by ``make check``,
and that is the point of the monorepo's 48 Makefiles: the recipe is the
project's own business and the dispatcher's business is only where to run it.
A per-project command field would let a project be dispatched by a recipe that
is not the one a human runs locally, and the two would drift silently. If a
project needs a different recipe, it changes its Makefile.

A project may ALSO declare ``host_target``: one make target run outside any
check, on one named node's own account, by ``python -m fleet.cli.host_target``
(:mod:`fleet.contracts.host_target`). It does not name a second recipe for
the check; it names work a check is kept from doing, such as installing into
that account's home.
"""

from __future__ import annotations

import math

from platform_core.json_utils import (
    JSONObject,
    JSONTypeError,
    JSONValue,
    require_float,
    require_int,
)
from typing_extensions import TypedDict

from fleet.contracts.docker_stage import DockerStage, decode_docker_stages, encode_docker_stages
from fleet.contracts.host_target import HostTarget, decode_host_target, encode_host_target
from fleet.contracts.mutation_checker import (
    MutationStep,
    decode_mutation_step,
    encode_mutation_step,
)
from fleet.contracts.nix_check_environment import decode_nix_check_environment
from fleet.contracts.node import decode_node_name
from fleet.contracts.probe import decode_probe_target
from fleet.contracts.release_artifact import (
    ReleaseArtifact,
    decode_release_artifact,
    encode_release_artifact,
)
from fleet.contracts.resources import decode_names, encode_names
from fleet.contracts.source import (
    ProjectSource,
    decode_project_source,
    encode_project_source,
    require_fillable_deps,
)
from fleet.contracts.tags import NodeTag, decode_required_tags, encode_tags

#: The recipe every dispatch runs. One string, in one place, so a dispatch and
#: a local build cannot diverge.
MAKE_TARGET = "check"


class ProjectConfig(TypedDict):
    """A body of work the fleet may build.

    Attributes:
        worker_ram_gb: Memory one test worker of THIS project holds. Declared
            per project because it is a property of what the suite imports:
            a torch suite reserves about 1.1 GB per worker on import while a
            pure-Python one holds a fraction of that, and using one number
            for both either wastes a large node or wedges a small one.
        minimum_workers: Fewest workers this suite is worth dispatching with.
            A node that cannot afford this many is refused rather than given
            the work at one worker, because a suite that takes four minutes
            at sixteen workers takes an hour at one and will be preempted by
            its own lease expiring.
        expected_minutes: How long the suite takes on a node of the fleet's
            usual size. Used to size the lease, so a dispatch cannot hold a
            project's environment for longer than the work plausibly needs.
        exclusive_resources: Fleet-wide things this suite needs exclusively,
            by name. Empty for a self-contained suite, which is every project
            whose cost is only CPU and memory.

            DECLARED PER PROJECT BECAUSE IT IS A FACT ABOUT THE RECIPE.
            ``packages/db``'s ``test`` target runs ``migrate-test`` before
            vitest, and that applies migrations to a single shared
            ``corvis_test``; the suite touches that database every time it
            runs, on any node. A workspace-level or node-level declaration
            could not say which SUITES contend, only which machines do, and
            the machines are not the thing there is one of.
        external_paths: Repo-relative paths OUTSIDE this project that its
            build reads, staged alongside it. Empty for a self-contained
            suite.

            MEASURED, NOT ANTICIPATED. ``tools/hpc3`` was dispatched to
            lavender on 2026-09-04 and four of its tests failed: its suite
            reads ``docs/RESEARCH.md`` at the monorepo root, which is the
            index of every body of work on the machine, and a staged tree did
            not have it. The guards' own out-of-package reads are discovered
            by asking :mod:`monorepo_guards`; a project's TESTS can only be
            declared, because nothing but the project knows what they open.

            The declaration can drift from the code, and that is accepted
            rather than solved: the drift surfaces as a loud remote failure
            naming the missing file, which is how this field was found.
        required_tags: What a node must carry for this suite to run on it,
            from :class:`~fleet.contracts.tags.NodeTag`; empty for a suite
            any reachable node may run, which is every poetry project here.
            REQUIRED, never defaulted: ``centipede`` (MCPs board task 2a06915d)
            drives a real scene through Chromium on the machine's GPU, and a
            project that needed that and
            did not say so would be sent to a CPU-only linux box and time out
            there in a way that reads as a regression in the change under
            test. The planner refuses a node missing any of them by name
            before it weighs memory, and auto-select skips such nodes.
        source: Where the project's commits are fetched from and what an
            export of one needs before its recipe runs
            (:class:`~fleet.contracts.source.ProjectSource`), or None for a
            project with no remote, which ``fleet-run`` still stages from a
            working tree and the queue's export runner refuses by name.
            REQUIRED, null spelled out: an absent key on a project the queue
            is asked to check would read as "no remote" and refuse a job
            whose registry line was merely incomplete.
        node: The one node this project runs on, by its registry name, or
            None for a project any node carrying its tags may run. Every
            other node refuses it with ``NODE_NOT_PINNED``
            (:func:`fleet.core.capacity.assess`), so a runner is never
            offered it and no submitter has to name the node. For a suite
            that reads something only that host holds: MCPs board task
            bf7a9460's served cases read the host's own search container on
            127.0.0.1, which no other node can reach, and no tag singles out
            one host. Optional, because it is the exception: absent reads as
            None, and the workspace refuses a name it does not declare.
        loopback_only: True for a project whose ``make check`` reads no
            network but this host's own loopback, so a Linux node runs that
            step in a network namespace holding only lo (MCPs
            ``fleet-check-unit loopback``, :mod:`fleet.contracts.check_unit`),
            after its install steps ran in the host's. Chromium fails every
            request it has in flight, to localhost too, with
            ERR_NETWORK_CHANGED whenever the host's addresses change, and
            the GitHub Actions jobs' service containers on lavender change
            them all day: idle's browser test files failed to load in fleet
            jobs dee131c3 and 1a8e13bc on 2026-10-25, and passed in such a
            namespace beside a container started and removed every 4 s (MCPs
            board task 649fcc7a). Optional, because it is the exception:
            absent reads as False, and any value but a boolean is refused.
        shared_venv: True for a poetry project whose recipe runs with
            ``VIRTUAL_ENV`` naming one virtualenv per lock on the node, kept
            in the cache generation and held by one run at a time
            (:mod:`fleet.core.shared_venv`), instead of installing its lock
            into the run directory. For a lock that pulls CUDA wheels:
            MCPs/embed-api unpacked 6.6 to 7.2 GB on every run (MCPs board
            task 1410260c). Optional: absent reads as False, and any value
            but a boolean is refused, as is True beside ``loopback_only`` or
            the ``docker`` tag, whose recipes run where the build's
            ``VIRTUAL_ENV`` does not reach.
        worker_cores: The CPU cores one worker of this project occupies,
            which :func:`fleet.core.capacity.assess` charges for each worker
            granted against the node's cores and its checks' CPU quota, and
            counts for each live run's workers after. One for a test suite,
            whose worker is a process on a core. MCPs/fleet-nixos's one
            worker is a nix daemon running as many builds as the node's
            dispatch share has cores, which its build gate fills, so it
            declares that share: charged one core, the fleet placed two other
            checks into lavender's 8-core share during its cold run 46eb328f
            (MCPs board task 51e3eac5). Optional, because it is the
            exception: absent reads as one, and anything but a whole number
            of at least one is refused.
        worker_cores_measurement: The measurement that set ``worker_cores``
            above one, written in the registry beside the value, so the
            number a reader meets there carries the run it came from. None
            exactly when ``worker_cores`` is one: a count above one without
            it is refused, and one beside the default one is refused too,
            since it would describe a declaration the project does not make.
        release_artifact: The archive the project's recipe leaves behind as
            its release, which the build reads into the verdict's
            ``artifact=`` once the recipe ends
            (:mod:`fleet.contracts.release_artifact`), or None for a project
            that releases none. Optional: absent reads as None.
        mutation: The project's optional mutation step, from the row's
            ``mutation_checker`` and ``mutation_runner``: the heap cap and
            memory one TypeScript checker is given and the memory one test
            runner is charged, each with the run that measured it
            (:class:`fleet.contracts.mutation_checker.MutationStep`), which
            the step reads from the staged registry to size StrykerJS to the
            granted memory, refusing a grant below its measured minimum.
            Ordinary checks do not reserve this optional diagnostic.
            None for a project whose row declares neither key;
            a row declaring one without the other is refused.
        host_target: The make target the project runs on one node's own
            account outside any check, with its workers and deadline
            (:mod:`fleet.contracts.host_target`), or None for a project that
            declares none. Optional: absent reads as None.
        reads_host: True for a project whose check reads host services or
            environment outside its committed inputs (such as ``MCPs/execution``),
            so check reuse requires matching node host environment identity
            (MCPs board tasks 751bf8cb and 97d8a313). Optional: absent reads as
            False, and any value but a boolean is refused.
        probe_target: The make target invoked for diagnostic ``probe`` jobs
            with ``TESTS=<filter>`` (MCPs mig 1126, board task fbda6232), or
            None when the project has not opted into diagnostic probes.
        docker_stages: The Dockerfile stages the project's suites build,
            which the node builds before the job's lease
            (:mod:`fleet.contracts.docker_stage`). Optional: absent reads as
            none.
    """

    worker_ram_gb: float
    minimum_workers: int
    expected_minutes: int
    exclusive_resources: tuple[str, ...]
    external_paths: tuple[str, ...]
    required_tags: tuple[NodeTag, ...]
    source: ProjectSource | None
    node: str | None
    loopback_only: bool
    shared_venv: bool
    worker_cores: int
    worker_cores_measurement: str | None
    release_artifact: ReleaseArtifact | None
    mutation: MutationStep | None
    host_target: HostTarget | None
    reads_host: bool
    probe_target: str | None
    docker_stages: tuple[DockerStage, ...]
    nix_check_environment: str | None


def run_ram_gb(project: ProjectConfig, workers: int) -> float:
    """The memory an ordinary check at ``workers`` workers is booked.

    Admission grants workers from their declared charge, live runs and
    in-flight claims are summed here, and launch exports the same amount
    as :data:`fleet.core.names.RAM_VARIABLE`. Required checks do not execute
    mutation (MCPs board task 3c3232ff), so its retained diagnostic metadata
    adds no reservation. Explicit mutation still sizes against the actual
    grant and refuses when its measured checker and runners do not fit.

    Args:
        project: The project's declaration.
        workers: Test workers granted.

    Returns:
        ``workers x worker_ram_gb``.
    """
    return workers * project["worker_ram_gb"]


def lease_seconds(project: ProjectConfig, *, slack: float) -> int:
    """How long a dispatch of this project may hold its lease.

    Args:
        project: The project being dispatched.
        slack: Multiplier over ``expected_minutes``, covering a slower node
            and a cold environment sync. Passed rather than defaulted so the
            caller that knows whether this is a cold node decides.

    Returns:
        Whole seconds. Rounded UP, because a lease that expires one second
        into a running suite is the failure the expiry exists to prevent,
        inverted.

    Raises:
        ValueError: If ``slack`` is not greater than 1.0. A slack of exactly
            one sizes the lease to the expected duration, so any node slower
            than the one the estimate came from loses its lease mid-suite;
            below one it is guaranteed to. Refused rather than clamped,
            because a caller passing 0.5 has made a mistake that clamping
            would hide.
    """
    if slack <= 1.0:
        raise ValueError(
            f"slack must be greater than 1.0, got {slack}; a lease sized to the expected "
            "duration expires mid-suite on any node slower than the one that produced the "
            "estimate"
        )
    return math.ceil(project["expected_minutes"] * 60 * slack)


def encode_project_config(project: ProjectConfig) -> JSONObject:
    """Encode one project's declaration.

    Args:
        project: The project to encode.

    Returns:
        JSON-serialisable mapping carrying every field.
    """
    return {
        "worker_ram_gb": project["worker_ram_gb"],
        "minimum_workers": project["minimum_workers"],
        "expected_minutes": project["expected_minutes"],
        "exclusive_resources": encode_names(project["exclusive_resources"]),
        "external_paths": encode_names(project["external_paths"]),
        "required_tags": encode_tags(project["required_tags"]),
        "source": encode_project_source(project["source"]),
        "node": project["node"],
        "loopback_only": project["loopback_only"],
        "shared_venv": project["shared_venv"],
        "worker_cores": project["worker_cores"],
        "worker_cores_measurement": project["worker_cores_measurement"],
        "release_artifact": encode_release_artifact(project["release_artifact"]),
        **encode_mutation_step(project["mutation"]),
        "host_target": encode_host_target(project["host_target"]),
        "reads_host": project["reads_host"],
        "probe_target": project["probe_target"],
        "docker_stages": encode_docker_stages(project["docker_stages"]),
        "nix_check_environment": project["nix_check_environment"],
    }


def decode_pinned_node(value: JSONValue) -> str | None:
    """Decode a project's optional ``node``.

    Args:
        value: The key's value, or None when the key is absent.

    Returns:
        The node's registry name, or None for a project any node may run.

    Raises:
        JSONTypeError: When the value is not a string or is empty, as
            :func:`fleet.contracts.node.decode_node_name` refuses: a project
            pinned to no name is a misspelt declaration, not an unpinned one.
    """
    if value is None:
        return None
    return decode_node_name(value, field="project.node")


def decode_loopback_only(value: JSONValue) -> bool:
    """Decode a project's optional ``loopback_only``.

    Args:
        value: The key's value, or None when the key is absent.

    Returns:
        True for a project whose check reads only loopback, False when the
        key is absent.

    Raises:
        JSONTypeError: When the value is not a boolean: a string or a number
            here is a misspelt declaration, and reading it as either answer
            would run the check in a namespace its author did not choose.
    """
    return _decode_flag(
        value,
        field="loopback_only",
        decides="whether the check runs in a network namespace holding only lo",
    )


def decode_shared_venv(value: JSONValue) -> bool:
    """Decode a project's optional ``shared_venv``.

    Args:
        value: The key's value, or None when the key is absent.

    Returns:
        True for a project whose runs share one virtualenv per lock on a
        node, False when the key is absent.

    Raises:
        JSONTypeError: When the value is not a boolean: a string or a number
            here is a misspelt declaration, and reading it as either answer
            would share, or not share, a virtualenv its author did not choose.
    """
    return _decode_flag(
        value,
        field="shared_venv",
        decides="whether the recipe runs in one virtualenv per lock on the node",
    )


def decode_reads_host(value: JSONValue) -> bool:
    """Decode a project's optional ``reads_host``.

    Args:
        value: The key's value, or None when the key is absent.

    Returns:
        True for a project whose check reads host services or environment,
        False when the key is absent.

    Raises:
        JSONTypeError: When the value is not a boolean.
    """
    return _decode_flag(
        value,
        field="reads_host",
        decides="whether admission requires matching node host environment for check reuse",
    )


def _decode_flag(value: JSONValue, *, field: str, decides: str) -> bool:
    """Decode an optional boolean of a project's declaration, absent reading as False.

    Args:
        value: The key's value, or None when the key is absent.
        field: The key, named in the refusal.
        decides: What the flag decides, named in the refusal.

    Returns:
        The flag, False when the key is absent.

    Raises:
        JSONTypeError: When the value is not a boolean.
    """
    if value is None:
        return False
    if not isinstance(value, bool):
        raise JSONTypeError(
            f"project.{field} must be true, false or absent, got {value!r}; it decides {decides}"
        )
    return value


def decode_worker_cores(value: JSONValue) -> int:
    """Decode a project's optional ``worker_cores``.

    Args:
        value: The key's value, or None when the key is absent.

    Returns:
        The cores one worker occupies, one when the key is absent.

    Raises:
        JSONTypeError: When the value is not a whole number of at least one:
            a boolean, a fraction or a zero is a misspelt declaration, and
            charging it would place work into cores the project already
            holds.
    """
    if value is None:
        return 1
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise JSONTypeError(
            f"project.worker_cores must be a whole number of at least 1 or absent, got "
            f"{value!r}; it is what each granted worker is charged against the node's cores"
        )
    return value


def decode_worker_cores_measurement(value: JSONValue, *, worker_cores: int) -> str | None:
    """Decode the measurement a project's ``worker_cores`` above one carries.

    Args:
        value: The key's value, or None when the key is absent.
        worker_cores: The project's decoded ``worker_cores``.

    Returns:
        The measurement, or None for a project of one core a worker.

    Raises:
        JSONTypeError: When a count above one carries no non-empty text, or
            a count of one carries any: the first is a number nobody can
            trace to a run, the second describes a declaration the project
            does not make.
    """
    if worker_cores == 1:
        if value is not None:
            raise JSONTypeError(
                f"project.worker_cores_measurement is {value!r} beside worker_cores 1; it "
                "records the run that set a count above one, so drop it or declare that count"
            )
        return None
    if not isinstance(value, str) or not value.strip():
        raise JSONTypeError(
            f"project.worker_cores {worker_cores} must carry worker_cores_measurement, the "
            f"measurement that set it, as non-empty text; got {value!r}"
        )
    return value


def decode_project_config(value: JSONValue) -> ProjectConfig:
    """Decode and validate one project's declaration.

    Args:
        value: Value produced by the JSON loader.

    Returns:
        The validated project.

    Raises:
        JSONTypeError: If the value is not an object, a field is missing or
            mistyped, or a field holds a number that cannot describe work.
            ``worker_ram_gb`` must be positive because it divides a node's
            free memory; ``minimum_workers`` must be at least one because a
            project needing zero workers is not a project; and
            ``expected_minutes`` must be positive because it sizes the lease
            and a zero would produce one that has already expired.
            ``required_tags`` must be present and is refused as
            :func:`~fleet.contracts.tags.decode_required_tags` describes;
            ``source`` must be present (null or an object) and is refused
            as :func:`~fleet.contracts.source.decode_project_source`
            describes.
    """
    if not isinstance(value, dict):
        raise JSONTypeError(f"project must be a JSON object, got {type(value).__name__}")
    if "source" not in value:
        raise JSONTypeError(
            "project must declare 'source', using null for a project with no remote. An "
            "absent key would read as no remote and refuse a queue job whose registry line "
            "was merely incomplete"
        )
    worker_ram_gb = require_float(value, "worker_ram_gb")
    if worker_ram_gb <= 0.0:
        raise JSONTypeError(
            f"worker_ram_gb must be positive, got {worker_ram_gb}; it divides a node's free "
            "memory to give a worker count"
        )
    minimum_workers = require_int(value, "minimum_workers")
    if minimum_workers < 1:
        raise JSONTypeError(
            f"minimum_workers must be at least 1, got {minimum_workers}; a project that needs "
            "no workers has no suite to dispatch"
        )
    expected_minutes = require_int(value, "expected_minutes")
    if expected_minutes < 1:
        raise JSONTypeError(
            f"expected_minutes must be at least 1, got {expected_minutes}; it sizes the lease, "
            "and a zero produces one that has already expired when it is taken"
        )
    worker_cores = decode_worker_cores(value.get("worker_cores"))
    required_tags = decode_required_tags(value.get("required_tags"), field="project.required_tags")
    loopback_only = decode_loopback_only(value.get("loopback_only"))
    shared_venv = decode_shared_venv(value.get("shared_venv"))
    if shared_venv and (loopback_only or NodeTag.DOCKER in required_tags):
        raise JSONTypeError(
            "project.shared_venv must not be true beside loopback_only or the docker tag: a "
            "loopback-only recipe runs through fleet-check-unit and a docker project's as "
            "execdocker, and the shared virtualenv's VIRTUAL_ENV reaches neither"
        )
    source = decode_project_source(value["source"], field="project.source")
    if shared_venv:
        require_fillable_deps(source)
    reads_host = decode_reads_host(value.get("reads_host"))
    return ProjectConfig(
        worker_ram_gb=worker_ram_gb,
        minimum_workers=minimum_workers,
        expected_minutes=expected_minutes,
        exclusive_resources=decode_names(
            value.get("exclusive_resources"), field="project.exclusive_resources"
        ),
        external_paths=decode_names(value.get("external_paths"), field="project.external_paths"),
        required_tags=required_tags,
        source=source,
        node=decode_pinned_node(value.get("node")),
        loopback_only=loopback_only,
        shared_venv=shared_venv,
        worker_cores=worker_cores,
        worker_cores_measurement=decode_worker_cores_measurement(
            value.get("worker_cores_measurement"), worker_cores=worker_cores
        ),
        release_artifact=decode_release_artifact(value.get("release_artifact")),
        mutation=decode_mutation_step(value.get("mutation_checker"), value.get("mutation_runner")),
        host_target=decode_host_target(value.get("host_target")),
        reads_host=reads_host,
        probe_target=decode_probe_target(value.get("probe_target")),
        docker_stages=decode_docker_stages(value.get("docker_stages")),
        nix_check_environment=decode_nix_check_environment(
            value.get("nix_check_environment"),
            reads_host=reads_host,
            required_tags=required_tags,
        ),
    )


__all__ = [
    "MAKE_TARGET",
    "ProjectConfig",
    "decode_loopback_only",
    "decode_pinned_node",
    "decode_project_config",
    "decode_reads_host",
    "decode_shared_venv",
    "decode_worker_cores",
    "decode_worker_cores_measurement",
    "encode_project_config",
    "lease_seconds",
    "run_ram_gb",
]
