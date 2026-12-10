"""Reading the workspace document every command starts from.

Shared by all five entry points, which is the point: they cannot disagree
about where the nodes are or which ledger records them, because they read the
same registry through the same function (the registry is a directory since
MCPs board task 4a78c916; :mod:`fleet.core.workspace_files` assembles it).

The registry is located relative to the process and the paths inside it
relative to the directory holding it, so a workspace can live beside the
records it describes and be used from any working directory. That resolution happens here
rather than in the contract, because a contract that resolved paths could not
be decoded from a string in a test without inventing a directory for it.
"""

from __future__ import annotations

import pathlib
from collections.abc import Sequence

from platform_core import cli_args

from fleet.contracts.host_claim import HostClaim, LaunchingPlan
from fleet.contracts.ledger import LedgerEntry
from fleet.contracts.project import ProjectConfig
from fleet.contracts.workspace import FleetWorkspace, decode_fleet_workspace, require_project
from fleet.core import host_claims, retire_owed, scratch, spec_records
from fleet.core.workspace_files import read_workspace_document

CONFIG_FLAG = "--config"
"""The one flag every command shares."""

RECORDS_FLAG = "--records-dir"
"""The directory the records resolve against, for a document read elsewhere.

Given by :mod:`fleet.cli.rolled` and by nothing else (board task 465689f5).
A tick runs the agents against the rolled commit's own registry,
extracted to a scratch directory per commit, while the ledger, the feed and
the leases are this machine's running state and stay beside the checkout's
document: resolved against the extraction, every roll would start the fleet
on empty records, forgetting every lease it holds. Without the flag the
records resolve against the document's own directory, as they always have.
"""


class LoadedWorkspace:
    """A decoded workspace and the three paths it points at.

    A small class rather than a TypedDict because its three path properties
    are DERIVED -- each resolves a declared string against the document's own
    directory -- and a TypedDict of already-resolved paths would either need a
    second constructor function or would let a caller build one whose paths
    disagree with its workspace.

    Attributes:
        workspace: The validated document.
        registry: The registry directory it was read from, whose files a
            command hands on to a reader of its own (the netboot arm reads
            ``machines`` there).
        directory: The directory its relative paths resolve against: the
            registry's parent, or the one ``--records-dir`` named.
    """

    workspace: FleetWorkspace
    registry: pathlib.Path
    directory: pathlib.Path

    def __init__(
        self, workspace: FleetWorkspace, registry: pathlib.Path, directory: pathlib.Path
    ) -> None:
        """Hold a decoded workspace and where it came from.

        Args:
            workspace: The validated document.
            registry: The registry directory it was read from.
            directory: The directory its relative paths resolve against.
        """
        self.workspace = workspace
        self.registry = registry
        self.directory = directory

    def _resolve(self, declared: str) -> pathlib.Path:
        """Resolve one declared path against the document's directory.

        Args:
            declared: The path as the document spells it.

        Returns:
            An absolute path. An already-absolute declaration is returned
            unchanged, which is what ``/`` on a Path does.
        """
        return self.directory / declared

    @property
    def ledger(self) -> pathlib.Path:
        """Absolute path to the append-only dispatch record.

        Returns:
            The resolved path.
        """
        return self._resolve(self.workspace["ledger"])

    @property
    def feed(self) -> pathlib.Path:
        """Absolute path to the append-only event stream.

        Returns:
            The resolved path.
        """
        return self._resolve(self.workspace["feed"])

    @property
    def archives(self) -> pathlib.Path:
        """Directory the staging archives are built in.

        OUTSIDE THE REPOSITORY, and it took two wrong answers to get here. An
        archive is pure scratch: tar writes it, its bytes are read once and
        sent to a node, and nothing ever opens it again.

        Built beside the workspace document, a 20.7 MB archive landed in
        ``tools/fleet/``, showed up untracked in everybody's ``git status``,
        and was STAGED BY THE NEXT DISPATCH -- which arrived at 42.5 MB
        carrying its predecessor. Moving them under ``runs/`` and excluding
        that directory from staging fixed the size and broke something worse:
        ``tools/hpc3`` commits 294 run documents under ``tools/hpc3/runs``,
        force-added past the monorepo's ``**/runs/`` ignore, and its suite
        reads them. A dispatch that hid them failed four tests on lavender for
        a reason that looked like hpc3's fault.

        A scratch file inside the tree being staged is the whole error, and
        excluding a directory to compensate is how a fix becomes a second bug.
        Out of the repository, nothing needs excluding.

        AND IN MEMORY ON LINUX (MCPs board task fb505198): under the scratch
        root, which is ``/dev/shm`` there. In ``/tmp`` these archives were
        written to the hub's SSD at about 370 GiB a day, measured on
        diphtheria on 2026-10-24, each read back once to be sent. A file a
        killed runner leaves is removed by the rolled launcher's reaper
        (:mod:`fleet.core.scratch`).

        Returns:
            The scratch directory, named so a person who finds it knows what
            left it there.
        """
        return scratch.directory(scratch.ARCHIVES_DIR)

    @property
    def mirrors(self) -> pathlib.Path:
        """Directory holding one bare git mirror per exportable project.

        A mirror is this machine's own cache of what the remotes serve:
        history, not source, and never staged (the archive is read out of
        it by ``git archive``, so the mirror itself is not in any tree a
        dispatch carries).

        DECLARED APART FROM THE RECORDS (MCPs board task 5280a25d). It sat
        beside the ledger under ``runs/``, which the hub mounts from
        emerald, so the first job of every push gate fetched the pushed
        commit onto emerald's disks while every other job of the gate
        waited its turn behind it: on 2026-11-06, with emerald's disks
        saturated, that one fetch held the turn 20 s at 15:57Z and 8 s at
        16:02Z, where the same fetch takes 0.86 s on the hub's own disk.
        A cache rebuilt from the remotes is not a record the hub must keep
        off its machines.

        Returns:
            The resolved directory.
        """
        return self._resolve(self.workspace["mirrors"])

    @property
    def host_claims(self) -> pathlib.Path:
        """Directory holding each host's claims under way and its claim turn.

        Beside the ledger, because both runners of a host read the same
        ledger and must read the same claims (:mod:`fleet.core.host_claims`).

        Returns:
            The resolved directory.
        """
        return self.ledger.parent / host_claims.HOST_CLAIMS_DIRECTORY

    @property
    def retires(self) -> pathlib.Path:
        """Absolute path to the append-only record of retires owed and done.

        Beside the ledger, because it is this machine's running state as the
        ledger is: every run's directory from its lease until a retire of it
        is done (:mod:`fleet.core.retire_owed`, MCPs board tasks 8776b828
        and 3d9eec0d).

        Returns:
            The resolved path.
        """
        return self.ledger.parent / retire_owed.RETIRES_FILE

    @property
    def leases(self) -> pathlib.Path:
        """Absolute path to the live lease file.

        Returns:
            The resolved path.
        """
        return self._resolve(self.workspace["leases"])

    @property
    def run_specs(self) -> pathlib.Path:
        """Directory holding the spec each claimed or running spec job runs under.

        Beside the ledger, as the host claims are, because both runners of a
        host read them (:mod:`fleet.core.spec_records`, MCPs board task
        30ca8546).

        Returns:
            The resolved directory.
        """
        return spec_records.beside(self.ledger)

    def plan_of(self, holder: str, project: str) -> ProjectConfig | None:
        """The plan a claim or a run holds: its kept spec's, else its registered project's.

        The one resolver every reader of a host claim or a ledger row asks,
        so a check claimed by its spec is charged, collected and settled
        under that spec on every later tick.

        Args:
            holder: :func:`fleet.core.spec_records.job_holder` of a claim's
                job, or :func:`fleet.core.spec_records.run_holder` of a run.
            project: The project the record names.

        Returns:
            The plan, or None when neither a kept spec nor the registry
            declares it.
        """
        kept = spec_records.plan(self.run_specs, holder)
        return kept if kept is not None else self.workspace["projects"].get(project)

    def run_plan(self, row: LedgerEntry) -> ProjectConfig | None:
        """The plan a ledger row's run runs under (:meth:`plan_of`).

        Args:
            row: A ledger row.

        Returns:
            The plan, or None when neither a kept spec nor the registry
            declares its project.
        """
        return self.plan_of(spec_records.run_holder(row["run_id"]), row["project"])

    def require_plan_of(self, holder: str, project: str) -> ProjectConfig:
        """The plan a claim or a run holds, which must be known (:meth:`plan_of`).

        Args:
            holder: The claim's or the run's holder name.
            project: The project the record names.

        Returns:
            The plan.

        Raises:
            AppError: ``WORKSPACE_PROJECT_UNKNOWN`` from
                :func:`fleet.contracts.workspace.require_project` when
                neither a kept spec nor the registry declares the project.
        """
        found = self.plan_of(holder, project)
        return found if found is not None else require_project(self.workspace, project)

    def require_run_plan(self, row: LedgerEntry) -> ProjectConfig:
        """The plan a ledger row's run runs under, which must be known.

        Args:
            row: A ledger row.

        Returns:
            The plan (:meth:`require_plan_of`).

        Raises:
            AppError: ``WORKSPACE_PROJECT_UNKNOWN`` as :meth:`require_plan_of`.
        """
        return self.require_plan_of(spec_records.run_holder(row["run_id"]), row["project"])

    def launching_plans(self, claims: Sequence[HostClaim]) -> tuple[LaunchingPlan, ...]:
        """The projects and plans of a host's claims under way.

        Args:
            claims: The host's live claims
                (:func:`fleet.core.host_claims.live_claims`).

        Returns:
            Each claim's project and the plan it holds (:meth:`require_plan_of`
            of its job's holder), in the claims' order.

        Raises:
            AppError: ``WORKSPACE_PROJECT_UNKNOWN`` as :meth:`require_plan_of`.
        """
        return tuple(
            LaunchingPlan(
                project=claim["project"],
                plan=self.require_plan_of(
                    spec_records.job_holder(claim["job_id"]), claim["project"]
                ),
            )
            for claim in claims
        )


def load_workspace(parsed: dict[str, str]) -> LoadedWorkspace:
    """Read and validate the registry directory named on the command line.

    Args:
        parsed: Flags already read from the command line; ``--config`` names
            the registry directory (:mod:`fleet.core.workspace_files`).

    Returns:
        The validated workspace, its record paths resolved against
        ``--records-dir`` when given and otherwise against the directory
        holding the registry, ``tools/fleet``, where they resolved when the
        registry was one file beside them.

    Raises:
        ValueError: If ``--config`` was not given.
        JSONTypeError: If the registry is not a valid workspace.
        OSError: If a registry file cannot be read. Propagated rather than
            translated: the message names the path and the reason, which is
            the whole diagnostic.
    """
    path = pathlib.Path(cli_args.require_flag(parsed, CONFIG_FLAG)).resolve()
    value = read_workspace_document(path)
    records = parsed.get(RECORDS_FLAG)
    directory = path.parent if records is None else pathlib.Path(records).resolve()
    return LoadedWorkspace(decode_fleet_workspace(value), path, directory)


__all__ = ["CONFIG_FLAG", "RECORDS_FLAG", "LoadedWorkspace", "load_workspace"]
