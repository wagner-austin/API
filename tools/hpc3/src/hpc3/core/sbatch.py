"""Rendering a validated job spec into the batch script Slurm receives.

This module is where the contract's rules stop being assertions and become
the text that gets submitted. Two of them are visible in the output:

* ``--gres`` always carries the GPU model. There is no code path that emits a
  bare ``gpu:N``, because :class:`~hpc3.contracts.job.JobSpec` has no way to
  express one.
* ``--requeue`` appears exactly when the spec requested it, and the spec
  cannot request a long preemptible run without it.

The script body sets no error-handling policy of its own beyond ``set -u``.
It deliberately does NOT ``set -e``: the payload's exit status is what Slurm
records, and swallowing or transforming it here would hide a failed run behind
a successful job.
"""

from __future__ import annotations

import shlex

from platform_core.cluster_layout import qualified_name
from platform_core.determinism_env import (
    CUBLAS_DETERMINISTIC_WORKSPACE,
    CUBLAS_WORKSPACE_ENV_VAR,
    DETERMINISM_ENV_VAR,
    DETERMINISM_OFF,
    DETERMINISM_ON,
)
from platform_core.exported_env_audit import ExportedVariable

from hpc3.contracts.cluster import describe_gpu_request
from hpc3.contracts.dependency import dependency_argument
from hpc3.contracts.experiment import comment_fragment
from hpc3.contracts.job import JobSpec
from hpc3.core.image_exec import (
    APPTAINER_EXEC,
    APPTAINER_MODULE,
    gpu_arguments,
    mount_arguments,
    run_inside_image,
)

MINUTES_PER_HOUR = 60
MINUTES_PER_DAY = 1440

#: Every variable this wrapper ORIGINATES in the payload's environment, with
#: what the payload is expected to do with it.
#:
#: This is the single source of truth for the launcher-to-payload interface,
#: and it is pinned in both directions: ``test_exported_env_readers`` fails if
#: a rendered script exports a name absent here, and if a name here is absent
#: from every rendered script. Adding an export without declaring it, or
#: declaring one the renderer stopped emitting, is a test failure rather than
#: a discovery months later.
#:
#: ``purpose`` is not decoration. An exported variable nothing reads is
#: reported WITH the behaviour that is missing, because the name alone reads
#: as an unused constant when the actual defect is an unimplemented contract
#: -- which is how a declared checkpoint cadence satisfied a preemption guard
#: while no payload had ever seen it.
#:
#: ``PATH`` is deliberately absent and is not an exemption: it extends a
#: variable the operating system already set, so
#: :func:`~platform_core.exported_env_audit.modifies_existing` puts it out of
#: scope by the shape of its own assignment rather than by being listed.
#: WHAT WAS REMOVED ON 2026-09-04, AND THE RULE IT ESTABLISHES. Three names
#: were exported here and read by no payload in any repository:
#: ``HPC3_PROJECT``, ``HPC3_CHECKPOINT_STEPS`` and ``HPC3_RESTART_COUNT``.
#: They were offers -- surfaced so a payload could opt in -- and in five weeks
#: none did. An offer nobody took is indistinguishable from a working
#: interface when read from the launcher's side, which is how a declared
#: checkpoint cadence came to satisfy a preemption guard against payloads
#: that had never seen the number.
#:
#: They are not deleted ideas. When a payload resumes from a checkpoint, the
#: export returns IN THE SAME CHANGE AS ITS READER -- the declaration becomes
#: legal at the moment it becomes true, which is the rule this repository
#: already applies to run documents that may not name an image predating the
#: command they run.
#:
#: ``HPC3_JOB_NAME`` followed the same rule on 2026-12-08. Its one reader was
#: covenant-radar's optimizer, which named its history and result files per
#: job from it, and that service left with API's ML research archive (MCPs
#: board task 067cc19d); neither payload still registered, coax-drone nor
#: turkic-lstm, reads it.
EXPORTED_VARIABLES: tuple[ExportedVariable, ...] = (
    ExportedVariable(
        name=DETERMINISM_ENV_VAR,
        purpose="apply the determinism controls, and record which were applied",
    ),
    ExportedVariable(
        name=CUBLAS_WORKSPACE_ENV_VAR,
        purpose=(
            "read by cuBLAS itself when the handle is created, which is why it is "
            "exported before the process rather than set inside it"
        ),
    ),
    ExportedVariable(
        name="IMAGE_DIGEST",
        purpose="stamp the run fingerprint with the image that produced it",
    ),
    ExportedVariable(
        name="GIT_COMMIT",
        purpose="stamp the run with the commit whose code it executed",
    ),
)


def format_walltime(minutes: int) -> str:
    """Render a duration in the ``sbatch --time`` format.

    Args:
        minutes: Duration in minutes. Always positive: the job contract
            rejects a non-positive wall clock before rendering.

    Returns:
        ``HH:MM:SS`` under a day, ``D-HH:MM:SS`` at a day or more. Slurm
        accepts both; the day form is used above 24 hours because ``72:00:00``
        and ``3-00:00:00`` are the same duration but only one is legible at a
        glance in ``squeue``.
    """
    days, remainder = divmod(minutes, MINUTES_PER_DAY)
    hours, mins = divmod(remainder, MINUTES_PER_HOUR)
    if days > 0:
        return f"{days}-{hours:02d}:{mins:02d}:00"
    return f"{hours:02d}:{mins:02d}:00"


def exclude_directives(spec: JobSpec) -> list[str]:
    """Render the nodes a job must avoid, or nothing when it names none.

    One helper for both renderers rather than a line in each, so a single job
    and an array member cannot spell the restriction differently. No directive
    at all for an empty list: ``--exclude=`` is a usage error, not a no-op.

    Args:
        spec: The job, carrying ``exclude_nodes``.

    Returns:
        Zero or one ``#SBATCH --exclude`` line.
    """
    if spec["exclude_nodes"] == ():
        return []
    return [f"#SBATCH --exclude={','.join(spec['exclude_nodes'])}"]


def job_comment(spec: JobSpec) -> str:
    """Build the provenance string Slurm carries alongside the job.

    Kept to key=value pairs joined by semicolons, with no spaces: ``sbatch``
    takes ``--comment`` as a single token, and a space would silently truncate
    everything after it into a different argument.

    Args:
        spec: The spec being rendered.

    Returns:
        A compact provenance string naming the project, the hardware asked
        for, the environment the payload runs in, and what the run is -- so a
        row found in the queue answers "which experiment is this" without a
        ledger to hand. The experiment fragment is truncated if long.

        Readable through ``scontrol show job <id>`` and ``squeue -o %k``,
        and **only while the job is live**. It does NOT survive into
        accounting on HPC3: ``AccountingStoreFlags`` is unset there, so
        ``sacct -o Comment`` returns empty for every job, finished or not.
        Measured 2026-08-23, after this docstring had claimed otherwise.
        That is precisely why the ledger exists and why nothing in this
        package reads provenance back from the cluster.
    """
    image = spec["image"]
    # A directory path names a place that can be rebuilt under the same name;
    # a digest names bytes. When the job runs in an image, the digest is the
    # honest answer to "which environment is this", so it is what the queue
    # carries. Truncated because --comment is one token and the full 64
    # characters would crowd out the experiment fragment that follows.
    runtime = spec["env_path"] if image is None else f"sif:{image['sha256'][:12]}"
    return (
        f"project={spec['project']}"
        f";gpu={describe_gpu_request(spec['gpu'])}"
        f";cpus={spec['cpus']}"
        f";env={runtime}"
        f";det={'on' if spec['deterministic'] else 'off'}"
        f";exp={comment_fragment(spec['experiment'])}"
    )


def determinism_exports(spec: JobSpec) -> list[str]:
    """Build the environment lines a deterministic run needs before it starts.

    Args:
        spec: The spec being rendered.

    Returns:
        The export lines. The posture variable is written either way, so the
        payload reads what was asked of it rather than inferring it from the
        presence of the cuBLAS variable -- absent is a state, not a message,
        and a payload that guessed would silently train the other record.

        Its name comes from :mod:`platform_core.determinism_env`, which is
        also where the trainer reads it. One definition, so the two cannot
        drift into a launcher that exports a variable nothing reads.
    """
    if not spec["deterministic"]:
        return [f'export {DETERMINISM_ENV_VAR}="{DETERMINISM_OFF}"']
    return [
        f'export {DETERMINISM_ENV_VAR}="{DETERMINISM_ON}"',
        f'export {CUBLAS_WORKSPACE_ENV_VAR}="{CUBLAS_DETERMINISTIC_WORKSPACE}"',
    ]


def image_digest_export(spec: JobSpec) -> list[str]:
    """Build the line that tells the payload which image it is running in.

    The image cannot compute its own digest from inside itself -- the digest
    covers the whole squashfs, including whatever would be doing the
    computing. The launcher knows it, because the spec pins it, so the
    launcher is where it comes from.

    Read by ``model_trainer.core.run_fingerprint.capture_run_fingerprint``
    for the field that decides whether two measured numbers may be
    subtracted. That field previously held the code COMMIT, which is a
    different question: a commit says which code was built, a digest says
    which environment ran it, and two runs sharing a commit can differ in
    torch. This is the variable that makes the distinction real.

    Args:
        spec: The spec being rendered.

    Returns:
        The export line, or nothing for a host run. Nothing rather than an
        empty export: the trainer reads unset as "unknown", which is the
        truth for a directory environment that has no digest, and an
        exported empty string would say the same thing less clearly.
    """
    image = spec["image"]
    if image is None:
        return []
    return [f'export IMAGE_DIGEST="{image["sha256"]}"']


def runtime_module_lines(spec: JobSpec) -> list[str]:
    """Load whatever the job's runtime needs before anything uses it.

    ``apptainer`` is a module on HPC3 rather than on the default PATH --
    ``which apptainer`` returns nothing on a login node until it is loaded --
    so an image run that skipped this fails with "command not found" on a
    cluster that has it installed. Emitted before the provenance export
    because that export reads the commit stamp through ``apptainer exec``.

    Args:
        spec: The spec being rendered.

    Returns:
        The lines, empty for a host run.
    """
    if spec["image"] is None:
        return []
    return [f"module load {APPTAINER_MODULE}"]


def payload_lines(spec: JobSpec) -> list[str]:
    """Render the payload, wrapped in its runtime.

    A host run puts the environment's ``bin`` on PATH and executes the
    command directly. An image run executes it through ``apptainer exec``,
    setting PATH inside the container -- ``env_path`` is then a container
    path the job contract has already refused to place under a bind-mounted
    root, so it survives the mounts the cluster applies.

    Args:
        spec: The spec being rendered.

    Returns:
        The lines that run the payload and nothing else.

        The image is named by PATH here, not by digest, because apptainer
        takes a file. The digest is recorded in ``--comment``, so the queue
        says which image a job is running and a later reader can check the
        file still matches it.
    """
    image = spec["image"]
    env_bin = f"{spec['env_path']}/bin"
    if image is None:
        return [f'export PATH="{env_bin}:$PATH"', "", spec["command"]]
    lines = [f"{APPTAINER_EXEC} \\"]
    # A container carries CUDA but not the DRIVER, which lives in the host
    # kernel. Without --nv a GPU job starts on a node with a working card and
    # dies reporting "Found no NVIDIA driver on your system" -- one line below
    # a prologue that printed the card, because the prologue ran outside.
    lines.extend(f"    {argument} \\" for argument in gpu_arguments(spec["gpu"]))
    # Binds come from image_exec so this and the preflight probe cannot drift
    # into mounting different directories -- a preflight that verified an
    # environment the job then could not reach would be worse than none.
    lines.extend(f"    {argument} \\" for argument in mount_arguments(image))
    lines.extend(
        [
            f"    {shlex.quote(image['path'])} \\",
            f'    env PATH="{env_bin}:$PATH" \\',
            f"    {spec['command']}",
        ]
    )
    return lines


def code_provenance_export(spec: JobSpec) -> str:
    """Build the line that tells the payload which code it is running.

    The trainer stamps ``GIT_COMMIT`` into every manifest it writes, and
    prefers this variable precisely because a deployed environment carries
    no ``.git`` for ``git rev-parse`` to answer from. Nothing set it, so
    ``git_commit`` was null in every artifact HPC3 has produced -- including
    both MI arms of 2026-08-25, whose 462 MB tarballs cannot say which
    trainer built them.

    The value is read from a file INSIDE the environment rather than passed
    down from the submitter. Those are routinely different commits: the
    submitter's working tree moves every time someone edits, while the env
    changes only when a wheel is installed into it. Recording the submitter's
    HEAD would be the lock-versus-manifest failure one layer down -- a record
    of intent presented as a record of fact.

    Args:
        spec: The spec being rendered.

    Returns:
        An export whose value is empty when the environment carries no stamp.
        Empty is correct there: the trainer reads an unset or empty variable
        as "not stamped" and records null, which is true, rather than
        inventing a commit that never built anything.
    """
    stamp = f"{spec['env_path']}/GIT_COMMIT"
    image = spec["image"]
    # For an image run the stamp lives INSIDE the image, at a container path.
    # A bare `cat` would look on the host, find nothing, and export empty --
    # reporting an image that does know its commit as unstamped.
    command = f"cat {shlex.quote(stamp)}"
    reader = command if image is None else run_inside_image(image, command)
    return f"export GIT_COMMIT=\"$({reader} 2>/dev/null || echo '')\""


def render_sbatch(spec: JobSpec, *, log_dir: str, charge_account: str) -> str:
    """Render a validated job spec into a batch script.

    Args:
        spec: A spec that has already passed
            :func:`~hpc3.contracts.job.decode_job_spec`. Every rule the
            rendered script relies on was enforced there, so nothing is
            re-checked here.
        log_dir: Absolute directory on the cluster for stdout and stderr.
        charge_account: The Slurm account to bill, or empty for none. Emitted
            only when non-empty: a billed partition refuses a job that names
            no account ("please specify charge account"), and a FREE partition
            on this cluster refuses one that names an account it is not
            associated with, so neither an always-on nor an always-off
            directive is correct.

    Returns:
        The complete script text, LF-terminated: a CRLF shebang makes the
        cluster's kernel
        report the interpreter as missing, which reads as a broken image
        rather than a line-ending problem.
    """
    label = qualified_name(spec["project"], spec["name"])
    gpu = spec["gpu"]
    directives = [
        "#!/bin/bash -l",
        # The project prefix is what makes `squeue` legible on a cluster 102
        # other people share, and what tells us which body of work a row
        # belongs to when several are running at once.
        f"#SBATCH -J {label}",
        # Slurm surfaces this through `scontrol show job` and `squeue -o %k`
        # while the job is live, so a job carries its own provenance rather
        # than requiring whoever finds it to reconstruct what it was for. It
        # does not reach accounting -- see `job_comment` -- which is what the
        # ledger is for.
        f"#SBATCH --comment {job_comment(spec)}",
        f"#SBATCH -p {spec['partition']}",
        *([] if charge_account == "" else [f"#SBATCH --account={charge_account}"]),
        # No --gres line at all for a CPU-only job. An empty or zero-valued
        # one is not the same thing: `--gres=gpu:0` is a GPU request for none,
        # which Slurm may still route to a GPU partition's accounting.
        *([] if gpu is None else [f"#SBATCH --gres=gpu:{gpu['model']}:{gpu['count']}"]),
        *exclude_directives(spec),
        f"#SBATCH -c {spec['cpus']}",
        f"#SBATCH --mem={spec['mem_gb']}G",
        f"#SBATCH -t {format_walltime(spec['minutes'])}",
        f"#SBATCH -o {log_dir}/{label}-%j.out",
        f"#SBATCH -e {log_dir}/{label}-%j.err",
    ]
    depends_on = spec["depends_on"]
    if depends_on is not None:
        directives.append(f"#SBATCH --dependency={dependency_argument(depends_on)}")
        # Never emitted without the line above, and never omitted when it is
        # present. Without it Slurm parks an unsatisfiable dependency in the
        # queue forever on `DependencyNeverSatisfied` -- 261 of 621 pending
        # GPU jobs on HPC3 in one sample -- where it holds a QOS slot and
        # looks exactly like a job that is merely waiting its turn.
        directives.append("#SBATCH --kill-on-invalid-dep=yes")

    if spec["requeue"]:
        directives.append("#SBATCH --requeue")

    body = [
        "",
        "# Undefined variables are a bug, not a default. No `set -e`: the",
        "# payload's exit status is what Slurm records, and this wrapper must",
        "# not convert a failed run into a successful job.",
        "set -u",
        "",
        # Determinism is declared here and applied by the payload, because the
        # switch that matters is a torch call this submitter cannot make. What
        # the submitter CAN do is guarantee the half that must precede the
        # process: cuBLAS reads its workspace variable once, when the handle is
        # created, so setting it after CUDA has started is accepted in silence
        # and does nothing. Exported here it cannot be too late, and it cannot
        # be forgotten by a payload that only remembers the torch half --
        # which fails loudly, because deterministic mode raises when the
        # variable is absent.
        *determinism_exports(spec),
        *runtime_module_lines(spec),
        *image_digest_export(spec),
        code_provenance_export(spec),
        "",
        'echo "host      $(hostname)"',
        'echo "job       ${SLURM_JOB_ID:-none}"',
        # Read from Slurm's own variable rather than re-exported under a name
        # of ours. Slurm increments this each time it requeues a job, so a
        # preempted run re-enters with a non-zero value and the log says so.
        # It was exported as HPC3_RESTART_COUNT for a payload to resume from,
        # and no payload in five weeks ever read it; an export that exists so
        # that one line can echo it is a log statement wearing an interface's
        # clothes. When a payload does resume, the export returns in the same
        # change as its reader.
        'echo "restart   ${SLURM_RESTART_COUNT:-0}"',
        # Echoed as well as exported: the manifest inside a tarball is the
        # durable record, but a log line answers "what did THIS job run"
        # without unpacking 462 MB, and it is visible while the job is live.
        'echo "commit    ${GIT_COMMIT:-<unstamped>}"',
        # A CPU node has no nvidia-smi, and calling it there writes a
        # command-not-found to stderr on every run -- which trains whoever
        # reads these logs to ignore stderr, on the one stream a real failure
        # arrives by.
        *(
            ['echo "gpu       cpu-only"']
            if gpu is None
            else [
                'echo "gpu       ' + gpu["model"] + '"',
                "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
            ]
        ),
        "date -Is",
        "",
        *payload_lines(spec),
        "rc=$?",
        "",
        "date -Is",
        'echo "exit      $rc"',
        "exit $rc",
    ]
    return "\n".join([*directives, *body]) + "\n"


__all__ = [
    "MINUTES_PER_DAY",
    "MINUTES_PER_HOUR",
    "code_provenance_export",
    "determinism_exports",
    "exclude_directives",
    "format_walltime",
    "image_digest_export",
    "job_comment",
    "payload_lines",
    "render_sbatch",
    "runtime_module_lines",
]
