"""A Linux node's capacity probe body: its free memory, cores, pressures and reservations.

FREE MEMORY IS ``MemAvailable`` (MCPs board tasks a282400d and d111690a), the
kernel's estimate of what a new process can take, which already excludes
everything the corvis stack holds. A constant reservation for the stack on top
of it counted the stack twice: diphtheria's 16 GB, set on 2026-09-20
(78e6e8d2e, repo API) before the stack's backends moved in, refused every
dispatch once they had (179 ``NODE_OWNER_RESERVED`` ticks by 18:30Z on
2026-09-29). The node's own ``budget.reserved_ram_gb`` is the only memory the
capacity check holds back, for whoever uses the machine.

WHY NO CAPPED CONTAINER'S HEADROOM IS CHARGED. From 2026-09-29 the probe also
took off what each memory-capped stack container could still grow into
(``memory.max`` minus its ``anon`` and ``shmem``), so a job would never meet a
worker growing to its cap. On colossus that held back 17.13 GiB of an idle
host's 19.59 available (8d3e4b16, measured 2026-10-15), leaving fleet jobs
about 2.5 GiB of a 31 GB machine for memory nothing was using. The kernel now
decides who yields instead: every check runs at ``OOMScoreAdjust=1000``
(MCPs ``scripts/host/lib/cpu-shares.sh``), so when a stack container grows
into a job the job is ended first, and its runner gives it back to the queue
(:func:`fleet.core.linux_unit_end.killed_for_memory`); the compose caps stay
as runaway containment. The charge had in fact stopped on 2026-10-22, when
MCPs 96bea26be moved every container under ``system-corvis.slice`` or
``system-dispatch.slice`` and its ``system.slice/docker-*.scope`` glob matched
none: measured on colossus on 2026-10-25, it read 0 scopes there and 8 under
``system-corvis.slice``, and charged 0.000 GiB.

THE ROOTS ARE VARIABLES ON THEIR OWN LINES so a test can point the script at a
fake ``meminfo``, pressure files and reservations and run it for real under
``sh``; nothing is substituted into it in production. The division to
gibibytes with three decimals happens in ``awk``, the one shape the parser
reads.

THE NODE'S CPU PRESSURE IS READ, NOT INFERRED FROM ITS LOAD (MCPs board task
2ce5dc13). ``cpu_pressure_pct`` is the ``some avg60`` of
``/proc/pressure/cpu``: the share of the last minute in which at least one
runnable task waited for a CPU, which is the slowdown a suite placed there
meets, where a load average counts tasks without saying whether they waited.
A kernel without the file, or a file without a ``some`` line, does not read
as a calm node: the first ends the probe under ``set -e`` with ``awk``'s own
message, the second prints the field empty, which :mod:`fleet.core.probe`
refuses as not a number. Measured 2026-10-16 every linux node carries it:
diphtheria ``some avg60=9.33``, colossus ``0.01``, lavender-wsl ``2.99``.

ITS I/O PRESSURE IS READ THE SAME WAY (MCPs board task 814c4555).
``io_pressure_pct`` is the ``some avg60`` of ``/proc/pressure/io``, the share
of the last minute in which at least one task stalled on the disk, which the
CPU reading does not see: on 2026-10-18 diphtheria read 14 percent CPU and 69
percent I/O while a database dump and a VM install shared its disk, and a
check placed there ran five times its usual time. It is printed after the
CPU reading and fails the same ways.

THE CPUS A CHECK MAY USE ARE READ FROM SYSTEMD (MCPs board task d77b8c73).
A check runs in ``system-dispatch-checks.slice`` under
``system-dispatch.slice``, and a CPU quota on either bounds it whatever the
node's core count says. On 2026-11-01 at 11:01:36Z a session capped loki's
check slice at runtime (``systemctl set-property --runtime ... CPUQuota=100%``)
for the operator's gameplay on battery, the probe went on reporting 16
cores, and loki kept claiming checks with 6 workers on one CPU:
packages/maketools ran 304, 362 and 341 s of its 300 s budget there, against
64 to 77 s before the cap and 97 s on colossus. ``check_cpu_quota`` is the
smaller of the two slices' ``CPUQuotaPerSecUSec`` in cores, ``max`` when
neither has one. It is read from systemd rather than from the slice's
``cpu.max`` because a slice's cgroup exists only while a unit runs in it,
and a quota set on it before the first check after a boot already applies.
A value the reading cannot parse prints the field empty, which
:mod:`fleet.core.probe` refuses as not a number, never as no quota.

WHETHER THE NODE RUNS ON ITS BATTERY IS READ FROM THE KERNEL (MCPs board
task 3268afdf). ``on_battery`` is ``yes`` when a ``/sys/class/power_supply``
entry whose ``type`` is ``Battery`` reads ``status`` ``Discharging`` and no
external supply (any other ``type``: ``Mains``, or a ``USB`` port the
machine sinks power from) reads ``online`` ``1``, and ``no`` otherwise, a
node with no battery included. On 2026-11-03 loki, off its charger, ran
back-to-back NixOS VM checks at 23 to 32 W, its battery falling from 35 to
30 percent in seven minutes, and nothing in the probe said it was not on
mains. ``Discharging`` alone does not say the machine runs from the cell:
lenovold's firmware conservation mode holds its battery near full on mains,
and at 2026-11-04T03:06Z its BAT0 read ``Discharging`` at 93 percent while
its ADP0 read ``online`` 1, so the battery's status refused a node on its
charger until the adapter was read beside it. A battery whose ``scope`` is
``Device`` is a peripheral's (a wireless mouse or keyboard), not the
machine's, and is skipped, as is any supply of that scope.

WHETHER THE NODE REACHES THE INTERNET IS ASKED FROM THE NODE (MCPs board
task e70cdf05, :mod:`fleet.core.linux_egress_probe`): curl asks each package
index a check's setup downloads from, after the battery and before the
reservations, so a reservation file that ends the probe has already printed it.

THE NODE'S RESERVATIONS ARE CHARGED LAST (MCPs board task 84a2b690,
:mod:`fleet.core.reservations` for the file and why). Each live
``.reservation`` file's ``cores`` are summed into ``reserved_cores``, which
the capacity check takes off the node's cores; an expired one counts
nothing. A file the probe cannot read prints ``reservation_unreadable=`` with
its path and ends the probe, so the node's reading is refused by name rather
than read as holding nothing; one its holder removed before the probe read
it was released, and counts nothing (MCPs board task bedb67c2).
"""

from __future__ import annotations

from fleet.core import reservations
from fleet.core.linux_egress_probe import EGRESS_PROBE_PART
from fleet.core.linux_gpu_probe import GPU_PROBE_PART
from fleet.core.linux_host_env_probe import HOST_ENV_PROBE_PART
from fleet.core.linux_store_probe import STORE_PROBE_PART

#: Where the probe reads memory from; the test replaces it.
MEMINFO_LINE = "meminfo=/proc/meminfo\n"

#: Where the probe reads CPU pressure from; the test replaces it.
PRESSURE_LINE = "pressure=/proc/pressure/cpu\n"

#: Where the probe reads I/O pressure from; the test replaces it.
IO_PRESSURE_LINE = "io_pressure=/proc/pressure/io\n"


def _some_avg60(path_variable: str, field: str) -> str:
    """The lines that print one pressure file's ``some avg60`` as ``field``.

    Args:
        path_variable: The shell variable holding the file's path.
        field: The field the reading is printed as.

    Returns:
        An ``awk`` reading of the ``some`` line's ``avg60=`` and its
        ``printf``, empty when the file has no such line.
    """
    return (
        f'{field}=$(awk \'$1 == "some" {{ for (i = 2; i <= NF; i++)'
        + f' if (sub(/^avg60=/, "", $i)) print $i }}\' "${path_variable}")\n'
        + f"printf '{field}=%s\\n' \"${field}\"\n"
    )


#: The CPU then the I/O ``some avg60`` readings, printed after the cores
#: they are weighed beside.
PRESSURE_PART = (
    PRESSURE_LINE
    + _some_avg60("pressure", "cpu_pressure_pct")
    + IO_PRESSURE_LINE
    + _some_avg60("io_pressure", "io_pressure_pct")
)

#: Where the probe reads the check slices' CPU quotas from; the test replaces
#: it. ``systemctl show`` prints each unit's value on its own line, a blank
#: line between them, and ``infinity`` for a slice without one.
CHECK_QUOTA_LINE = (
    "check_quota=$(systemctl show system-dispatch-checks.slice system-dispatch.slice"
    " --property=CPUQuotaPerSecUSec --value)\n"
)

#: The smaller of the quotas in cores: ``1s`` of CPU time a second is one
#: core, ``500ms`` half of one. ``max`` when both read ``infinity``; empty
#: when a value is in no unit this reads, or when there is none.
CHECK_QUOTA_PART = (
    CHECK_QUOTA_LINE
    + "check_cpu_quota=$(printf '%s\\n' \"$check_quota\" | awk '"
    + "function cores(v) { if (v ~ /^[0-9.]+us$/) return substr(v, 1, length(v) - 2) / 1000000;"
    + " if (v ~ /^[0-9.]+ms$/) return substr(v, 1, length(v) - 2) / 1000;"
    + " if (v ~ /^[0-9.]+s$/) return substr(v, 1, length(v) - 1) + 0; return -1 }"
    + " NF == 0 { next }"
    + ' $1 == "infinity" { seen = 1; next }'
    + " { c = cores($1); if (c < 0) { bad = 1; next } seen = 1;"
    + ' if (least == "" || c < least) least = c }'
    + ' END { if (bad || !seen) exit; if (least == "") print "max"; else printf "%.3f\\n", least }'
    + "')\n"
    + "printf 'check_cpu_quota=%s\\n' \"$check_cpu_quota\"\n"
)

#: Where the probe reads the node's power supplies from; the test replaces it.
POWER_SUPPLY_LINE = "power_supply=/sys/class/power_supply\n"

#: ``on_battery=yes`` when a system battery among the supplies is discharging
#: and no external supply reads ``online`` 1, else ``no``. A supply without a
#: readable ``type`` is skipped, and so is a device's own battery (``scope``
#: ``Device``: a wireless mouse or keyboard), and a directory with no
#: supplies at all leaves the glob unmatched, which reads as ``no``.
BATTERY_PART = (
    POWER_SUPPLY_LINE
    + "discharging=no\n"
    + "external=no\n"
    + 'for supply in "$power_supply"/*; do\n'
    + '  [ -r "$supply/type" ] || continue\n'
    + '  if [ -r "$supply/scope" ] && [ "$(cat "$supply/scope")" = Device ]; then\n'
    + "    continue\n"
    + "  fi\n"
    + '  if [ "$(cat "$supply/type")" = Battery ]; then\n'
    + '    if [ -r "$supply/status" ] && [ "$(cat "$supply/status")" = Discharging ]; then\n'
    + "      discharging=yes\n"
    + "    fi\n"
    + '  elif [ -r "$supply/online" ] && [ "$(cat "$supply/online")" = 1 ]; then\n'
    + "    external=yes\n"
    + "  fi\n"
    + "done\n"
    + "on_battery=no\n"
    + 'if [ "$discharging" = yes ] && [ "$external" = no ]; then\n'
    + "  on_battery=yes\n"
    + "fi\n"
    + "printf 'on_battery=%s\\n' \"$on_battery\"\n"
)

#: Where the probe reads the node's reservations from; the test replaces it.
RESERVATIONS_LINE = f'reservations="$HOME/{reservations.DIRECTORY}"\n'

#: The reservations' sum, after the body's other fields, so an unreadable
#: file ends the probe with them already printed; the dialect's CI-slice
#: lines come after the body and are not printed then, which costs nothing,
#: since the node's reading is refused.
#:
#: A file is asked whether it is there only once awk has failed on it (MCPs
#: board task bedb67c2): a holder removes its file as its work ends, and the
#: hub runner's runs do so many times an hour, so a file the glob listed and
#: its holder then removed is released, not unreadable, whereas a test before
#: awk left a window in which awk found it gone (gawk: "cannot open file",
#: exit 2) and the node's reading was refused. The same test skips the glob's
#: own pattern when the directory holds no reservation. awk's own complaint
#: is not printed: a gone file is no fault, and a file still there that awk
#: could not read is named in ``reservation_unreadable=``.
RESERVATIONS_PART = (
    RESERVATIONS_LINE
    + "now=$(date +%s)\n"
    + "reserved=0\n"
    + f'for reservation in "$reservations"/*{reservations.SUFFIX}; do\n'
    + '  if ! held=$(awk -F= -v now="$now" \''
    + '$1 == "cores" { cores = $2 } $1 == "until_unix" { ends = $2 }'
    + " END { if (cores !~ /^[0-9]+$/ || ends !~ /^[0-9]+$/) exit 1;"
    + ' if (ends + 0 > now + 0) print cores + 0; else print 0 }\' "$reservation"'
    + " 2>/dev/null); then\n"
    + '    [ -e "$reservation" ] || continue\n'
    + f"    printf '{reservations.UNREADABLE_FIELD}=%s\\n' \"$reservation\"\n"
    + "    exit 0\n"
    + "  fi\n"
    + "  reserved=$((reserved + held))\n"
    + "done\n"
    + f"printf '{reservations.RESERVED_CORES_FIELD}=%s\\n' \"$reserved\"\n"
)

#: The probe after the dialect's prologue, verbatim. The GPU lines come last
#: (:mod:`fleet.core.linux_gpu_probe`, MCPs board task b4d5ca0f): a node
#: whose reservations cannot be read has already ended the probe, and its
#: reading is refused whatever its GPUs are. The build store's lines follow
#: them (:mod:`fleet.core.linux_store_probe`, MCPs board task 5d55c2e1).
CAPACITY_PROBE_BODY = (
    MEMINFO_LINE
    + 'awk \'/^MemAvailable:/ { printf "free_ram_gb=%.3f\\n", $2 / 1048576 }\' "$meminfo"\n'
    "df -kP / | awk 'NR == 2 { printf \"free_disk_gb=%.3f\\n\", $4 / 1048576 }'\n"
    "printf 'logical_cores=%s\\n' \"$(nproc)\"\n"
    + PRESSURE_PART
    + CHECK_QUOTA_PART
    + BATTERY_PART
    + EGRESS_PROBE_PART
    + RESERVATIONS_PART
    + GPU_PROBE_PART
    + HOST_ENV_PROBE_PART
    + STORE_PROBE_PART
)

__all__ = [
    "BATTERY_PART",
    "CAPACITY_PROBE_BODY",
    "CHECK_QUOTA_LINE",
    "CHECK_QUOTA_PART",
    "IO_PRESSURE_LINE",
    "MEMINFO_LINE",
    "POWER_SUPPLY_LINE",
    "PRESSURE_LINE",
    "PRESSURE_PART",
    "RESERVATIONS_LINE",
    "RESERVATIONS_PART",
]
