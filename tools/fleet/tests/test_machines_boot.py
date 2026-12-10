"""What the shipped roster's machines declare for booting: their boot units and boot MACs.

These pins lived in MCPs' fleet-mcp suite, read from the roster the fleet
runner staged beside each MCPs job, which is this repository's as last
rolled. A roster edit here and the MCPs test pinning it could not move in
one commit, so on 2026-10-19 API ee52f9b22 (pendragon's MAC) failed MCPs'
fleet-mcp at 58bbf5887 and 25c1f2881 with no MCPs change, and no MCPs head
could deploy (MCPs board task 9cd8a32e). A pin on the roster's own data
belongs beside the roster, where the edit that moves it moves the pin in the
same commit; the rules on its shape (the netboot duty's holder never carries
a MAC, no two boot units share a key) are fleet-mcp's decoder's, which refuses a roster that
breaks them on every audit pass.
"""

from __future__ import annotations

from typing import Final

from platform_core.json_utils import (
    JSONObject,
    JSONValue,
    narrow_json_to_dict,
    narrow_json_to_list,
    require_dict,
    require_str,
)

from tests._registry import shipped_document

#: lavender's wired Realtek GbE adapter, measured 2026-10-18T23:55:15Z.
LAVENDER_MAC = "1c:69:7a:fe:78:9a"

#: The Realtek USB GbE adapter on loki, measured there 2026-10-26T05:05:38Z
#: (MCPs board task 7d7ea0e9). It was pendragon's dock adapter, declared at
#: ee52f9b22 (MCPs board task 1e9ab738), until the operator moved it to loki.
LOKI_MAC = "d8:5e:d3:84:53:d4"

#: demure's Intel I225-V Ethernet, declared at 493821b9f (MCPs board task e2ffed0d)
#: when it was austinpc, renamed demure for MCPs board task e0c286f5.
DEMURE_MAC = "d8:43:ae:24:7c:04"

#: diphtheria's onboard Intel I219-LM (enp0s31f6), whose UEFI PXE request
#: emerald's proxy DHCP answered at 2026-11-02T14:04:11Z (MCPs board task
#: ab48f939), declared once the netboot duty left the hub for emerald.
DIPHTHERIA_MAC = "f4:8e:38:a4:cd:82"

#: pendragon's USB-C ethernet adapter, a QinHeng 1a86:5396 on cdc_ether
#: (enx3cab725a74a1), measured over ssh at 2026-11-03T18:07:18Z for its NixOS
#: install (MCPs board task 7b5127ce).
PENDRAGON_MAC = "3c:ab:72:5a:74:a1"

#: ziggurat's onboard Realtek RTL8168h (enp1s0, r8169), read from sysfs there
#: at 2026-11-04T22:47:39Z for its NixOS install (MCPs board task 59b6684d).
ZIGGURAT_MAC = "d8:9e:f3:9c:46:42"

#: Each measured boot adapter, by the machine it was measured on: a record of
#: measurements, so a machine's retirement deletes its row here and its
#: constant above, and no assertion lists the roster's members.
MEASURED_BOOT_MACS: Final[dict[str, str]] = {
    "demure": DEMURE_MAC,
    "diphtheria": DIPHTHERIA_MAC,
    "lavender": LAVENDER_MAC,
    "loki": LOKI_MAC,
    "pendragon": PENDRAGON_MAC,
    "ziggurat": ZIGGURAT_MAC,
}

#: The udev ID_SERIAL of each netboot machine's install disk, read over ssh
#: with udevadm on 2026-10-22 (MCPs board task c64006b9): lavender's one SATA
#: SSD. demure's one NVMe, whose netboot install accepted it on 2026-10-22
#: (arm b54008dd). pendragon's NVMe went with its boot MAC (MCPs board task
#: 7d7ea0e9). loki's one NVMe, read with udevadm on its NixOS install on
#: 2026-10-26 (arm 2ec3a579). diphtheria's internal SATA SSD, read with
#: udevadm on 2026-11-02 (MCPs board task ab48f939), never its two USB drives.
#: pendragon's one NVMe, read with udevadm at 2026-11-03T18:07:18Z (MCPs board
#: task 7b5127ce), never its SD card. ziggurat's one SATA SSD, read with
#: udevadm at 2026-11-04T22:47:51Z (MCPs board task 59b6684d).
DIPHTHERIA_INSTALL_DISK = "Samsung_SSD_860_EVO_1TB_S3Z6NB0K305596H"
ZIGGURAT_INSTALL_DISK = "Samsung_SSD_870_EVO_500GB_S6PXNZ0T318531D"
PENDRAGON_INSTALL_DISK = "Micron_2400_MTFDKBK512QFM_2316400BBFD4_1"
LAVENDER_INSTALL_DISK = "Samsung_SSD_870_EVO_1TB_S75BNL0WA21603B"
LOKI_INSTALL_DISK = "SAMSUNG_MZVL81T0HELB-00BTW_S7HZNX0XC49177_1"
DEMURE_INSTALL_DISK = "Samsung_SSD_990_PRO_2TB_S73WNJ0TC01638D_1"

#: Each measured install disk's serial, by the machine it was read on, kept
#: as a record of measurements like :data:`MEASURED_BOOT_MACS`.
MEASURED_INSTALL_DISKS: Final[dict[str, str]] = {
    "demure": DEMURE_INSTALL_DISK,
    "diphtheria": DIPHTHERIA_INSTALL_DISK,
    "lavender": LAVENDER_INSTALL_DISK,
    "loki": LOKI_INSTALL_DISK,
    "pendragon": PENDRAGON_INSTALL_DISK,
    "ziggurat": ZIGGURAT_INSTALL_DISK,
}

#: demure's adb server, as its roster file declares it since MCPs board task b43ca6be.
ADB_LISTENER: JSONObject = {
    "kind": "listener",
    "address": "127.0.0.1",
    "port": 5037,
    "purpose": (
        "the adb server phone-mcp reaches the Pixel 8 on this host's USB through "
        "(board task 49b6588b)"
    ),
    "remedy": (
        "make phone-up on demure (the operator's 2026-09-25 ruling: adb is started by hand, "
        "never by a scheduled task)"
    ),
}


def _machines() -> JSONObject:
    """The shipped roster's machines.

    Returns:
        Each machine's file, by name.
    """
    return require_dict(shipped_document(), "machines")


def _netbooted(machine: dict[str, JSONValue]) -> bool:
    """Whether a netboot install reaches the machine.

    One with a bootMac is network-booted into its install unless it is an
    aarch64 Raspberry Pi, which boots its SD card's own firmware and is
    installed from an SD image (MCPs board task afa9857e).

    Args:
        machine: One machine's file.

    Returns:
        True for an x86_64 machine with a bootMac.
    """
    return machine["bootMac"] is not None and machine["architecture"] == "x86_64"


def _units(name: str) -> list[JSONObject]:
    """One machine's declared boot units.

    Args:
        name: The machine.

    Returns:
        Its ``boot.units``, in file order.
    """
    boot = require_dict(require_dict(_machines(), name), "boot")
    return [narrow_json_to_dict(unit) for unit in narrow_json_to_list(boot["units"])]


def _key(unit: JSONObject) -> str:
    """A unit's key, as fleet-mcp's ``bootUnitKey`` spells it for the kinds pinned here.

    Args:
        unit: The unit.

    Returns:
        ``systemd:<unit>``, ``listener:<address>:<port>`` or ``task:<path><name>``.
    """
    kind: JSONValue = unit["kind"]
    if kind == "systemd":
        return f"systemd:{unit['unit']}"
    if kind == "listener":
        return f"listener:{unit['address']}:{unit['port']}"
    return f"task:{unit['path']}{unit['name']}"


def test_measured_boot_macs_stay_pinned_and_the_netboot_holder_declares_none() -> None:
    machines = {name: narrow_json_to_dict(entry) for name, entry in _machines().items()}
    declared = {name: m["bootMac"] for name, m in machines.items() if m["bootMac"] is not None}
    # Automatic admission adds a disabled worker before its first install.
    # Pin measured identities without making each admission a test-code edit.
    assert {name: declared[name] for name in MEASURED_BOOT_MACS} == MEASURED_BOOT_MACS
    # An arm keys on the MAC, so two machines naming one adapter would hand
    # one's installer to the other (MCPs board task 7d7ea0e9).
    macs = [require_str(m, "bootMac") for m in machines.values() if m["bootMac"] is not None]
    assert len(macs) == len(set(macs))
    # Each role and duty is read from the roster rather than named here (MCPs
    # board task 781fd254), so a machine's retirement or a duty's move is its
    # roster line alone. The server, which keeps its MAC since its reinstall
    # as the stack host is a netboot install too (MCPs board task 4ec65b8f),
    # holds the devices duty (MCPs board task b43ca6be); the hub, armable
    # since the netboot duty left it (MCPs board task ab48f939), holds control
    # and sessions; the session host is armable since its NixOS configuration
    # is the flake's (MCPs board task 59b6684d), and its install wipes every
    # session. The netboot duty's holder never is, since it serves every
    # install, its own included (fleet-mcp's requireMachineBootMac).
    by_role = {
        role: sorted(name for name, m in machines.items() if m["role"] == role)
        for role in ("server", "hub", "session-host")
    }
    holders = {
        duty: sorted(
            name for name, m in machines.items() if duty in narrow_json_to_list(m["duties"])
        )
        for duty in ("devices", "control", "sessions")
    }
    assert all(by_role.values())
    assert holders == {
        "devices": by_role["server"],
        "control": by_role["hub"],
        "sessions": by_role["hub"],
    }
    assert [name for names in by_role.values() for name in names if name not in declared] == []
    # The sessions duty is the hub's alone since MCPs board task f70a739b: the
    # lease never handed back from a standby, so while another machine held
    # it the room gates on the hub started no supervisor pass.
    standing_by = [
        name for name, m in machines.items() if "sessions" in narrow_json_to_list(m["standby"])
    ]
    assert standing_by == []
    # A worker holding and standing by for no duty reaches no node, so its
    # reachKey is null (fleet-mcp's decodeReachKey refuses a key on a plain
    # worker).
    assert {
        name: m["reachKey"]
        for name, m in machines.items()
        if m["role"] == "worker"
        and narrow_json_to_list(m["duties"]) == []
        and narrow_json_to_list(m["standby"]) == []
        and m["reachKey"] is not None
    } == {}
    for name in declared:
        assert machines[name]["role"] in ("worker", "server", "vpn-jump", "hub", "session-host")
        assert machines[name]["platform"] == "linux"
        assert "netboot" not in narrow_json_to_list(machines[name]["duties"])


def test_no_machine_declares_netboot_wifi_and_every_machine_says_whether_it_does() -> None:
    # MCPs board task f78f7e33: pendragon's one USB-C port is also its
    # charging port, so its netboot install must bring up Wi-Fi to lose the
    # dock. fleet-mcp's decoder requires the key and refuses true without a
    # bootMac. pendragon installs over a wired USB-C adapter instead (MCPs
    # board task 7b5127ce), so it declares false like every other machine.
    machines = {name: narrow_json_to_dict(entry) for name, entry in _machines().items()}
    assert {name: type(m.get("netbootWifi")) for name, m in machines.items()} == dict.fromkeys(
        machines, bool
    )
    assert [name for name, m in machines.items() if m["netbootWifi"] is True] == []


def test_every_machine_declares_its_architecture() -> None:
    # MCPs board task 3fcfe081: the flake builds each machine for the system
    # its file names, so the key is in every file; fleet-mcp's decoder alone
    # reads it (machine.py's THIS PACKAGE DECODES WHAT IT READS). The two
    # clients are Android phones, read with phone_devices on 2026-11-21 as a
    # Galaxy S23 Ultra SM-S918U1 (Snapdragon 8 Gen 2) and a Pixel 8 G9BQD
    # (Tensor G3), 64-bit ARM by their published specifications; every PC
    # is x86_64. moonstone, the first Raspberry Pi (a Pi 4 Model B, its
    # bootloader screen read through the KVM on 2026-11-22), is aarch64
    # (MCPs board task 347413f4).
    machines = {name: narrow_json_to_dict(entry) for name, entry in _machines().items()}
    arm = {"lapis-lazuli", "pixelate", "moonstone"}
    assert arm <= set(machines)
    assert {name: m.get("architecture") for name, m in machines.items()} == {
        name: "aarch64" if name in arm else "x86_64" for name in machines
    }


def test_every_netbooted_machine_says_whether_its_firmware_enforces_secure_boot() -> None:
    # MCPs board task 433ad455: a netboot install enrolls the fleet's keys and
    # leaves Secure Boot enforced, except where the firmware cannot. sedona's
    # AMI FB09 enforces only on Gigabyte's factory keys, which reject the
    # fleet-signed image, and offers no way to add the fleet's certificate,
    # measured over the KVM on 2026-11-04. A machine no netboot install
    # reaches claims nothing: one with no bootMac, and an aarch64 Pi, which
    # boots its SD card's own firmware (MCPs board task afa9857e); fleet-mcp's
    # decoder requires the key and refuses a value on such a machine.
    machines = {name: narrow_json_to_dict(entry) for name, entry in _machines().items()}
    declared = {name: m["secureBoot"] for name, m in machines.items()}
    expected = {
        name: None if not _netbooted(m) else "unenforceable" if name == "sedona" else "enforced"
        for name, m in machines.items()
    }
    assert declared == expected


def test_measured_disk_serials_stay_pinned_and_only_boot_macs_have_disk_rules() -> None:
    # MCPs board task c64006b9: a netboot install wipes only the disk the
    # roster selects. Keep the measured serials pinned; newly admitted
    # workers use only-disk, which refuses zero or multiple candidate disks.
    # fleet-mcp's decoder validates both rules and refuses a bootMac without
    # a disk. Every other machine still carries null, an SD-image Pi's
    # included, since no install chooses a disk on it.
    machines = {name: narrow_json_to_dict(entry) for name, entry in _machines().items()}
    named = {name: m["installDisk"] for name, m in machines.items() if m["installDisk"] is not None}
    assert {name: named[name] for name in MEASURED_INSTALL_DISKS} == {
        name: {"rule": "serial", "serial": serial}
        for name, serial in MEASURED_INSTALL_DISKS.items()
    }
    assert sorted(name for name, m in machines.items() if m["installDisk"] is None) == sorted(
        name for name, m in machines.items() if not _netbooted(m)
    )


def test_diphtheria_declares_no_unit_past_the_linux_baseline_after_devices_move() -> None:
    # Devices duty moved to demure under MCPs board task b43ca6be (2026-12-07),
    # leaving diphtheria as a plain worker with no device listeners or ingress.
    assert _units("diphtheria") == []


def test_demure_s_adb_server_is_a_listener_started_by_hand() -> None:
    listeners = [unit for unit in _units("demure") if unit["kind"] == "listener"]
    assert [unit for unit in listeners if unit["port"] == 5037] == [ADB_LISTENER]


def test_demure_declares_docker_and_the_device_listeners() -> None:
    # Devices duty moved to demure beside the Corvis stack under MCPs board
    # task b43ca6be; docker.service is declared alongside its host listeners
    # without pinning the live count of device listeners.
    units = _units("demure")
    keys = [_key(unit) for unit in units]
    assert "systemd:docker.service" in keys
    assert all(unit["kind"] in {"systemd", "listener"} for unit in units)
    listeners = [unit for unit in units if unit["kind"] == "listener"]
    assert "listener:127.0.0.1:5037" in keys
    assert any(unit["address"] == "172.18.0.1" for unit in listeners)


def test_lavender_declares_no_unit_past_the_linux_baseline_since_its_reimage() -> None:
    # Reimaged to Ubuntu on 2026-10-19 (MCPs board task 1e9ab738): its Windows
    # runners, the WSL keepalive and lavender-wsl's runners went with Windows.
    assert _units("lavender") == []
