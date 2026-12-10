"""One machine of the roster, and the dispatch capacity it may declare (MCPs board task e447de72).

Every decoder is exercised on its own refusals rather than only its happy
path, because each refusal encodes a specific way a fleet goes wrong and a
decoder whose refusals are untested is a decoder that will be relaxed by
somebody who does not know why the check is there.
"""

from __future__ import annotations

import pytest
from platform_core.json_utils import (
    JSONObject,
    JSONTypeError,
    JSONValue,
    dump_json_str,
    load_json_str,
)

from fleet.contracts.machine import (
    PLATFORM,
    LedgerObserver,
    MachineRole,
    decode_machine,
    encode_machine,
)
from fleet.contracts.node import (
    NodeConfig,
    decode_node_config,
    decode_node_gpu,
    encode_node_config,
    encode_node_gpu,
)
from tests._contract_fixtures import COLOSSUS_MODELS, GPU, machine, node


def _decode(value: JSONValue) -> NodeConfig:
    """Decode a ``dispatch`` object as lavender's, a machine that answers.

    Args:
        value: The object.

    Returns:
        The node.
    """
    return decode_node_config(value, host="lavender", enabled=True)


def _file(**changes: JSONValue) -> JSONObject:
    """lavender's machine file as this package reads it, with fields changed.

    Args:
        **changes: Fields to replace.

    Returns:
        The object.
    """
    base: JSONObject = {
        "role": "worker",
        "user": "corvis",
        "platform": "linux",
        "enabled": True,
        "ledger_observer": "fleet-arm",
        "guest": None,
        "dispatch": {**encode_node_config(node()), "held": None},
        "tailnetIp": "100.65.161.27",
        "notes": "read by MCPs' decoder, carried here untouched",
    }
    return {**base, **changes}


class TestNodeGpu:
    def test_a_device_survives_encoding(self) -> None:
        assert decode_node_gpu(load_json_str(dump_json_str(encode_node_gpu(GPU)))) == GPU

    def test_compute_capability_orders_as_a_version_not_a_float(self) -> None:
        """THE REASON IT IS A STRING, asserted on real architectures.

        Read as floats, 8.10 would sort BELOW 8.9 and a fleet comparing two
        cards would call the newer one older. Held as versions, the two are
        simply distinct values and nothing is tempted to order them
        arithmetically.
        """
        ampere = decode_node_gpu({**encode_node_gpu(GPU), "compute_capability": "8.9"})
        hopper = decode_node_gpu({**encode_node_gpu(GPU), "compute_capability": "8.10"})

        assert ampere["compute_capability"] != hopper["compute_capability"]
        assert float(hopper["compute_capability"]) < float(ampere["compute_capability"])

    def test_a_non_object_is_refused(self) -> None:
        with pytest.raises(JSONTypeError, match="must be a JSON object"):
            decode_node_gpu("GTX 1630")

    def test_a_card_reporting_no_memory_is_a_failed_probe(self) -> None:
        with pytest.raises(JSONTypeError, match="vram_mib must be positive"):
            decode_node_gpu({**encode_node_gpu(GPU), "vram_mib": 0})


class TestNodeConfig:
    def test_a_node_survives_encoding(self) -> None:
        original = node()

        assert _decode(load_json_str(dump_json_str(encode_node_config(original)))) == original

    def test_a_cpu_only_node_survives_encoding(self) -> None:
        original = node(gpu=None)

        assert _decode(load_json_str(dump_json_str(encode_node_config(original)))) == original

    def test_the_machines_own_facts_are_the_ones_handed_in(self) -> None:
        """``host`` and ``enabled`` are said once, in the machine's file, so
        the capacity carries neither and the decoder takes them as given."""
        encoded = encode_node_config(node())
        assert not {"host", "platform", "enabled", "wsl_host"} & set(encoded)

        decoded = decode_node_config(encoded, host="colossus", enabled=False)

        assert (decoded["host"], decoded["enabled"]) == ("colossus", False)

    def test_an_absent_gpu_key_is_refused(self) -> None:
        """Absence is indistinguishable from unfilled.

        The difference matters the moment a measurement is pinned to a card,
        so a CPU-only node says so with an explicit null.
        """
        encoded = encode_node_config(node())
        del encoded["gpu"]

        with pytest.raises(JSONTypeError, match="must declare 'gpu'"):
            _decode(encoded)

    def test_an_absent_models_key_is_refused(self) -> None:
        """A node serving no catalog model says so with null (MCPs board task b9235198)."""
        encoded = encode_node_config(node())
        assert encoded["models"] is None
        del encoded["models"]

        with pytest.raises(JSONTypeError, match="must declare 'models'"):
            _decode(encoded)

    def test_a_node_s_model_declaration_is_carried_both_ways(self) -> None:
        serving = node(host="colossus", gpu=None, models=COLOSSUS_MODELS)
        encoded = encode_node_config(serving)
        assert decode_node_config(encoded, host="colossus", enabled=True) == serving

    def test_an_absent_test_database_key_is_refused(self) -> None:
        """Neither default is safe here either (MCPs board task 6bbfd171).

        False would hide a provisioned node from every Postgres-backed
        package; true would hand those packages to a node whose global test
        setup cannot reach a database.
        """
        encoded = encode_node_config(node())
        del encoded["test_database"]

        with pytest.raises(JSONTypeError, match="must declare 'test_database'"):
            _decode(encoded)

    def test_test_database_is_carried_both_ways(self) -> None:
        encoded = encode_node_config(node())
        assert encoded["test_database"] is False

        assert _decode({**encoded, "test_database": True})["test_database"] is True

    def test_a_non_object_is_refused(self) -> None:
        with pytest.raises(JSONTypeError, match="must be a JSON object"):
            _decode(["lavender"])

    def test_a_node_with_no_cores_is_refused(self) -> None:
        with pytest.raises(JSONTypeError, match="logical_cores must be at least 1"):
            _decode({**encode_node_config(node()), "logical_cores": 0})

    def test_an_empty_stage_root_is_refused(self) -> None:
        with pytest.raises(JSONTypeError, match="stage_root must not be empty"):
            _decode({**encode_node_config(node()), "stage_root": ""})

    def test_a_node_with_no_memory_is_refused(self) -> None:
        with pytest.raises(JSONTypeError, match="ram_gb must be positive"):
            _decode({**encode_node_config(node()), "ram_gb": 0.0})


class TestMachine:
    def test_a_node_takes_its_name_and_enablement_from_the_machine(self) -> None:
        decoded = decode_machine("lavender", _file())

        assert (decoded["role"], decoded["user"], decoded["held"]) == (
            MachineRole.WORKER,
            "corvis",
            None,
        )
        assert decoded["ledger_observer"] is LedgerObserver.FLEET_ARM
        assert decoded["dispatch"] == node()

    def test_a_machine_names_the_arm_that_observes_it_whatever_its_role(self) -> None:
        """MCPs board task 911b0303: the observe pass chooses by this field,
        so a hub the fleet arm observes reads as one."""
        hub = decode_machine("diphtheria", _file(role="hub", dispatch="the hub runs no work"))
        phone = decode_machine(
            "phone", _file(role="client", user=None, ledger_observer="none", dispatch="never")
        )
        pcsession = decode_machine(
            "diphtheria", _file(role="hub", ledger_observer="pcsession", dispatch="hub")
        )

        assert (hub["role"], hub["ledger_observer"]) == (MachineRole.HUB, LedgerObserver.FLEET_ARM)
        assert phone["ledger_observer"] is LedgerObserver.NONE
        assert pcsession["ledger_observer"] is LedgerObserver.PCSESSION

    def test_a_machine_that_declares_no_capacity_carries_its_reason(self) -> None:
        decoded = decode_machine(
            "phone", _file(role="client", user=None, dispatch="never dispatched to")
        )

        assert (decoded["dispatch"], decoded["held"], decoded["user"]) == (
            None,
            "never dispatched to",
            None,
        )

    def test_a_machine_the_operator_reaches_but_does_not_own_is_read(self) -> None:
        decoded = decode_machine(
            "relative", _file(role="untrusted-managed", dispatch="not the operator's machine")
        )

        assert (decoded["role"], decoded["held"]) == (
            MachineRole.UNTRUSTED_MANAGED,
            "not the operator's machine",
        )

    @pytest.mark.parametrize("pinned_checks_only", [True, False])
    def test_a_server_offers_what_its_budget_declares(self, pinned_checks_only: bool) -> None:
        """MCPs board task 843ed108: the stack host shares the cores its
        budget leaves the stack, so a server decodes with the pool offered or
        with only its pinned checks, as its budget chooses, as any node does."""
        declared = node(host="demure")
        declared["budget"] = {**declared["budget"], "pinned_checks_only": pinned_checks_only}
        dispatch = {**encode_node_config(declared), "held": None}

        decoded = decode_machine("demure", _file(role="server", dispatch=dispatch))

        assert (decoded["role"], decoded["dispatch"]) == (MachineRole.SERVER, declared)

    def test_a_server_may_take_no_dispatch_and_say_why(self) -> None:
        reasoned = decode_machine("demure", _file(role="server", dispatch="the stack"))

        assert (reasoned["role"], reasoned["dispatch"], reasoned["held"]) == (
            MachineRole.SERVER,
            None,
            "the stack",
        )

    def test_a_hub_takes_only_pinned_checks(self) -> None:
        """MCPs board task bab57258: a hub with capacity must declare
        pinned_checks_only true, so it never takes ordinary pool checks."""
        pinned = node(host="lacrymal")
        pinned["budget"] = {**pinned["budget"], "pinned_checks_only": True}
        decoded = decode_machine(
            "lacrymal", _file(role="hub", dispatch={**encode_node_config(pinned), "held": None})
        )
        assert (decoded["role"], decoded["dispatch"]) == (MachineRole.HUB, pinned)

        unpinned = node(host="lacrymal")
        unpinned["budget"] = {**unpinned["budget"], "pinned_checks_only": False}
        with pytest.raises(JSONTypeError, match="is a hub, which takes no ordinary checks"):
            decode_machine(
                "lacrymal",
                _file(role="hub", dispatch={**encode_node_config(unpinned), "held": None}),
            )

    def test_a_held_node_dispatches_nothing_and_says_why(self) -> None:
        dispatch = {**encode_node_config(node()), "held": "reinstalling as NixOS"}

        decoded = decode_machine("lavender", _file(dispatch=dispatch))

        assert decoded["held"] == "reinstalling as NixOS"
        assert decoded["dispatch"] == {**node(), "enabled": False}

    def test_a_machine_that_is_off_does_not_dispatch(self) -> None:
        decoded = decode_machine("lavender", _file(enabled=False))

        assert (decoded["dispatch"], decoded["held"]) == ({**node(), "enabled": False}, None)

    def test_a_machine_survives_encoding_in_what_this_package_reads(self) -> None:
        original = decode_machine("lavender", _file())

        encoded = encode_machine(original)
        assert encoded["platform"] == PLATFORM == "linux"
        assert decode_machine("lavender", encoded) == original
        held = machine("diphtheria", None, held="the hub")
        assert decode_machine("diphtheria", encode_machine(held)) == held

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            ("lavender", "machine 'm' must be a JSON object, got str"),
            (_file(role="desktop"), "machine 'm' role must be one of hub, vpn-jump, worker"),
            (
                _file(platform="windows"),
                "machine 'm' platform must be 'linux', got 'windows'; the fleet renders every "
                "script in sh",
            ),
            (
                _file(ledger_observer="watcher"),
                "machine 'm' ledger_observer must be one of fleet-arm, pcsession, none, "
                "got 'watcher'",
            ),
            (_file(ledger_observer=None), "Missing required field 'ledger_observer'"),
            (_file(dispatch=7), "machine 'm' must declare 'dispatch': the reason it takes"),
            (_file(dispatch="  "), "machine 'm' dispatch must be a non-empty string"),
            (
                _file(dispatch=encode_node_config(node())),
                "machine 'm' dispatch must declare 'held'",
            ),
            (
                _file(dispatch={**encode_node_config(node()), "held": ""}),
                "machine 'm' dispatch.held must be a non-empty string",
            ),
        ],
    )
    def test_a_malformed_machine_is_refused_by_field(self, value: JSONValue, message: str) -> None:
        with pytest.raises(JSONTypeError, match=message):
            decode_machine("m", value)

    def test_a_reason_on_a_machine_that_is_off_is_refused(self) -> None:
        """A machine that is off claims nothing already; a held reason on it
        would be a second statement of one fact."""
        dispatch = {**encode_node_config(node()), "held": "travels"}

        with pytest.raises(JSONTypeError, match="is not enabled and its dispatch is held"):
            decode_machine("m", _file(enabled=False, dispatch=dispatch))
