"""Shared configuration helpers, and nothing service-specific.

This barrel used to re-export every service's config types side by side. That
flat namespace is the only reason those types carried their service name as a
prefix: three ``RedisConfig`` cannot live in one module, so six of the seven
services spelled theirs ``ArtTrainerRedisConfig``,
``CovenantRadarRedisConfig``, ``ModelTrainerRedisConfig``, and paid for it at
every call site. The seventh, ``discordbot``, arrived first and kept the plain
names -- which is the whole argument in one observation: the prefix encoded
import order, not meaning.

Model-Trainer and Art-Trainer then aliased the prefix back off again in their
own settings modules (``Settings = ModelTrainerSettings``), so the cost was
paid twice and the names were ambiguous in both directions.

So the per-service types left here for one module per service, each owning
unprefixed names under a path that carried the service. What stays here is
what is genuinely shared: env parsing helpers and the test hooks. The modules
for Art-Trainer, the Discord bot, handwriting-ai, turkic-api and data-bank-api
left with those services on 2026-11-01, and the last two, Model-Trainer's and
covenant-radar's, with the ML research archive on 2026-12-08 (tag
``archive/2026-12-08-ml-research``). No service module remains.
"""

from __future__ import annotations

from . import _test_hooks as config_test_hooks
from ._test_hooks import _default_get_env
from ._utils import (
    LogFormat,
    LogLevel,
    _decode_table,
    _decode_toml,
    _optional_env_str,
    _parse_bool,
    _parse_float,
    _parse_int,
    _parse_log_format,
    _parse_log_level,
    _parse_str,
    _require_env_csv,
    _require_env_str,
    _validate_log_format,
    _validate_log_level,
)

__all__ = [
    "LogFormat",
    "LogLevel",
    "_decode_table",
    "_decode_toml",
    "_default_get_env",
    "_optional_env_str",
    "_parse_bool",
    "_parse_float",
    "_parse_int",
    "_parse_log_format",
    "_parse_log_level",
    "_parse_str",
    "_require_env_csv",
    "_require_env_str",
    "_validate_log_format",
    "_validate_log_level",
    "config_test_hooks",
]
