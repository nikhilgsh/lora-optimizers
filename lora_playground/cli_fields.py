"""Every ``train_lora.py`` flag as a queryable field of every run, derived from
the current parser -- no hand-kept field list.

A run's config event records ``_cli_args`` (``vars(args)``: every flag that
existed when it ran, with its value) and ``command`` (the argv). A flag added
later is absent from older runs. :func:`cli_value` supplies it, in this order:

1. The recorded command line passed the flag: its value, parsed against the
   current parser spec (``"command"``). This covers runs older than the
   ``_cli_args`` blanket dump.
2. Otherwise the run used the flag's default, or ran before the flag existed
   (absent from its ``_cli_args``), i.e. with the pre-flag behaviour, which a
   new flag's default is required to reproduce -> the CURRENT default
   (``"default"``), except for the flags in :data:`PRE_FLAG_VALUES`, whose
   introduction deliberately changed behaviour (``"pre_flag"``).

Values the run logged are never touched: the loader calls this only for a
field absent from every logged block. Each filled value's source is reported
(``cfg["_cli_provenance"]`` in ``load_runs``) so analysis can exclude fills.

The parser spec is snapshotted to ``lora_playground/__pycache__/argparse_spec.json``
because building it imports ``lora_playground.train`` (torch + transformers,
~17 s). The snapshot is keyed by the content hash of ``train.py`` (where every
flag and its literal default is declared) and rebuilt when that changes. Command lines
are parsed by a small lenient re-implementation of the argparse actions used
(store / store_true / store_false / BooleanOptionalAction, prefix
abbreviations), so an old command whose optimizer choice was later removed
still parses instead of exiting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

__all__ = [
    "PRE_FLAG_VALUES", "ParserSpec", "cli_value", "parse_command",
    "parser_spec", "spec_from_parser",
]

_TRAIN_PY = Path(__file__).resolve().parent / "train.py"

# Flags whose introduction CHANGED behaviour, so a run from before the flag
# existed did not run with the flag's default. Value = what such a run did.
# Add an entry only when a flag is introduced (or a default changed) with a
# non-reproducing default; every other flag is filled automatically.
PRE_FLAG_VALUES: dict[str, Any] = {
    # Introduced 2026-05-08 with default packed_v1 (now packed_v1.1); every
    # earlier run used the unpacked collator (docs/experimental_protocol.md).
    "data_pipeline_version": "unpacked_v0",
}


def _type_name(action: argparse.Action) -> str:
    t = action.type
    if t is None:
        return "str"
    if t in (int, float, str):
        return t.__name__
    if getattr(t, "__name__", "") == "<lambda>":
        # train.py's only lambda type is the bool parser
        # `lambda s: str(s).lower() not in {"0", "false", "no"}`; verify.
        try:
            if t("false") is False and t("1") is True:
                return "boolstr"
        except Exception:
            pass
    module, qualname = getattr(t, "__module__", None), getattr(t, "__qualname__", "")
    if module and qualname and "<" not in qualname:
        # A named converter (e.g. train.parse_lora_layers): imported on demand.
        return f"callable:{module}:{qualname}"
    return "raw"


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


class ParserSpec:
    """The serializable part of the trainer's parser."""

    def __init__(self, actions: list[dict[str, Any]]):
        self.actions = actions
        self.defaults: dict[str, Any] = {a["dest"]: a["default"] for a in actions}
        self.by_option: dict[str, dict[str, Any]] = {}
        self.parsed_commands: dict[str, dict[str, Any]] = {}
        for a in actions:
            for opt in a["option_strings"]:
                self.by_option[opt] = a
                if a["kind"] == "boolopt" and opt.startswith("--"):
                    self.by_option["--no-" + opt[2:]] = {**a, "negated": True}

    @property
    def dests(self) -> frozenset[str]:
        return frozenset(self.defaults)

    def to_json(self) -> list[dict[str, Any]]:
        return self.actions


def spec_from_parser(parser: argparse.ArgumentParser) -> ParserSpec:
    actions = []
    for action in parser._actions:
        if action.dest in (None, "help") or isinstance(action, argparse._HelpAction):
            continue
        if isinstance(action, argparse.BooleanOptionalAction):
            kind = "boolopt"
        elif isinstance(action, argparse._StoreTrueAction):
            kind = "store_true"
        elif isinstance(action, argparse._StoreFalseAction):
            kind = "store_false"
        elif isinstance(action, argparse._StoreConstAction):
            kind = "store_const"
        elif isinstance(action, argparse._StoreAction):
            kind = "store"
        else:
            kind = "raw"
        actions.append({
            "dest": action.dest,
            "option_strings": [o for o in action.option_strings
                               if not (kind == "boolopt" and o.startswith("--no-"))],
            "kind": kind,
            "nargs": action.nargs if isinstance(action.nargs, (int, str)) else None,
            "const": _jsonable(action.const),
            "default": _jsonable(action.default),
            "type": _type_name(action),
        })
    return ParserSpec(actions)


# Checkout-local (each checkout/worktree has its own train.py), keyed by the
# content hash of train.py, which holds every add_argument and literal default.
_SPEC_CACHE = Path(__file__).resolve().parent / "__pycache__" / "argparse_spec.json"


@lru_cache(maxsize=1)
def parser_spec() -> ParserSpec:
    """The current trainer parser's spec, from the snapshot when train.py is unchanged."""
    # The spec format version is part of the key, so a change to
    # spec_from_parser invalidates old snapshots too.
    train_sha = hashlib.sha256(_TRAIN_PY.read_bytes()).hexdigest() + ":spec-v1"
    try:
        cached = json.loads(_SPEC_CACHE.read_text())
        if cached.get("train_sha") == train_sha:
            return ParserSpec(cached["actions"])
    except (OSError, ValueError, KeyError, AttributeError):
        pass
    from .train import make_parser
    spec = spec_from_parser(make_parser())
    try:
        _SPEC_CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = _SPEC_CACHE.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"train_sha": train_sha, "actions": spec.to_json()},
                                  sort_keys=True))
        tmp.replace(_SPEC_CACHE)
    except OSError:
        pass
    return spec


@lru_cache(maxsize=None)
def _converter(type_name: str):
    import importlib
    _, module, qualname = type_name.split(":", 2)
    obj: Any = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def _convert(type_name: str, text: str) -> Any:
    if type_name == "int":
        return int(text)
    if type_name == "float":
        return float(text)
    if type_name == "boolstr":
        return str(text).lower() not in {"0", "false", "no"}
    if type_name.startswith("callable:"):
        try:
            return _converter(type_name)(text)
        except (ImportError, AttributeError):
            return text
    return text


def _trainer_argv(command: str) -> list[str]:
    tokens = shlex.split(command)
    for i, tok in enumerate(tokens):
        if tok.endswith("train_lora.py") or tok.endswith("lora_playground/train.py"):
            return tokens[i + 1:]
        if tok == "-m" and i + 1 < len(tokens) and tokens[i + 1] == "lora_playground.train":
            return tokens[i + 2:]
    return tokens


def parse_command(command: str, spec: ParserSpec | None = None) -> dict[str, Any]:
    """``{dest: value}`` for the flags a recorded command line passed explicitly.

    Lenient: unknown options and values that fail conversion are skipped.
    """
    spec = spec or parser_spec()
    try:
        argv = _trainer_argv(command)
    except ValueError:
        return {}
    out: dict[str, Any] = {}
    i = 0
    while i < len(argv):
        tok = argv[i]
        i += 1
        if not tok.startswith("-"):
            continue
        opt, eq, inline = tok.partition("=")
        action = spec.by_option.get(opt)
        if action is None and opt.startswith("--"):
            matches = {id(a): a for o, a in spec.by_option.items() if o.startswith(opt)}
            if len(matches) == 1:
                action = next(iter(matches.values()))
        if action is None:
            continue
        kind, dest = action["kind"], action["dest"]
        if kind == "boolopt":
            out[dest] = not action.get("negated", False)
        elif kind == "store_true":
            out[dest] = True
        elif kind == "store_false":
            out[dest] = False
        elif kind == "store_const":
            out[dest] = action["const"]
        else:
            nargs = action["nargs"]
            if eq:
                values = [inline]
            elif nargs in ("*", "+") or (isinstance(nargs, int) and nargs != 1):
                values = []
                while i < len(argv) and not argv[i].startswith("--"):
                    values.append(argv[i])
                    i += 1
            elif nargs == "?":
                if i < len(argv) and not argv[i].startswith("--"):
                    values = [argv[i]]
                    i += 1
                else:
                    out[dest] = action["const"]
                    continue
            else:
                if i >= len(argv):
                    continue
                values = [argv[i]]
                i += 1
            try:
                converted = [_convert(action["type"], v) for v in values]
            except (ValueError, TypeError, argparse.ArgumentTypeError):
                continue
            many = nargs in ("*", "+") or (isinstance(nargs, int) and nargs != 1)
            out[dest] = converted if many else converted[0]
    return out


def cli_value(
    raw_config: Mapping[str, Any], field: str, spec: ParserSpec | None = None,
) -> tuple[bool, Any, str | None]:
    """``(present, value, source)`` for a flag the run did not log.

    ``source`` is ``"command"``, ``"pre_flag"`` or ``"default"``; a field that
    is not a current trainer flag returns ``(False, None, None)``.
    """
    spec = spec or parser_spec()
    if field not in spec.defaults:
        return False, None, None
    command = raw_config.get("command")
    if isinstance(command, str) and command:
        parsed = spec.parsed_commands.get(command)
        if parsed is None:
            parsed = spec.parsed_commands[command] = parse_command(command, spec)
        if field in parsed:
            return True, parsed[field], "command"
    if field in PRE_FLAG_VALUES:
        return True, PRE_FLAG_VALUES[field], "pre_flag"
    return True, spec.defaults[field], "default"
