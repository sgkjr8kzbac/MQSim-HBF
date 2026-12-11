"""Register CLI flags and config keys from dataclass option fields."""
from argparse import BooleanOptionalAction
from dataclasses import field, fields

_DEFAULT = object()


def cli_option(default, *, flag=None, group=None, section=None, aliases=(), cli_default=_DEFAULT,
               parse=None, omit_default=False, **argument):
    return field(default=default, metadata={"cli": {
        "flag": flag, "group": group, "section": section, "aliases": aliases,
        "default": cli_default, "parse": parse, "omit_default": omit_default, "argument": argument,
    }})


def _definitions(options):
    for option in fields(options):
        spec = option.metadata.get("cli")
        if spec is not None:
            yield option, spec["flag"] or option.name, spec


def add_options(parser, options, group=None, *, skip=(), defaults_to_none=False):
    for option, flag, spec in _definitions(options):
        if option.name in skip or flag in skip:
            continue
        if group is None or spec["group"] == group:
            if group is None and spec["group"] is not None:
                continue
            arg = dict(spec["argument"])
            if defaults_to_none:
                default = None
                if arg.get("action") == "store_true":
                    arg["action"] = BooleanOptionalAction
            else:
                default = option.default if spec["default"] is _DEFAULT else spec["default"]
                if callable(default):
                    default = default(option.default)
            parser.add_argument("--" + flag.replace("_", "-"), dest=flag, default=default, **arg)


def config_keys(options, section, *, skip=()):
    return {key: flag for option, flag, spec in _definitions(options)
            if option.name not in skip and flag not in skip
            for key in (f"{spec['section'] or section}.{flag}", *spec["aliases"])}


def tuple_flags(options):
    return {flag for option, flag, _ in _definitions(options) if isinstance(option.default, tuple)}


def validate_choices(options):
    for option, _, spec in _definitions(type(options)):
        choices = spec["argument"].get("choices")
        if choices is not None:
            values = tuple(spec["parse"](value) for value in choices) if spec["parse"] else choices
            if getattr(options, option.name) not in values:
                raise ValueError(f"{option.name} must be one of {values}")


def option_values(args, options, *, skip=()):
    values = {}
    for option, flag, spec in _definitions(options):
        if option.name in skip or flag in skip:
            continue
        value = getattr(args, flag)
        if spec["parse"] is not None:
            value = spec["parse"](value)
        if not spec["omit_default"] or value != option.default:
            values[option.name] = value
    return values


def option_overrides(args, options, fallback=None, *, skip=()):
    """Resolve CLI overrides on top of ``fallback`` dict (for ``defaults_to_none=True`` parsers)."""
    base = fallback or {}
    values = {}
    for option, flag, spec in _definitions(options):
        if option.name in skip or flag in skip:
            continue
        raw = getattr(args, flag, None)
        if spec["argument"].get("action") == "store_true":
            value = bool(raw) if raw is not None else bool(base.get(option.name, option.default))
        elif raw is not None:
            value = spec["parse"](raw) if spec["parse"] is not None else raw
        else:
            value = base.get(option.name, option.default)
        values[option.name] = value
    return values


def has_non_default(args, options, *, skip=()):
    """True when any CLI option of ``options`` differs from its dataclass default."""
    for option, flag, spec in _definitions(options):
        if option.name in skip or flag in skip or not hasattr(args, flag):
            continue
        value = getattr(args, flag)
        if spec["parse"] is not None and value is not None:
            value = spec["parse"](value)
        if value != option.default:
            return True
    return False


def comma_ints(text):
    if not isinstance(text, str):
        return tuple(text)
    try:
        values = tuple(int(item) for item in text.split(",") if item.strip())
    except ValueError:
        raise ValueError(f"Expected comma-separated integers, got {text!r}") from None
    if not values:
        raise ValueError("Expected at least one integer")
    return values
