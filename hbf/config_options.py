"""Register CLI flags and config keys from dataclass option fields."""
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


def add_options(parser, options, group=None):
    for option, flag, spec in _definitions(options):
        if spec["group"] == group:
            default = option.default if spec["default"] is _DEFAULT else spec["default"]
            if callable(default):
                default = default(option.default)
            parser.add_argument("--" + flag.replace("_", "-"), dest=flag, default=default, **spec["argument"])


def config_keys(options, section):
    return {key: flag for _, flag, spec in _definitions(options)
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
        if option.name in skip:
            continue
        value = getattr(args, flag)
        if spec["parse"] is not None:
            value = spec["parse"](value)
        if not spec["omit_default"] or value != option.default:
            values[option.name] = value
    return values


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
