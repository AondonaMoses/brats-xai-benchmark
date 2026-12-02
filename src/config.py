import argparse

import yaml


def parse_args(parser: argparse.ArgumentParser, section: str = None):
    """Parse CLI arguments, taking defaults from an optional YAML config.

    Values in the YAML file (optionally under `section`) replace the parser
    defaults; flags given on the command line always take precedence.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    known, _ = pre.parse_known_args()

    parser.add_argument("--config", default=None,
                        help="YAML file with default values for these arguments")

    if known.config:
        with open(known.config) as f:
            cfg = yaml.safe_load(f) or {}
        if section is not None:
            cfg = cfg.get(section, {})
        valid = {a.dest for a in parser._actions}
        unknown = set(cfg) - valid
        if unknown:
            parser.error(f"Unknown keys in {known.config}: {sorted(unknown)}")
        parser.set_defaults(**cfg)
        for action in parser._actions:
            if action.dest in cfg:
                action.required = False

    return parser.parse_args()
