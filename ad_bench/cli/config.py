"""
CLI helper for inspecting YAML configs or exporting shell default variables.
"""

import argparse
import json

from ..config import export_shell_defaults, load_yaml


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Inspect or export YAML configuration defaults.")
    parser.add_argument("--file", required=True, help="Path to YAML config file")
    parser.add_argument("--shell-env", action="store_true", help="Emit shell default assignments")
    args = parser.parse_args(argv)
    if args.shell_env:
        export_shell_defaults(args.file)
    else:
        print(json.dumps(load_yaml(args.file), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
