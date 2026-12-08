"""
sanjaya CLI — generate an annotated reading environment from a TEI XML source.

Usage:
    sanjaya --config config.yaml
    sanjaya --config config.yaml --chunk 1.1 1.2
    sanjaya --config config.yaml --debug input output
"""

import argparse
import sys
from pathlib import Path

import yaml
from perseus_cts.models import TEIDocument

from sanjaya.llm.annotations import ModelUnavailableError, set_debug
from sanjaya.site.generator import Generator
from sanjaya.utils import load_object


DEFAULT_TEMPLATES_DIR = Path(__file__).parent / "templates"


def _build_annotators(annotator_configs: list) -> list:
    annotators = []
    for entry in annotator_configs:
        cls = load_object(entry["class"])
        annotators.append(cls(**entry.get("args", {})))
    return annotators


def main():
    parser = argparse.ArgumentParser(
        prog="sanjaya",
        description="Generate an annotated reading environment from a TEI XML source.",
    )
    parser.add_argument(
        "--config",
        required=True,
        metavar="FILE",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--chunk",
        nargs="*",
        metavar="ID",
        help="Process only these chunk IDs (overrides chunk_filter in config).",
    )
    parser.add_argument(
        "--no-db",
        action="store_true",
        help="Skip writing the SQLite database (useful for debugging HTML output).",
    )
    parser.add_argument(
        "--no-html",
        action="store_true",
        help="Skip HTML generation, only output JSON data.",
    )
    parser.add_argument(
        "--debug",
        nargs="+",
        choices=["input", "output"],
        metavar="{input,output}",
        help="Print model traffic to the console: 'input' for messages sent, "
             "'output' for raw responses received, or both.",
    )
    cli_args = parser.parse_args()

    debug = set(cli_args.debug or [])
    set_debug(input="input" in debug, output="output" in debug)

    config_path = Path(cli_args.config).resolve()
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Resolve relative paths against the config file's directory so configs
    # are portable — moving the config and its data together keeps things working.
    config_dir = config_path.parent

    source_file = config_dir / config["source"]["file"]
    output_dir = config_dir / config["output"]["dir"]

    raw_template_dir = config.get("templates", {}).get("dir")
    if raw_template_dir:
        template_dir = Path(raw_template_dir)
        if not template_dir.is_absolute():
            template_dir = config_dir / template_dir
    else:
        template_dir = DEFAULT_TEMPLATES_DIR

    # CLI --chunk takes precedence over config chunk_filter when provided.
    chunk_filter = cli_args.chunk or config.get("chunk_filter")

    doc = TEIDocument(str(source_file))
    annotators = _build_annotators(config["annotators"])

    gen = Generator(
        document=doc,
        template_dir=template_dir,
        subunit_xpath=config["source"]["xpath"],
        annotator_list=annotators,
        work=config["work"]["title"],
        author=config["work"]["author"],
        output_dir=output_dir,
        chunk_filter=chunk_filter,
    )
    try:
        gen.generate_site(write_db=not cli_args.no_db, write_html=not cli_args.no_html)
    except ModelUnavailableError as e:
        # Chunks finished before the outage are cached; re-running resumes there.
        sys.exit(f"Stopped: {e}\nRe-run once the model server is back; finished chunks are cached.")


if __name__ == "__main__":
    main()
