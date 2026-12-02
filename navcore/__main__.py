"""Run the 2D navigation pipeline with the selected dataset adapter."""
import argparse
import sys

COMMANDS = {
    "avdn": "AVDN",
    "citynav": "CityNav",
    "satnav": "SatNav",
}


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="python -m navcore", description=__doc__, usage="%(prog)s DATASET COMMAND [options]")
    parser.add_argument("dataset", type=str.lower, choices=COMMANDS)
    dataset = parser.parse_args(args[:1]).dataset
    if dataset == 'satnav':
        from SatNav.cli import main as satnav_main
        return satnav_main(args[1:])
    from .runner import dataset_main
    return dataset_main(COMMANDS[dataset], args[1:])


if __name__ == "__main__":
    main()
