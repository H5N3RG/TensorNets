"""Independent executable observer for a real Python entrypoint."""
import argparse
import runpy
import sys
from pathlib import Path
from nodetorch import Observer, json_sink


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry",type=Path)
    parser.add_argument("trace",type=Path)
    args=parser.parse_args()
    entry=args.entry.resolve()
    sys.path.insert(0,str(entry.parent))
    sys.argv=[str(entry)]
    with Observer(json_sink(args.trace.resolve())):
        runpy.run_path(str(entry),run_name="__main__")


if __name__=="__main__":
    main()
