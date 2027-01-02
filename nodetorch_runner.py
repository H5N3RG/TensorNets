"""Independent executable observer for a real Python entrypoint."""
import argparse
import runpy
import sys
from pathlib import Path
from nodetorch import Observer, json_sink
from nodetorch_source import SourceLocator


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry",type=Path)
    parser.add_argument("trace",type=Path)
    args=parser.parse_args()
    entry=args.entry.resolve()
    sys.path.insert(0,str(entry.parent))
    sys.argv=[str(entry)]
    # Capture only the project source files. A standalone runner given a large
    # directory can still execute without a locator.
    files={}
    try:
        size=0
        for path in entry.parent.rglob("*.py"):
            if path.is_symlink() or not path.is_file():continue
            size+=path.stat().st_size
            if len(files)>=32 or size>512*1024:
                files={};break
            files[path.relative_to(entry.parent).as_posix()]=path.read_bytes().decode("utf-8")
        locator=SourceLocator(entry.parent,files)
    except (OSError,ValueError,RecursionError):
        locator=None
    with Observer(json_sink(args.trace.resolve()),source_locator=locator):
        runpy.run_path(str(entry),run_name="__main__")


if __name__=="__main__":
    main()
