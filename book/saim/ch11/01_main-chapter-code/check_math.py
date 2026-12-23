"""Reproduce the six printed checks directly from the numbered files."""
import argparse
from pathlib import Path
import runpy


def check(section):
    folder = Path(__file__).resolve().parent
    script, = folder.glob(f"step_{section:02}_*.py")
    runpy.run_path(str(script),run_name="__main__")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("section",type=int,nargs="?",choices=range(1,7))
    s = p.parse_args().section
    for i in ([s] if s else range(1,7)):
        check(i)
