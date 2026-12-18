"""Exercise several renderer --list invocations in one isolated Python process."""

from contextlib import redirect_stdout
from io import StringIO
import json
import sys


if __name__ == "__main__":
    from scripts.render_docs_screenshots import main

    results = {}
    for key, arguments in json.load(sys.stdin).items():
        with redirect_stdout(StringIO()) as output:
            status = main(["--list", *arguments])
        if status:
            raise SystemExit(status)
        results[key] = output.getvalue().split()
    json.dump(results, sys.stdout)
