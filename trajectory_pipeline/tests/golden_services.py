"""Capture golden service diagnostics in isolated fixture tests."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

from trajectory_pipeline.evaluation.golden.builder import BuildOptions, GoldenError


def exercise(service, **options):
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = service(BuildOptions(**options))
        except GoldenError as exc:
            print(str(exc), file=err)
            code = 2
    return code, out.getvalue(), err.getvalue()
