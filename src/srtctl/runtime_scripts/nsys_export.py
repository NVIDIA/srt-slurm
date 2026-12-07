# SPDX-License-Identifier: Apache-2.0
"""Export portable kernel records from completed Nsight worker reports."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

KERNEL_TABLES = "^StringIds$,^CUPTI_ACTIVITY_KIND_KERNEL$"


def export_reports(nsys: str, directory: Path) -> int:
    failures = 0
    for report in sorted(directory.rglob("*.nsys-rep")):
        target = report.with_suffix(".kernels.sqlite")
        try:
            with TemporaryDirectory(dir=report.parent) as temporary:
                output = Path(temporary) / target.name
                subprocess.run(
                    [nsys, "export", "--type=sqlite", f"--tables={KERNEL_TABLES}", "-o", str(output), str(report)],
                    check=True,
                )
                output.replace(target)
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"Kernel export failed for {report}: {exc}", file=sys.stderr)
            failures += 1
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(export_reports(sys.argv[1], Path(sys.argv[2])))
