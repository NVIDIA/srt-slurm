from srtctl.runtime_scripts.nsys_export import export_reports


def test_partial_failure_preserves_other_reports(tmp_path):
    nsys = tmp_path / "nsys"
    nsys.write_text(
        '#!/bin/sh\n[ "$1 $2 $3 $4" = "export --type=sqlite --tables=^StringIds$,^CUPTI_ACTIVITY_KIND_KERNEL$ -o" ] || exit 2\necho result > "$5"\ncase "$6" in *bad.nsys-rep) exit 1;; esac\n'
    )
    nsys.chmod(0o755)
    for name in ("bad", "good"):
        (tmp_path / f"{name}.nsys-rep").touch()
    assert export_reports(str(nsys), tmp_path) == 1
    assert sorted(p.name for p in tmp_path.rglob("*.sqlite")) == ["good.kernels.sqlite"]
