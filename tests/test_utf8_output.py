"""Generated scripts are UTF-8 whatever the encoding of the system is.

``params`` and ``edit`` read them as UTF-8. On Windows, a degree sign written
in the system's own encoding made every later edit fail.
"""
import pathlib

import pytest

from mesh2cad import convert


@pytest.mark.parametrize("writer", ["cadquery_file", "freecad_file", "openscad_file"])
def test_script_is_written_as_utf8(monkeypatch, tmp_path, writer):
    write = pathlib.Path.write_text

    def like_windows(self, data, encoding=None, **kw):
        return write(self, data, encoding=encoding or "cp1252", **kw)

    monkeypatch.setattr(pathlib.Path, "write_text", like_windows)
    monkeypatch.setattr(convert, "_parametric_script", lambda *a, **k: ("# 90° · Ø8\n", None))
    monkeypatch.setattr(convert, "_script_parameters", lambda code: [])
    dst = tmp_path / "part.txt"
    getattr(convert, writer)("part.stl", str(dst))
    assert dst.read_bytes().decode("utf-8").strip() == "# 90° · Ø8"
