import csv

import pytest

from roastlm.runlog import COLUMNS, log_run


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_ok_row(tmp_path):
    p = tmp_path / "e.csv"
    with log_run("s", {"a": 1}, csv_path=p) as run:
        run.metrics["x"] = 2
    (r,) = rows(p)
    assert list(r) == COLUMNS
    assert r["status"] == "ok" and r["stage"] == "s" and r["error"] == ""
    assert r["config"] == '{"a": 1}' and r["metrics"] == '{"x": 2}'
    assert float(r["duration_s"]) >= 0


def test_failed_row_reraises(tmp_path):
    p = tmp_path / "e.csv"
    with pytest.raises(ValueError, match="boom"):
        with log_run("s", {}, csv_path=p):
            raise ValueError("boom")
    (r,) = rows(p)
    assert r["status"] == "failed" and r["error"] == "ValueError: boom"


def test_keyboard_interrupt(tmp_path):
    p = tmp_path / "e.csv"
    with pytest.raises(KeyboardInterrupt):
        with log_run("s", {}, csv_path=p):
            raise KeyboardInterrupt
    (r,) = rows(p)
    assert r["status"] == "failed" and r["error"].startswith("KeyboardInterrupt")


def test_header_once(tmp_path):
    p = tmp_path / "e.csv"
    for _ in range(3):
        with log_run("s", {}, csv_path=p):
            pass
    assert p.read_text(encoding="utf-8").count("run_id") == 1
    assert len(rows(p)) == 3


def test_header_written_for_empty_file(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text("")
    with log_run("s", {}, csv_path=p):
        pass
    assert len(rows(p)) == 1


def test_cyrillic_commas_newlines(tmp_path):
    p = tmp_path / "e.csv"
    with pytest.raises(RuntimeError):
        with log_run("s", {"текст": "а, б\nв"}, csv_path=p) as run:
            run.metrics["m"] = "привет, мир\n"
            raise RuntimeError("ошибка, с\nпереносом")
    (r,) = rows(p)
    assert "текст" in r["config"] and "а, б\\nв" in r["config"]
    assert r["metrics"] == '{"m": "привет, мир\\n"}'
    assert r["error"] == "RuntimeError: ошибка, с\nпереносом"
