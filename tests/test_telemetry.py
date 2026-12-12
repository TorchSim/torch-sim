"""Tests for torch_sim.telemetry."""

import json
import logging
from collections.abc import Generator
from pathlib import Path

import pytest

from torch_sim import telemetry


@pytest.fixture(autouse=True)
def reset_logging() -> Generator[None]:
    """Restore root logger state and telemetry._configured after each test."""
    root = logging.getLogger()
    original_handlers = root.handlers[:]
    original_level = root.level
    original_configured = telemetry._configured

    yield

    for handler in set(root.handlers) - set(original_handlers):
        handler.close()
    root.handlers[:] = original_handlers
    root.setLevel(original_level)
    telemetry._configured = original_configured


def test_file_handler_writes_valid_json(tmp_path: Path) -> None:
    """configure_logging adds a file and a console handler; the file gets JSON lines."""
    log_file = tmp_path / "new_dir" / "test.log"  # the directory is created
    telemetry.configure_logging(log_level="DEBUG", log_file=log_file)
    assert len(logging.getLogger().handlers) == 2

    logging.getLogger("mymodule").info("structured message")
    try:
        raise ValueError("boom")  # noqa: TRY301
    except ValueError:
        logging.getLogger("err").exception("caught")
    logging.getLogger().handlers[0].flush()

    info_record, error_record = map(json.loads, log_file.read_text().splitlines())
    assert info_record["level"] == "INFO"
    assert info_record["message"] == "structured message"
    assert info_record["name"] == "mymodule"
    assert "time" in info_record
    assert "exception" not in info_record
    assert "ValueError" in error_record["exception"]


def test_console_level_filters_console_but_not_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The console shows only the requested level, the file always captures DEBUG."""
    log_file = tmp_path / "test.log"
    telemetry.configure_logging(log_level="WARNING", log_file=log_file)

    logging.getLogger("quiet").debug("debug only in file")
    logging.getLogger("quiet").warning("should appear")
    logging.getLogger().handlers[0].flush()

    captured = capsys.readouterr()
    assert "debug only in file" not in captured.out
    assert "should appear" in captured.out
    record = json.loads(log_file.read_text().splitlines()[0])
    assert record["message"] == "debug only in file"


def test_configure_logging_is_idempotent(tmp_path: Path) -> None:
    """Reconfiguring replaces and closes only telemetry's own handlers."""
    log_file = tmp_path / "test.log"
    user_handler = logging.FileHandler(tmp_path / "user.log")
    logging.getLogger().addHandler(user_handler)
    telemetry.configure_logging(log_level="INFO", log_file=log_file)
    first_handlers = logging.getLogger().handlers[:]
    telemetry.configure_logging(log_level="INFO", log_file=log_file)

    assert len(logging.getLogger().handlers) == 2
    # replaced telemetry handlers are closed, a detached user handler is not
    file_handler = first_handlers[0]
    assert isinstance(file_handler, logging.FileHandler)
    assert file_handler.stream is None
    assert user_handler.stream is not None
    user_handler.close()


def test_get_logger_auto_configures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first get_logger call configures logging; it returns named or root loggers."""
    monkeypatch.setattr(telemetry, "_configured", False)
    monkeypatch.setattr(telemetry, "_DEFAULT_LOG_FILE", tmp_path / "auto.log")

    assert telemetry.get_logger("auto").name == "auto"
    assert telemetry._configured
    assert len(logging.getLogger().handlers) == 2
    assert telemetry.get_logger() is logging.getLogger()
