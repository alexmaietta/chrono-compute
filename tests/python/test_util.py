# SPDX-License-Identifier: BSD-3-Clause
import os
import sys
import sysconfig
import threading

import pytest

import chrono_compute
from chrono_compute import util

CHOICE_VARIABLE = "CHRONO_COMPUTE_TEST_CHOICE"
MISSING_LIBRARY = "chrono_compute_no_such_library"


def native_handle(fd: int) -> int:
    if sys.platform == "win32":
        import msvcrt

        return msvcrt.get_osfhandle(fd)
    return fd


@pytest.mark.skipif(
    not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="needs free-threaded Python"
)
def test_import_keeps_the_gil_disabled():
    assert sys.version_info >= (3, 13) and not sys._is_gil_enabled()


def test_version_matches_build_info():
    info = util.get_build_info()
    assert chrono_compute.__version__ == info.full_version
    assert info.version.major == int(info.full_version.split(".")[0])
    assert isinstance(info.modified, bool)
    assert info.commit and len(info.build_date) == len("2026-01-01T00:00:00Z")


def test_version_compares_hashes_and_prints():
    assert util.Version(1, 2, 3) == util.Version(1, 2, 3)
    assert util.Version(1, 2, 3) < util.Version(1, 3)
    assert util.Version(2) > util.Version(1, 9, 9)
    assert util.Version(1) <= util.Version(1) >= util.Version(0, 9)
    assert util.Version(1) != util.Version(1, 0, 1)
    assert len({util.Version(1, 2, 3), util.Version(1, 2, 3)}) == 1
    assert str(util.Version(1, 2, 3)) == util.Version(1, 2, 3).to_string() == "1.2.3"
    assert repr(util.Version(1, 2, 3)) == "Version(1, 2, 3)"


def test_errors_derive_from_error():
    assert issubclass(util.Error, RuntimeError)
    for error in (util.UnsupportedError, util.DeviceLostError, util.OutOfMemoryError):
        assert issubclass(error, util.Error)


@pytest.fixture
def captured_log():
    messages = []
    previous = util.get_log_level()
    util.set_log_sink(lambda level, message: messages.append((level, message)))
    util.set_log_level(util.LogLevel.DEBUG)
    yield messages
    util.set_log_sink(None)
    util.set_log_level(previous)


@pytest.mark.thread_unsafe(reason="the log sink is process-wide")
def test_log_level_filters_what_the_sink_receives(captured_log):
    util.log(util.LogLevel.WARNING, "hello")
    util.set_log_level(util.LogLevel.ERROR)
    util.log(util.LogLevel.INFO, "dropped")
    util.log(util.LogLevel.ERROR, "kept")
    assert captured_log == [(util.LogLevel.WARNING, "hello"), (util.LogLevel.ERROR, "kept")]


@pytest.mark.thread_unsafe(reason="the log sink is process-wide")
def test_log_sink_from_many_threads(captured_log):
    def worker(index):
        for step in range(100):
            util.log(util.LogLevel.INFO, f"{index}:{step}")

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(captured_log) == 800


@pytest.mark.thread_unsafe(reason="the log sink is process-wide")
def test_run_logging_exceptions_logs_what_the_run_raises(captured_log):
    ran = []

    def broken_task():
        raise ValueError("broken")

    util.run_logging_exceptions("a task", lambda: ran.append(True))
    util.run_logging_exceptions("a broken task", broken_task)
    [(level, message)] = captured_log
    assert ran == [True] and level == util.LogLevel.ERROR
    assert message.startswith("a broken task threw: ") and "ValueError: broken" in message


def test_log_sink_rejects_non_callables():
    with pytest.raises(TypeError):
        util.set_log_sink(42)  # type: ignore[arg-type]


@pytest.mark.thread_unsafe(reason="the log color is process-wide")
def test_log_color_round_trips():
    previous = util.get_log_color()
    try:
        for color in (util.LogColor.ALWAYS, util.LogColor.NEVER, util.LogColor.AUTO):
            util.set_log_color(color)
            assert util.get_log_color() == color
    finally:
        util.set_log_color(previous)


def test_text_helpers():
    assert util.format_count(1, "device") == "1 device"
    assert util.format_count(2, "device") == "2 devices"
    assert util.lowercase("MiXeD") == "mixed"
    assert util.join(["a", "b"]) == "a, b"
    assert util.join(["a", "b"], "+") == "a+b"
    assert util.split("a,b,,c", ",") == ["a", "b", "", "c"]
    assert util.split_last("a.b.c", ".") == ("a.b", "c")
    assert util.is_identifier("name_1") and not util.is_identifier("1name")


def test_digest_is_fnv1a_of_text_and_bytes():
    assert util.digest("") == "cbf29ce484222325"
    assert util.digest(b"a") == "af63dc4c8601ec8c"
    assert util.digest("abc") == util.digest(b"abc")


@pytest.mark.thread_unsafe(reason="the environment is process-wide")
def test_environment_variables_and_choices(monkeypatch):
    choices = {"fast": 1, "slow": 2}
    monkeypatch.delenv(CHOICE_VARIABLE, raising=False)
    assert util.read_environment_variable(CHOICE_VARIABLE) == ""
    assert util.read_environment_choice(CHOICE_VARIABLE, choices) is None

    monkeypatch.setenv(CHOICE_VARIABLE, "Slow")
    assert util.read_environment_variable(CHOICE_VARIABLE) == "Slow"
    assert util.read_environment_choice(CHOICE_VARIABLE, choices) == 2

    monkeypatch.setenv(CHOICE_VARIABLE, "green")
    with pytest.raises(util.Error, match='"green"; it may be fast or slow'):
        util.read_environment_choice(CHOICE_VARIABLE, choices)


def test_unknown_choice_raises_chrono_compute_error():
    with pytest.raises(util.Error, match='COLOR is "green"; it may be red or blue'):
        util.throw_unknown_choice("COLOR", "green", ["red", "blue"])


def test_unimplemented_work_raises_unsupported_error():
    with pytest.raises(util.UnsupportedError, match="Texture.Export isn't implemented yet"):
        util.throw_unimplemented("Texture.Export")


def test_retirement_releases_once_pinned_generations_finish():
    retirement = util.Retirement()
    released = []
    retirement.retire(lambda: released.append("unpinned"))
    assert released == ["unpinned"]

    generation = retirement.pin()
    retirement.retire(lambda: released.append("pinned"))
    retirement.set_generation(generation + 1)
    assert retirement.generation == generation + 1
    assert retirement.deferred_count == 1
    assert retirement.is_visible(generation)

    done = False
    retirement.unpin(generation, lambda: done)
    retirement.drain()
    assert retirement.is_visible(generation) and released == ["unpinned"]

    done = True
    retirement.drain()
    assert not retirement.is_visible(generation)
    assert released == ["unpinned", "pinned"] and retirement.deferred_count == 0


@pytest.mark.thread_unsafe(reason="the log sink is process-wide")
def test_retirement_logs_releases_that_raise(captured_log):
    def broken_release():
        raise ValueError("broken release")

    util.Retirement().retire(broken_release)
    [(level, message)] = captured_log
    assert level == util.LogLevel.ERROR and "broken release" in message


def test_retirement_rejects_misuse():
    retirement = util.Retirement()
    with pytest.raises(util.Error, match="nothing pins"):
        retirement.unpin(7)
    retirement.set_generation(2)
    with pytest.raises(util.Error, match="back from 2 to 1"):
        retirement.set_generation(1)


def test_library_finds_loaded_modules_and_their_symbols():
    module_file = chrono_compute._chrono_compute.__file__
    assert not util.Library()
    assert util.Library.find_loaded([module_file])
    assert not util.Library.find_loaded([MISSING_LIBRARY])
    assert util.Library.load([MISSING_LIBRARY, module_file]).name == module_file
    assert not util.Library.load([MISSING_LIBRARY], ["missing_directory"])

    library = util.Library.open(module_file)
    assert library.name == module_file
    assert library.find_symbol("PyInit__chrono_compute")
    assert library.find_symbol("chrono_compute_no_such_symbol") is None


def test_library_says_why_a_file_wont_open(tmp_path):
    with pytest.raises(util.Error, match="can't load .*missing"):
        util.Library.open(tmp_path / "missing")


def test_copied_handles_keep_a_pipe_open_until_released():
    read, write = os.pipe()
    handle = native_handle(read)
    copies = [util.copy_handle(handle), *util.copy_handles([handle])]
    os.close(read)
    os.write(write, b"x")

    util.release_handle(copies[0])
    os.write(write, b"x")

    util.release_handles(copies[1:])
    with pytest.raises(OSError):
        os.write(write, b"x")
    os.close(write)


def test_message_holds_bytes_and_handles():
    assert util.Message().bytes == b""
    assert util.Message().handles == []

    message = util.Message(b"payload")
    assert message.attach([3, 4]) is message
    assert message.bytes == b"payload"
    assert message.handles == [3, 4]


def test_message_closes_adopted_handles_but_not_attached_ones():
    read, write = os.pipe()
    attached = util.Message(b"").attach([native_handle(read)])
    adopted = util.Message(b"").adopt([util.copy_handle(native_handle(read))])

    del attached
    os.close(read)
    os.write(write, b"x")

    del adopted
    with pytest.raises(OSError):
        os.write(write, b"x")
    os.close(write)
