from types import SimpleNamespace

import pytest

from pipeline import llm_guard


def test_check_finish_reason_stop_ok():
    llm_guard.check_finish_reason("stop")  # should not raise


def test_check_finish_reason_tool_calls_ok():
    llm_guard.check_finish_reason("tool_calls")  # should not raise


def test_check_finish_reason_length_raises():
    with pytest.raises(llm_guard.TruncatedCompletionError):
        llm_guard.check_finish_reason("length")


def test_check_finish_reason_content_filter_raises():
    with pytest.raises(llm_guard.TruncatedCompletionError):
        llm_guard.check_finish_reason("content_filter")


def test_error_message_includes_context():
    with pytest.raises(llm_guard.TruncatedCompletionError) as excinfo:
        llm_guard.check_finish_reason("length", context="cimzia/uhc indication=ra")
    assert "cimzia/uhc indication=ra" in str(excinfo.value)


def _fake_response(finish_reason):
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish_reason)])


def test_assert_response_complete_ok_for_stop():
    llm_guard.assert_response_complete(_fake_response("stop"))


def test_assert_response_complete_raises_for_length():
    with pytest.raises(llm_guard.TruncatedCompletionError):
        llm_guard.assert_response_complete(_fake_response("length"))
