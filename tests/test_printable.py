import pytest

from file_index.cli import _printable


@pytest.mark.parametrize(
    "hostile",
    ["\u202e", "\u202a", "\u202d", "\u2066", "\u2069", "\u200b", "\u200d", "\ufeff"],
)
def test_format_characters_are_replaced_visibly(hostile):
    assert _printable(f"report{hostile}.txt") == "report\ufffd.txt"


def test_right_to_left_override_filename_cannot_reorder_display():
    name = "invoice_\u202etxt.exe"
    assert "\u202e" not in _printable(name)


def test_zero_width_joiner_is_replaced():
    assert _printable("a\u200db") == "a\ufffdb"


@pytest.mark.parametrize(
    "name", ["caf\u00e9 menu.txt", "\u65e5\u672c\u8a9e\u30e1\u30e2.md", "plain.txt"]
)
def test_ordinary_names_are_unchanged(name):
    assert _printable(name) == name


def test_control_characters_still_replaced():
    assert _printable("a\x1b[31mb\x00") == "a\ufffd[31mb\ufffd"
