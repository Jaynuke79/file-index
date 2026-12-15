import pytest

from file_index.cli import _printable


@pytest.mark.parametrize(
    "hostile",
    ["‮", "‪", "‭", "⁦", "⁩", "​", "‍", "﻿"],
)
def test_format_characters_are_replaced_visibly(hostile):
    assert _printable(f"report{hostile}.txt") == "report�.txt"


def test_right_to_left_override_filename_cannot_reorder_display():
    name = "invoice_‮txt.exe"
    assert "‮" not in _printable(name)


def test_zero_width_joiner_is_replaced():
    assert _printable("a‍b") == "a�b"


@pytest.mark.parametrize("name", ["café menu.txt", "日本語メモ.md", "plain.txt"])
def test_ordinary_names_are_unchanged(name):
    assert _printable(name) == name


def test_control_characters_still_replaced():
    assert _printable("a\x1b[31mb\x00") == "a�[31mb�"
