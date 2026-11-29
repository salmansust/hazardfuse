import pytest

from hazardfuse.cli import main


def test_help(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0 and "fit" in capsys.readouterr().out
