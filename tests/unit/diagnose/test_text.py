from tests.unit.diagnose.helpers import kinds, run
from whydiff.model import TypeFamily as F


def test_text_patterns() -> None:
    found = run(F.TEXT, [("abc ", "abc"), (" x", "x")])
    assert kinds(found) == ["whitespace"] and found[0].message.endswith("-> --trim")
    found = run(F.TEXT, [("abc", "abc\r"), ("x", "x\r")])  # --trim would not help
    assert kinds(found) == ["whitespace"] and "--trim strips spaces only" in found[0].message
    assert kinds(run(F.TEXT, [("Paris", "PARIS"), ("Rome", "rome")])) == ["case"]
    found = run(F.TEXT, [("abcdefgh", "abcde"), ("1234567", "12345")])
    assert kinds(found) == ["truncation"] and "target is cut to 5" in found[0].message
