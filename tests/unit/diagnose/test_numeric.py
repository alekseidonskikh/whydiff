from tests.unit.diagnose.helpers import kinds, run
from whydiff.model import TypeFamily as F


def test_rounding() -> None:
    found = run(F.DECIMAL, [("2.345", "2.350"), ("1.111", "1.110"), ("7.999", "8.000")])
    assert kinds(found) == ["rounding"] and "2 decimal places" in found[0].message


def test_scale() -> None:
    found = run(F.DECIMAL, [("12.50", "1250.00"), ("3.00", "300.00"), ("0.07", "7.00")])
    assert kinds(found) == ["scale"] and "100" in found[0].message


def test_offset_and_sign() -> None:
    assert kinds(run(F.INTEGER, [("10", "11"), ("20", "21"), ("5", "6")])) == ["offset"]
    assert kinds(run(F.INTEGER, [("10", "-10"), ("3", "-3")])) == ["sign"]


def test_float_noise() -> None:
    found = run(F.FLOAT, [("0.300000", "0.300001"), ("1.000000", "1.000001")])
    assert kinds(found) == ["float_noise"]
    assert "--float-digits 5 would make them equal" in found[0].message


def test_noise_suggests_digits_that_really_make_values_equal() -> None:
    # --float-digits counts significant digits: at 6 of them 1.000006 rounds
    # to 1.00001 while 1.000004 rounds to 1.00000; at 5 both are 1.0000
    found = run(F.FLOAT, [("1.000004e0", "1.000006e0"), ("2.000004e0", "2.000006e0")])
    assert "--float-digits 5 " in found[0].message


def test_noise_names_the_option_of_the_type() -> None:
    pairs = [
        ("1000.000001", "1000.000004"),
        ("2000.000002", "2000.000009"),
        ("5.000001", "5.000003"),
    ]
    found = run(F.DECIMAL, pairs)
    assert kinds(found) == ["float_noise"] and "--decimal-scale 4 " in found[0].message
    found = run(F.INTEGER, [("1000000", "1000001"), ("2000000", "2000003")])
    assert kinds(found) == ["float_noise"] and "--" not in found[0].message
