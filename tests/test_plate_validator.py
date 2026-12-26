import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from plate_validator import (PlateCandidate, format_plate, normalize, vote_label,  # noqa: E402
                             vote_plates)


def n(s):
    return normalize(s, 0.9)


def test_clean_standard():
    c = n("TN 37 AB 1234")
    assert c.valid and c.text == "TN37AB1234" and c.formatted == "TN 37 AB 1234"


def test_confusions_by_position():
    assert n("TN37A81234").text == "TN37AB1234"      # 8 in series -> B
    assert n("TN3TAB1Z34").text == "TN37AB1234"      # T/Z in digits -> 7/2
    assert n("KA05MO1Z34").text == "KA05MO1234"      # letters kept in series, Z->2 in number
    assert n("0L1CAB1234").text == "DL1CAB1234" or n("0L1CAB1234").valid
    assert n("MH12DE1433").text == "MH12DE1433"
    assert n("5HO1AB1234").valid                      # 5->S, O->0 in district


def test_ind_prefix_and_noise():
    assert n("INDTN37AB1234").text == "TN37AB1234"
    assert n("TN-37-AB-1234").text == "TN37AB1234"
    assert n(".TN37AB1234|").text == "TN37AB1234"


def test_single_digit_district_and_short_series():
    assert n("DL3C1234").text == "DL3C1234"
    assert n("KA011234").text == "KA011234"


def test_bh_series():
    c = n("22BH1234AB")
    assert c.valid and c.kind == "bh" and c.formatted == "22 BH 1234 AB"
    assert n("22 8H 1234 A").text == "22BH1234A"


def test_invalid():
    c = n("HELLO")
    assert not c.valid


def test_vote_majority():
    cands = [PlateCandidate("TN37AB1234", "", 0.90, True), PlateCandidate("TN37AB1284", "", 0.95, True),
             PlateCandidate("TN37AB1234", "", 0.80, True)]
    v = vote_plates(cands)
    assert v.plate == "TN37AB1234" and v.votes == 2 and v.valid


def test_vote_charlevel():
    cands = [n("TN37AB1Z34"), n("TN37A81234"), n("TH37AB1234")]
    cands = [PlateCandidate(c.text, "", 0.8, c.valid) for c in cands]
    v = vote_plates(cands)
    assert v.plate == "TN37AB1234"


def test_vote_empty_and_none():
    assert vote_plates([None, None, None]).plate == ""


def test_vote_label():
    assert vote_label([("Truck", .9), ("Car", .5), ("Truck", .7)])[0] == "Truck"
    assert vote_label([("Unknown (IR Night Mode)", 1), ("White", .4)])[0] == "White"
    assert vote_label([("Unknown (IR Night Mode)", 1)])[0] == "Unknown (IR Night Mode)"


def test_format():
    assert format_plate("KA05M1234") == "KA 05 M 1234"
    assert format_plate("") == ""
