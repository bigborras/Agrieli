from TEMPORARY_FILES.drawStructure import build_all_groups


def test_number_of_groups():
    n = 8
    groups = build_all_groups(n)
    assert len(groups) == n
