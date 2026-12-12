from geo import RELATIONS, dedupe, in_ego, point_in_bfov

TABLE = [0, -20, 40, 20]  # bàn trước mặt, thấp hơn tầm mắt


def test_bottle_on_table():
    assert RELATIONS["on"]([2, -8, 4, 10], TABLE)


def test_bottle_on_floor_is_not_on_table():
    assert not RELATIONS["on"]([60, -40, 4, 8], TABLE)


def test_under():
    assert RELATIONS["under"]([0, -35, 10, 8], TABLE)


def test_sides_wrap_around_seam():
    assert RELATIONS["left_of"]([-30, 0, 5, 5], [0, 0, 5, 5])
    assert RELATIONS["right_of"]([30, 0, 5, 5], [0, 0, 5, 5])
    assert RELATIONS["right_of"]([-170, 0, 5, 5], [170, 0, 5, 5])
    assert RELATIONS["opposite"]([179, 0, 5, 5], [0, 0, 5, 5])


def test_ego_sectors():
    assert in_ego([95, 0, 5, 5], 0, "right")
    assert in_ego([-175, 0, 5, 5], 10, "back")
    assert not in_ego([0, 0, 5, 5], 0, "left")


def test_point_in_bfov_across_seam():
    assert point_in_bfov(179, 0, [-178, 0, 10, 10])
    assert not point_in_bfov(20, 0, [0, 0, 10, 10])


def test_dedupe_merges_same_object_from_two_views():
    out = dedupe([(0.9, [10, 0, 20, 20]), (0.8, [12, 1, 20, 20]), (0.7, [100, 0, 20, 20])])
    assert [s for s, _ in out] == [0.9, 0.7]
