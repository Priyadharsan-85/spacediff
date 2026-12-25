"""campath.py: a camera path with a leap in it is wrong, however many cameras it places."""
import numpy as np

from campath import believable, split
from colmap_io import Image, rotmat2qvec
from render_test_views import look_at


def lap(numbers, wrong=(), pause=()):
    """Cameras on a lap around a room; the ones in `wrong` stand on the opposite side of it."""
    out, turn = [], 0.0
    for n in range(max(numbers) + 1):
        turn += 0 if n in pause else 2 * np.pi / 60
        if n not in numbers:
            continue
        a = turn + (np.pi if n in wrong else 0)
        c = np.array([2 * np.cos(a), -1.1, 2 * np.sin(a)])
        R = look_at(c, np.zeros(3))
        out.append(Image(n, rotmat2qvec(R), -R @ c, 1, f"frame_{n:04d}.jpg"))
    return out


def test_a_normal_lap_is_one_stretch():
    assert len(split(lap(range(60)))) == 1
    assert believable(lap(range(60))) == 60


def test_missing_frames_are_no_leap():
    assert len(split(lap([n for n in range(60) if not 20 <= n < 30]))) == 1


def test_standing_still_for_most_of_the_time_is_no_leap():
    assert len(split(lap(range(60), pause=range(5, 45)))) == 1


def test_a_single_wrong_camera_does_not_end_the_path():
    images = lap(range(60), wrong=[30])
    assert [len(s) for s in split(images)] == [59, 1]
    assert believable(images) == 58


def test_half_a_room_folded_over_loses_to_a_correct_half():
    folded = lap([n for n in range(60) if not 30 <= n < 36], wrong=range(36, 60))
    assert [len(s) for s in split(folded)] == [30, 24]
    assert believable(folded) < believable(lap(range(28)))


def steps(lengths):
    """A straight walk with steps of these lengths, looking the same way all the time."""
    x = np.concatenate([[0], np.cumsum(lengths)])
    return [Image(n, np.array([1.0, 0, 0, 0]), np.array([-v, 0, 0]), 1, f"frame_{n:04d}.jpg") for n, v in enumerate(x)]


def test_hurrying_for_a_second_is_no_leap():
    """The second real room: the longest step was a little over the limit, right after a long one."""
    walk = lambda *middle: steps([.1] * 15 + list(middle) + [.1] * 15)  # noqa: E731
    assert len(split(walk(.8, 1.0, .3))) == 1
    assert len(split(walk(.1, 1.2, .1))) == 2  # out of nowhere


def test_there_and_back_again_is_a_leap():
    images = steps([.1] * 15 + [1.5, -1.5] + [.1] * 15)
    assert [len(s) for s in split(images)] == [32, 1]


def test_very_few_cameras():
    assert believable([]) == 0
    assert believable(lap(range(2))) == 2


def test_a_quick_turn_is_no_leap():
    """The first real scan: 62 degrees in half a second, and 89 around a picture that was left out."""
    images = lap(range(60))
    for im in images[30:]:  # from here on the phone looks 89 degrees further round
        c, turn = im.center, np.radians(89)
        R = np.array([[np.cos(turn), 0, np.sin(turn)], [0, 1, 0], [-np.sin(turn), 0, np.cos(turn)]]) @ im.R
        im.qvec, im.tvec = rotmat2qvec(R), -R @ c
    assert believable(images) == 60
