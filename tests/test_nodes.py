import numpy as np
import pytest

from pygen.nodes.image import composite, pick_closest_size, resize_to_allowed
from pygen.nodes.inpaint import inpaint
from pygen.nodes.mask import make_mask

SIZES = [[1024, 1024], [1536, 1024], [1024, 1536]]


class Ctx:
    def __init__(self):
        self.cost = 0.0

    def add_cost(self, usd):
        self.cost += usd


@pytest.mark.parametrize("w,h,expected", [(1200, 800, (1536, 1024)), (800, 1200, (1024, 1536)), (900, 1000, (1024, 1024))])
def test_pick_closest_size(w, h, expected):
    assert pick_closest_size(w, h, SIZES) == expected


def test_resize_to_allowed_returns_exact_size():
    img = np.zeros((700, 1300, 3), np.uint8)
    out = resize_to_allowed(Ctx(), img, SIZES)
    assert out.shape == (1024, 1536, 3)


def test_rect_mask():
    img = np.zeros((100, 100, 3), np.uint8)
    m = make_mask(Ctx(), img, shape="rect", box=[10, 20, 29, 39])
    assert m.dtype == np.uint8
    assert m[30, 20] == 255 and m[5, 5] == 0
    assert (m == 255).sum() == 20 * 20


def test_color_mask_keeps_largest_region_and_fills_holes():
    img = np.full((100, 100, 3), 200, np.uint8)
    img[20:60, 20:60] = (255, 0, 0)  # object
    img[35:45, 35:45] = (255, 255, 255)  # highlight inside the object
    img[90:92, 90:92] = (255, 0, 0)  # small noise of the same color
    m = make_mask(Ctx(), img, shape="color", color=[255, 0, 0], tolerance=10)
    assert m[40, 40] == 255  # hole filled
    assert m[91, 91] == 0  # noise dropped
    assert (m == 255).sum() == 40 * 40


def test_grow_expands_mask():
    img = np.zeros((100, 100, 3), np.uint8)
    base = make_mask(Ctx(), img, shape="rect", box=[40, 40, 59, 59])
    grown = make_mask(Ctx(), img, shape="rect", box=[40, 40, 59, 59], grow=5)
    assert (grown > 0).sum() > (base > 0).sum()


def test_composite_keeps_unmasked_pixels_exact():
    base = np.full((10, 10, 3), 10, np.uint8)
    overlay = np.full((10, 10, 3), 250, np.uint8)
    mask = np.zeros((10, 10), np.uint8)
    mask[:, 5:] = 255
    out = composite(Ctx(), base, overlay, mask)
    assert (out[:, :5] == 10).all() and (out[:, 5:] == 250).all()


def test_inpaint_with_empty_mask_skips_provider():
    img = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    ctx = Ctx()
    out = inpaint(ctx, img, np.zeros((32, 32), np.uint8), provider="does-not-exist")
    assert np.array_equal(out, img) and ctx.cost == 0


def test_inpaint_rejects_mismatched_mask():
    with pytest.raises(ValueError, match="does not match"):
        inpaint(Ctx(), np.zeros((32, 32, 3), np.uint8), np.full((16, 16), 255, np.uint8))
