import numpy as np
import pytest
from PIL import Image

from pygen.nodes.image import composite, pick_closest_size, resize_to_allowed
from pygen.nodes.inpaint import inpaint
from pygen.nodes.io import input_node, output_node
from pygen.nodes.mask import make_mask
from pygen.nodes.model import img2img
from pygen.nodes.prompt import enhance_prompt

SIZES = [[1024, 1024], [1536, 1024], [1024, 1536]]


class Ctx:
    def __init__(self):
        self.cost = 0.0

    def add_cost(self, usd):
        self.cost += usd


def noise(h=64, w=96, seed=0):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


@pytest.mark.parametrize("w,h,expected", [(1200, 800, (1536, 1024)), (800, 1200, (1024, 1536)), (900, 1000, (1024, 1024))])
def test_pick_closest_size(w, h, expected):
    assert pick_closest_size(w, h, SIZES) == expected


@pytest.mark.parametrize("mode", ["crop", "pad"])
def test_resize_to_allowed_returns_exact_size(mode):
    out = resize_to_allowed(Ctx(), np.zeros((700, 1300, 3), np.uint8), SIZES, mode=mode)["image"]
    assert out.shape == (1024, 1536, 3)


def test_pad_mode_keeps_whole_picture():
    img = np.zeros((100, 300, 3), np.uint8)
    img[:, :10] = 255  # a white stripe on the left edge must survive
    out = resize_to_allowed(Ctx(), img, [[1024, 1024]], mode="pad")["image"]
    assert out.shape == (1024, 1024, 3)
    assert out[512, 5].min() > 200


def test_rect_mask():
    m = make_mask(Ctx(), np.zeros((100, 100, 3), np.uint8), shape="rect", box=[10, 20, 29, 39])["mask"]
    assert m[30, 20] == 255 and m[5, 5] == 0
    assert (m == 255).sum() == 20 * 20


def test_color_mask_keeps_largest_region_and_fills_holes():
    img = np.full((100, 100, 3), 200, np.uint8)
    img[20:60, 20:60] = (255, 0, 0)  # object
    img[35:45, 35:45] = (255, 255, 255)  # highlight inside the object
    img[90:92, 90:92] = (255, 0, 0)  # small noise of the same color
    m = make_mask(Ctx(), img, shape="color", color=[255, 0, 0], tolerance=10)["mask"]
    assert m[40, 40] == 255 and m[91, 91] == 0
    assert (m == 255).sum() == 40 * 40


def test_composite_keeps_unmasked_pixels_exact():
    base, overlay = np.full((10, 10, 3), 10, np.uint8), np.full((10, 10, 3), 250, np.uint8)
    mask = np.zeros((10, 10), np.uint8)
    mask[:, 5:] = 255
    out = composite(Ctx(), base, overlay, mask)["image"]
    assert (out[:, :5] == 10).all() and (out[:, 5:] == 250).all()


def test_inpaint_with_empty_mask_skips_provider():
    img = noise()
    out = inpaint(Ctx(), img, np.zeros(img.shape[:2], np.uint8), provider="does-not-exist")["image"]
    assert np.array_equal(out, img)


def test_input_node_applies_defaults_and_coerces_types(tmp_path):
    Image.fromarray(noise()).save(tmp_path / "a.png")
    fields = {
        "image": {"type": "image", "required": True},
        "strength": {"type": "number", "default": 0.75, "min": 0, "max": 1},
        "count": {"type": "integer", "default": 1},
        "prompt": {"type": "string", "default": ""},
    }
    out = input_node(Ctx(), fields, {"image": str(tmp_path / "a.png"), "count": "3"})
    assert out["image"].shape == (64, 96, 3)
    assert out["strength"] == 0.75 and out["count"] == 3 and out["prompt"] == ""


@pytest.mark.parametrize(
    "values,error",
    [({}, "required field 'image'"), ({"image": "x", "strength": "2"}, "outside"), ({"image": "x", "colour": "red"}, "unknown input")],
)
def test_input_node_rejects_bad_values(values, error, monkeypatch):
    monkeypatch.setattr("pygen.nodes.io.Image.open", lambda p: Image.fromarray(noise()))
    fields = {"image": {"type": "image", "required": True}, "strength": {"type": "number", "min": 0, "max": 1}}
    with pytest.raises(ValueError, match=error):
        input_node(Ctx(), fields, values)


def test_template_enhancer_applies_style_and_fallback():
    out = enhance_prompt(Ctx(), "  a  red fox. ", provider="template", prefix="watercolor of ", suffix=", paper")["prompt"]
    assert out == "watercolor of a red fox, paper"
    empty = enhance_prompt(Ctx(), "", provider="template", prefix="watercolor of ", fallback="the scene")["prompt"]
    assert empty == "watercolor of the scene"


def test_img2img_opencv_returns_requested_count_and_strength_zero_is_identity():
    img = noise()
    out = img2img(Ctx(), img, num_images=3, strength=0.8, seed=1)["images"]
    assert len(out) == 3 and all(o.shape == img.shape for o in out)
    assert not np.array_equal(out[0], out[1])  # different variations
    same = img2img(Ctx(), img, strength=0.0)["images"][0]
    assert np.array_equal(same, img)


def test_img2img_validates_ranges():
    with pytest.raises(ValueError, match="num_images"):
        img2img(Ctx(), noise(), num_images=9)


def test_output_flattens_lists_and_keeps_same_size(tmp_path):
    ref = noise(50, 80)
    big = [noise(100, 160, seed=1), noise(100, 160, seed=2)]
    paths = output_node(Ctx(), outputs=[big, noise(50, 80)], reference=ref, directory=str(tmp_path), keep_same_size=True)["paths"]
    assert len(paths) == 3
    assert all(Image.open(p).size == (80, 50) for p in paths)
