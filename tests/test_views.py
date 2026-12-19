"""細節檢視：每一種都回傳 uint8 RGB、大小一樣、不放大、結果每次都一樣。"""
import numpy as np
import pytest

from test_damage import make
from tcg_grader import damage, views


@pytest.fixture(scope="module")
def photo():
    return make(speck=(30.0, 1.5, 0.4))


def test_every_view_is_uint8_rgb_same_size(photo):
    img, loc = photo
    ppm = min(loc["px_per_mm"], damage.PPM_MAX)
    shape = (int(round((88 + 2 * damage.MARGIN_MM) * ppm)) + 1, int(round((63 + 2 * damage.MARGIN_MM) * ppm)) + 1, 3)
    for kind in views.KINDS:
        v = views.render(img, loc, kind)
        assert v.dtype == np.uint8 and v.shape == shape, kind
        assert np.array_equal(v, views.render(img, loc, kind)), kind


def test_never_upscales_and_can_downscale(photo):
    img, loc = photo
    full = views.render(img, loc, "original")
    assert views.render(img, loc, "original", px_per_mm=500).shape == full.shape
    assert views.render(img, loc, "tophat", px_per_mm=8).shape == (int(round(90 * 8)) + 1, int(round(65 * 8)) + 1, 3)


def test_speck_shows_up_in_enhanced_views(photo):
    img, loc = photo
    ppm = min(loc["px_per_mm"], damage.PPM_MAX)
    y, x = int((1.5 + damage.MARGIN_MM) * ppm), int((30.0 + damage.MARGIN_MM) * ppm)
    hat = views.render(img, loc, "tophat")[..., 0].astype(int)
    assert hat[y - 3:y + 4, x - 3:x + 4].max() > 200                # 白點在細節圖上是亮的
    assert abs(int(np.median(hat[y - 5:y + 6, x + 40:x + 80])) - 128) < 10   # 平的邊框是中間灰
    de = views.render(img, loc, "deltaE")[..., 0]
    assert de[y - 3:y + 4, x - 3:x + 4].max() > 3 * np.median(de[y - 5:y + 6, x + 40:x + 80]) + 30


def test_unknown_kind_rejected(photo):
    with pytest.raises(ValueError):
        views.render(photo[0], photo[1], "xray")
