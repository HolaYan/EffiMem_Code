from vagent.core.action_space import CoordinateMapper
from vagent.core.vision import qwen_image_tokens, smart_resize


def test_rel1000_matches_official_denormalize():
    from vagent.eval.third_party import androtmem
    denorm = androtmem().utils.denormalize_prediction
    m = CoordinateMapper("rel1000")
    for (x, y, w, h) in [(500, 500, 1080, 2400), (0, 1000, 720, 1600), (333, 777, 540, 1170)]:
        off = denorm({"action": {"x": x, "y": y}}, w, h)["action"]
        assert m.to_pixel(x, y, w, h) == (off["x"], off["y"])


def test_abs_resized_roundtrip():
    m = CoordinateMapper("abs_resized", factor=28, max_pixels=12845056)
    w, h = 1080, 2400
    rh, rw = smart_resize(h, w, 28, 4 * 28 * 28, 12845056)
    assert m.to_pixel(rw / 2, rh / 2, w, h) == (540, 1200)
    x, y = m.from_pixel(540, 1200, w, h)
    assert m.to_pixel(x, y, w, h) == (540, 1200)


def test_qwen_image_tokens():
    assert qwen_image_tokens(448, 448, 16, 2, 3136, 1003520) == 198
    assert qwen_image_tokens(448, 448, 14, 2, 3136, 1003520) == 258  # Qwen2.5-VL: 16x16 + 2
    # max_pixels caps big screenshots
    assert qwen_image_tokens(1080, 2400, 16, 2, 3136, 1003520) <= 1003520 // 1024 + 2
