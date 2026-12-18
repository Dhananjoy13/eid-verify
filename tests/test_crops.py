import numpy as np

from eidverify.crops import square_crop


def test_crop_is_square_and_centred():
    img = np.zeros((400, 600, 3), np.uint8)
    img[150:250, 250:350] = 255  # a white 100x100 "face"
    out = square_crop(img, np.array([250, 150, 350, 250]), scale=2.0, size=200)
    assert out.shape == (200, 200, 3)
    # the box fills the middle half of the crop
    assert out[100, 100].min() == 255
    assert out[60:140, 60:140].min() == 255
    assert out[10, 10].max() == 0


def test_outside_image_is_black_not_replicated():
    img = np.full((100, 100, 3), 200, np.uint8)
    out = square_crop(img, np.array([0, 0, 50, 50]), scale=2.0, size=100)
    assert out[0, 0].max() == 0  # top-left lies outside the image
    assert out[75, 75].min() == 200  # inside the image
