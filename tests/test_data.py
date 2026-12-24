import numpy as np
import torch

import data as D
import faces


def test_preprocess_gives_the_model_input_format():
    out = D.preprocess(np.random.default_rng(0).integers(0, 255, (200, 160, 3), dtype=np.uint8))
    assert out.shape == (48, 48) and out.dtype == np.uint8


def test_duplicates_are_removed_from_train_not_from_test():
    face = np.arange(48 * 48, dtype=np.uint8).reshape(48, 48)
    images = np.stack([face, face, np.zeros_like(face), face.T])
    blank, duplicate = D.find_bad_images(images, np.array(["train", "test", "train", "train"]))
    assert blank.tolist() == [False, False, True, False]
    assert duplicate.tolist() == [True, False, False, False]


def test_augmentation_keeps_shape_and_range():
    torch.manual_seed(0)
    out = D.augment(torch.rand(8, 1, 48, 48))
    assert out.shape == (8, 1, 48, 48) and out.min() >= 0 and out.max() <= 1


def test_rare_classes_weigh_more():
    w = D.class_weights(np.repeat(np.arange(7), [100, 5, 100, 200, 100, 100, 100]))
    assert w.argmax() == 1 and w.argmin() == 3


def test_crop_outside_the_image_is_padded():
    assert faces.crop(np.zeros((50, 50, 3), np.uint8), (-10, 30, 40)).shape == (40, 40, 3)


def test_no_face_in_an_empty_image():
    assert faces.find_faces(faces.create_detector(), np.full((240, 320, 3), 127, np.uint8)) == []
