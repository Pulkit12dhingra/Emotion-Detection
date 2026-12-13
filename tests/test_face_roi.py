import unittest

import numpy as np

from face_roi import extract_face_roi


class ExtractFaceRoiTests(unittest.TestCase):
    def test_uses_height_for_rows_and_width_for_columns(self):
        frame = np.arange(8 * 10).reshape(8, 10)
        roi = extract_face_roi(frame, x=2, y=1, width=5, height=3)
        np.testing.assert_array_equal(roi, frame[1:4, 2:7])
        self.assertEqual(roi.shape, (3, 5))

    def test_clips_partially_out_of_frame_box(self):
        frame = np.arange(6 * 7).reshape(6, 7)
        roi = extract_face_roi(frame, x=4, y=3, width=5, height=4)
        np.testing.assert_array_equal(roi, frame[3:6, 4:7])

    def test_rejects_empty_or_invalid_boxes(self):
        frame = np.zeros((4, 5), dtype=np.uint8)
        for box in ((5, 0, 1, 1), (0, 4, 1, 1), (0, 0, 0, 2), (0, 0, 2, 0), (-1, 0, 2, 2)):
            with self.subTest(box=box):
                self.assertIsNone(extract_face_roi(frame, *box))

    def test_rejects_missing_or_non_image_input(self):
        self.assertIsNone(extract_face_roi(None, 0, 0, 1, 1))
        self.assertIsNone(extract_face_roi(np.array([1, 2, 3]), 0, 0, 1, 1))


if __name__ == "__main__":
    unittest.main()
