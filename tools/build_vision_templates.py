"""Rebuild the grayscale glyph atlas from the original 1920×1080 Dec 26 recording."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def build(path: str) -> np.ndarray:
    source = cv2.VideoCapture(path)
    atlas = np.zeros((256, 640), np.uint8)

    def sample(second):
        source.set(cv2.CAP_PROP_POS_FRAMES, round(second * 30))
        ok, frame = source.read()
        if not ok or frame.shape[:2] != (1080, 1920):
            raise ValueError("需要原始 1920×1080 30fps 录屏")
        return cv2.cvtColor(frame[148:958, 84:1524], cv2.COLOR_BGR2GRAY)

    # One example per rank. 5 and 8 occur only in the played cards.
    for t, points in [(10, {'4': 913, 'T': 728, 'J': 590}),
                      (22, {'3': 913, '6': 774, '7': 682, '9': 590,
                            'Q': 544, 'K': 451, 'A': 405, '2': 313}),
                      (47, {'8': 356}), (59, {'5': 932})]:
        gray = sample(t)
        for rank, x in points.items():
            i = '3456789TJQKA2'.index(rank)
            y, w, h = (623, 40, 48) if t <= 22 else (356, 34, 41)
            tile = gray[y-h//2:y-h//2+h, x-w//2:x+w//2]
            atlas[:48, i*40:i*40+40] = cv2.resize(tile, (40, 48))
    # Vertical JOKER lettering. The ink colour distinguishes the two jokers.
    gray = sample(10)
    atlas[:80, 520:548] = gray[600:680, 345:373]
    atlas[:22, 550:638] = gray[5:27, 39:127]  # window title
    atlas[80:120, :40] = gray[497:537, 524:564]  # 叫
    atlas[80:120, 40:80] = sample(22)[497:537, 524:564]  # 抢

    # Text occupies 54 px per character. Retain the high-contrast glyphs only.
    # 叫地主, 不抢, 不叫, 不出, 不加倍. Positive results reuse these glyphs.
    for i, (t, x, y, length) in enumerate([(22, 987, 396, 3), (22, 427, 396, 2),
                                           (12, 720, 510, 2), (49, 720, 510, 2),
                                           (25, 987, 396, 3)]):
        width = length * 54
        left = x - width // 2
        gray = sample(t)[y-28:y+28, left:left+width]
        j = (i % 3) * 162
        k = 128 + (i // 3) * 56
        atlas[k:k+56, j:j+width] = cv2.threshold(gray, 211, 255, cv2.THRESH_BINARY)[1]
    source.release()
    return atlas


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video')
    args = parser.parse_args()
    dest = Path(__file__).resolve().parents[1] / 'ddz/vision/glyphs.png'
    if not cv2.imwrite(str(dest), build(args.video)):
        raise OSError(dest)
