"""Rebuild the grayscale glyph atlas from the original 1920×1080 Dec 26 recording."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def build(path: str) -> np.ndarray:
    source = cv2.VideoCapture(path)
    atlas = np.zeros((320, 640), np.uint8)

    def sample(second):
        source.set(cv2.CAP_PROP_POS_FRAMES, round(second * 30))
        ok, frame = source.read()
        if not ok or frame.shape[:2] != (1080, 1920):
            raise ValueError("需要原始 1920×1080 30fps 录屏")
        # Only the window title, bottom and lower table are used. Omit the
        # rest of the upper UI even from grayscale conversion.
        window = frame[148:958, 84:1524]
        gray = np.zeros(window.shape[:2], np.uint8)
        for y, x in [(slice(5, 27), slice(39, 127)), (slice(300, 760), slice(None))]:
            gray[y, x] = cv2.cvtColor(window[y, x], cv2.COLOR_BGR2GRAY)
        return gray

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
    # Avatar badges, centred at (293,413) and (1147,413). Many values only
    # appear for one or two frames during dealing. Keep the whole number so
    # that a partly occluded tens digit cannot be read as a single digit.
    frames = [150, 159, 160, 162, 473, 165, 176, 182, 184, 185, 186,
              1470, 192, 205, 206, 1020, 1260, 300, 930, None, 750]
    badges = atlas[256:278, :616]
    for n, index in enumerate(frames):
        if index is None:
            continue
        cx = 1147 if n in (16, 18, 20) else 293
        badges[:, 28*n:28*n+28] = sample(index/30)[402:424, cx-14:cx+14]
    # 19 is absent. Reuse the tens part of 18 and shift the single 9 right.
    badges[:, 532:545] = badges[:, 504:517]
    badges[:, 545:560] = badges[:, 259:274]
    badges[:, 588:616] = sample(91)[402:424, 1133:1161]  # red last-card badge
    # Only local action buttons. No countdown skins or digits.
    for i, (t, x) in enumerate(((31, 500), (47, 772), (24, 981))):
        atlas[280:320, i*104:(i+1)*104] = sample(t)[495:535, x-52:x+52]
    source.release()
    return atlas


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video')
    args = parser.parse_args()
    dest = Path(__file__).resolve().parents[1] / 'ddz/vision/glyphs.png'
    dest.write_bytes(cv2.imencode(".png", build(args.video))[1].tobytes())
