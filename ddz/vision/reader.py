"""Geometry and glyph recognition for the 16:9 PC table in the supplied recording."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ddz.env.types import Phase

RANKS = "3456789TJQKA2"
# Internal tokens. 'p' is a visible 不出. None always means no reliable reading.
BIDS = ("不叫", "叫地主", "不抢", "抢地主")
DOUBLES = ("不加倍", "加倍")
SIZE = (1440, 810)
Rect = tuple[int, int, int, int]


@dataclass(frozen=True)
class Reading:
    hand: str | None = None
    bottom: str | None = None
    covered: bool = False
    prompt: Phase | None = None
    clock: int | None = None
    # Seat 0 is at the bottom, 1 on the right, 2 on the left.
    actions: tuple[str | None, ...] = (None, None, None)


def _score(image: np.ndarray, template: np.ndarray) -> float:
    return float(cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED).max())


def _white(image):
    return cv2.inRange(image, (163, 163, 163), (255, 255, 255))


def _fraction(image, low, high):
    return cv2.countNonZero(cv2.inRange(image, low, high)) / (image.shape[0] * image.shape[1])


def _orange(image, x, y):
    return _fraction(image[y-26:y+26, x-26:x+26], (0, 94, 187), (150, 220, 255))


def _prompt(image, gray, buttons, covered):
    # The two auction buttons are at identical positions, with one different character.
    if covered and _orange(image, 720, 515) > .45 and _orange(image, 553, 515) > .36:
        scores = [_score(gray[490:544, 518:570], template) for template in buttons]
        if max(scores) > .53 and abs(scores[0] - scores[1]) > .08:
            return Phase(int(np.argmax(scores)))
    if not covered:
        blue = _fraction(image[489:544, 694:1050], (193, 70, 40), (255, 211, 188))
        if blue > .12:
            if _orange(image, 845, 515) > .5 and _orange(image, 460, 515) > .37:
                return Phase.DOUBLE
            if max(_orange(image, x, 515) for x in (500, 575, 636, 720)) > .42:
                return Phase.PLAY
    return None


class TableReader:
    """Normalize a desktop recording or cropped window, then read independent fields."""

    def __init__(self, region: Rect | None = None):
        atlas = cv2.imread(str(Path(__file__).with_name("glyphs.png")), cv2.IMREAD_GRAYSCALE)
        if atlas is None:
            raise RuntimeError("缺少 ddz/vision/glyphs.png")
        self.title = atlas[:22, 550:630]
        self.buttons = (atlas[80:120, :40], atlas[80:120, 40:80])
        call, no_rob, no_call = np.split(atlas[128:184, :486], 3, axis=1)
        no_double = atlas[184:240, 162:324]
        self.words = {
            "不叫": no_call[:, :108], "叫地主": call,
            "不抢": no_rob[:, :108], "抢地主": np.hstack((no_rob[:, 54:108], call[:, 54:])),
            "不加倍": no_double, "加倍": no_double[:, 54:], "p": atlas[184:240, :108],
        }
        self.ranks = {}
        self.jokers = {}
        for height, width, jwidth, jheight in ((41, 40, 28, 80), (35, 34, 18, 51), (19, 19, 9, 23)):
            self.ranks[height] = [
                cv2.resize(tile, (width, round(height * 48/41)), interpolation=cv2.INTER_AREA)
                for tile in np.split(atlas[:48, :520], 13, axis=1)
            ]
            self.jokers[height] = cv2.resize(atlas[:80, 520:548], (jwidth, jheight),
                                              interpolation=cv2.INTER_AREA)
        self.region = region
        self.located: Rect | None = None

    def _window(self, frame):
        if self.region:
            x, y, w, h = self.region
            if x < 0 or y < 0 or x+w > frame.shape[1] or y+h > frame.shape[0]:
                raise ValueError("指定的牌桌区域超出画面")
            return cv2.resize(frame[y:y+h, x:x+w], SIZE)
        # Verify the cached position on every frame. A title-bar candidate must
        # match the game title, not just the aspect ratio of the desktop.
        def verify(rect):
            x, y, w, h = rect
            if x < 0 or y < 0 or x+w > frame.shape[1] or y+h > frame.shape[0]:
                return None
            window = frame[y:y+h, x:x+w]
            strip = cv2.resize(window[:round(h*36/810), :round(w*145/1440)], (145, 36))
            if _score(cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY), self.title) > .51:
                self.located = rect
                return cv2.resize(window, SIZE) if (w, h) != SIZE else window
            return None

        if self.located:
            cached = verify(self.located)
            if cached is not None:
                return cached
            self.located = None
        h, w = frame.shape[:2]
        if abs(w / h - 16 / 9) < .01:
            whole = verify((0, 0, w, h))
            if whole is not None:
                return whole
        dark = cv2.inRange(frame, (36, 23, 15), (87, 70, 65))
        bars = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 181), np.uint8))
        for contour in cv2.findContours(bars, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, width, height = cv2.boundingRect(contour)
            if width >= 600 and .01 < height / width < .04:
                width = round(width * 1440/1436)
                candidate = verify((x-round(width/720), y-round(width/1440), width, round(width*9/16)))
                if candidate is not None:
                    return candidate
        return None

    def _rank(self, image, gray, x, y, height, lift=0):
        """Read one rank at the expected centre, allowing for rounding and raised cards."""
        x, y = round(x), round(y)
        templates = self.ranks[height]
        h, w = templates[0].shape
        pad = 2 if height == 19 else 4
        left, top = x-w//2-pad, y-h//2-pad
        patch = gray[top-lift:top+h+2*pad, left:left+w+2*pad]
        scores = [_score(patch, template) for template in templates]
        best = int(np.argmax(scores))
        confidence = scores[best]
        scores[best] = -1
        if confidence >= (.60 if height == 19 else .69) and confidence - max(scores) > .055:
            return RANKS[best]
        # Vertical lettering is narrower than a normal rank. Check colour only
        # after a shape match, so a red heart cannot be mistaken for a joker.
        joker = self.jokers[height]
        area = gray[top-lift:top+joker.shape[0]+2*pad+3, left:left+w+2*pad]
        _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(area, joker, cv2.TM_CCOEFF_NORMED))
        if score > .60 and score > confidence:
            sx, sy = left + dx, top - lift + dy
            ink = image[sy:sy+joker.shape[0], sx:sx+joker.shape[1]]
            return "D" if float(ink[:, :, 2].mean() - ink[:, :, 0].mean()) > 24 else "X"
        return None

    def _row(self, image, gray, x, y, step, n, height, lift=0):
        result = []
        for i in range(n):
            rank = self._rank(image, gray, x + step * i, y, height, lift)
            if not rank:
                return None  # never shorten a combination because one card was missed
            result.append(rank)
        return "".join(result)

    def _hand(self, image, gray):
        # The client centres the row, including the full width of its last card.
        white = _white(image[607:714, 188:1250])
        mask = ((white > 0).mean(axis=0) > .31).astype(np.uint8)[None, :]
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))
        runs = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not runs:
            return None
        x, _, width, _ = max(map(cv2.boundingRect, runs), key=lambda rect: rect[2])
        right = 188 + x + width - 1
        n = 17 + round((right - 1148) / 23.075)
        start = 313 + (17-n) * 46.15 / 2
        if not 1 <= n <= 20 or abs(start - 25 + right - 1436) > 7:
            return None
        return self._row(image, gray, start, 623, 46.15, n, 41, lift=20)

    def _play(self, image, gray, seat):
        # Width = one full card + the exposed edges of all other cards.
        top = 433 if seat == 0 else 329
        band = _white(image[top:top+108, 339:1103])
        mask = ((band > 0).mean(axis=0) > .39).astype(np.uint8)[None, :]
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 23), np.uint8))
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            a, _, width, _ = cv2.boundingRect(contour)
            x = a + 339
            offset = (x + width/2 - 718, x + width - 1103, x - 339)[seat]
            if abs(offset) > 6:
                continue
            step = 34 if seat == 0 else 35.7
            n = 1 + round((width - 82) / step)
            if 1 <= n <= 20 and abs(width - 82 - (n-1)*step) < 9:
                return self._row(image, gray, x+17, top+27, step, n, 35)
        return None

    def _word(self, gray, seat):
        cx, cy = ((720, 510), (1014, 396), (427, 396))[seat]
        area = cv2.threshold(gray[cy-35:cy+35, cx-120:cx+120], 211, 255, cv2.THRESH_BINARY)[1]
        if cv2.countNonZero(area) < 780:
            return None
        scores = {}
        for word, template in self.words.items():
            half = template.shape[1] // 2 + 8
            centre = 120 + (0, -1, 1)[seat] * (template.shape[1] // 2 - 54)
            scores[word] = _score(area[:, centre-half:centre+half], template)
        # On the right both labels end at the same x. Check 不 independently
        # because the shared suffix alone can match the three-character mask.
        if seat == 1 and max(scores["不加倍"], scores["加倍"]) > .68:
            negative = _score(area[:, 4:74], self.words["不加倍"][:, :54])
            if negative > .62:
                return "不加倍"
            if negative > .36:
                return None
            scores["不加倍"] = 0
        best = max(scores, key=scores.get)
        return best if scores[best] > .68 else None

    def read(self, frame: np.ndarray) -> Reading | None:
        image = self._window(frame)
        if image is None:
            return None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        back = image[67:102, 686:754]
        covered = _fraction(back, (100, 65, 20), (255, 175, 140)) > .70
        bottom = None
        if not covered and cv2.countNonZero(_white(back)) > 1200:
            bottom = self._row(image, gray, 694, 77, 21.3, 3, 19)
        prompt = _prompt(image, gray, self.buttons, covered)
        actions = []
        for seat in range(3):
            action = None if covered else self._play(image, gray, seat)
            actions.append(action or self._word(gray, seat))
        clock = None
        if prompt is not None:
            clock = 0
        else:
            for seat, x in ((1, 1017), (2, 425)):
                if not actions[seat] and _orange(image, x, 384) > .38:
                    clock = seat
                    break
        return Reading(self._hand(image, gray), bottom, covered, prompt, clock, tuple(actions))
