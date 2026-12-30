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
    hand_counts: tuple[int | None, ...] = (None, None, None)
    strong_play: tuple[bool, ...] = (False, False, False)

    def count(self, seat):
        if seat == 0 and self.hand is not None:
            return len(self.hand)
        return self.hand_counts[seat]

    @property
    def turn(self):
        # A local button identifies seat 0 even with no countdown signal.
        # Other producers may supply a trusted turn explicitly.
        return 0 if self.prompt is not None else self.clock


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
    if covered and _orange(image, 553, 515) > .36:
        scores = [_score(gray[490:544, 518:570], template) for template in buttons[:2]]
        if max(scores) > .53 and abs(scores[0] - scores[1]) > .08:
            return Phase(int(np.argmax(scores)))
    if not covered:
        blue = _fraction(image[489:544, 694:1050], (193, 70, 40), (255, 211, 188))
        if blue > .12:
            if _score(gray[488:542, 915:1047], buttons[4]) > .64:
                return Phase.DOUBLE
            if (_score(gray[488:542, 420:668], buttons[2]) > .64
                    or _score(gray[488:542, 706:838], buttons[3]) > .64):
                return Phase.PLAY
    return None


class TableReader:
    """Normalize a desktop recording or cropped window, then read independent fields."""

    def __init__(self, region: Rect | None = None):
        data = Path(__file__).with_name("glyphs.png").read_bytes()
        atlas = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if atlas is None or atlas.shape != (320, 640):
            raise RuntimeError("缺少 ddz/vision/glyphs.png")
        self.badges = np.split(atlas[256:278, :616], 22, axis=1)
        self.title = atlas[:22, 550:630]
        self.buttons = (atlas[80:120, :40], atlas[80:120, 40:80],
                        *np.split(atlas[280:320, :312], 3, axis=1))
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

    def _count(self, gray, cx):
        # Exactly the small badge beside the avatar, never the top UI.
        patch = gray[400:426, cx-16:cx+16]
        if int(patch.max()) - int(patch.min()) < 45:
            return None
        scores = [_score(patch, tile) for tile in self.badges]
        # The red warning badge pulses. Check the smaller numeral separately
        # when the outline is lit up, but require both parts of that skin.
        red = scores.pop()
        if red > .48:
            red = max(red, _score(patch, self.badges[-1][3:19, 7:20]))
        scores[1] = max(scores[1], red)
        order = np.argsort(scores)[::-1]
        best, second = int(order[0]), int(order[1])
        score = scores[best]
        if score <= .75:
            return None
        if score - scores[second] > .055:
            return best
        # Rescaled windows soften two-digit badges whose shared border and
        # tens digit '1' dilute full-tile NCC. Re-check on the aligned digits.
        _, _, _, (dx, dy) = cv2.minMaxLoc(
            cv2.matchTemplate(patch, self.badges[best], cv2.TM_CCOEFF_NORMED)
        )
        if 10 <= best <= 19 and 10 <= second <= 19:
            roi = patch[dy+3:dy+19, dx+13:dx+26]
            sub = sorted(((_score(roi, self.badges[n][3:19, 13:26]), n)
                          for n in range(10, 20)), reverse=True)
            return sub[0][1] if sub[0][1] == best and sub[0][0] > .78 and sub[0][0] - sub[1][0] > .08 else None
        roi = patch[dy+3:dy+19, dx+4:dx+24]
        sub = sorted(((_score(roi, self.badges[n][3:19, 4:24]), n)
                      for n in range(21)), reverse=True)
        return sub[0][1] if sub[0][1] == best and sub[0][0] > .80 and sub[0][0] - sub[1][0] > .08 else None

    def _rank(self, image, gray, x, y, height, lift=0, strong=None):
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
            if strong is not None:
                strong.append(confidence >= .84 and confidence - max(scores) >= .11)
            return RANKS[best]
        # Vertical lettering is narrower than a normal rank. Check colour only
        # after a shape match, so a red heart cannot be mistaken for a joker.
        joker = self.jokers[height]
        area = gray[top-lift:top+joker.shape[0]+2*pad+3, left:left+w+2*pad]
        _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(area, joker, cv2.TM_CCOEFF_NORMED))
        if score > .60 and score > confidence:
            if strong is not None:
                strong.append(score >= .80 and score - confidence >= .12)
            sx, sy = left + dx, top - lift + dy
            ink = image[sy:sy+joker.shape[0], sx:sx+joker.shape[1]]
            return "D" if float(ink[:, :, 2].mean() - ink[:, :, 0].mean()) > 24 else "X"
        return None

    def _row(self, image, gray, x, y, step, n, height, lift=0, strong=None):
        result = []
        for i in range(n):
            rank = self._rank(image, gray, x + step * i, y, height, lift, strong)
            if not rank:
                return None  # never shorten a combination because one card was missed
            result.append(rank)
        return "".join(result)

    def _hand(self, image, gray):
        # Width = one full card (122 px) + exposed edges (46.15 px each).
        # Landlord's 20-card row shifts slightly right to clear the left avatar,
        # so derive count from width and rank centres from the measured left edge.
        white = _white(image[607:714, 150:1300])
        mask = ((white > 0).mean(axis=0) > .31).astype(np.uint8)[None, :]
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))
        runs = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not runs:
            return None
        x, _, width, _ = max(map(cv2.boundingRect, runs), key=lambda rect: rect[2])
        left = 150 + x
        n = 1 + round((width - 122) / 46.15)
        if not 1 <= n <= 20 or abs(width - (122 + (n - 1) * 46.15)) > 9:
            return None
        if not 695 <= left + width / 2 <= 765:
            return None
        return self._row(image, gray, left + 25.5, 623, 46.15, n, 41, lift=20)

    def _play(self, image, gray, seat, strong=None):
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
                return self._row(image, gray, x+17, top+27, step, n, 35, strong=strong)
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
        gray = np.empty(SIZE[::-1], np.uint8)
        gray[300:] = cv2.cvtColor(image[300:], cv2.COLOR_BGR2GRAY)
        back = image[67:102, 686:754]
        covered = _fraction(back, (100, 65, 20), (255, 175, 140)) > .70
        bottom = None
        if not covered and cv2.countNonZero(_white(back)) > 1200:
            gray[55:110, 670:770] = cv2.cvtColor(image[55:110, 670:770], cv2.COLOR_BGR2GRAY)
            bottom = self._row(image, gray, 694, 77, 21.3, 3, 19)
        prompt = _prompt(image, gray, self.buttons, covered)
        actions, strong = [], []
        for seat in range(3):
            matches = []
            action = None if covered else self._play(image, gray, seat, matches)
            strong.append(bool(action and matches and all(matches)))
            actions.append(action or self._word(gray, seat))
        hand = self._hand(image, gray)
        counts = (len(hand) if hand else None, self._count(gray, 1147), self._count(gray, 293))
        return Reading(hand, bottom, covered, prompt, None, tuple(actions), counts, tuple(strong))
