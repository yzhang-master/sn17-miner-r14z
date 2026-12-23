from __future__ import annotations

import base64
import io
import json
import math
import re
from collections import Counter
from functools import lru_cache
from typing import Any

from PIL import Image

from .budget import CREDIT_LIMIT, PRICING, RESERVE_OUTPUT, call_credits

LINE = CREDIT_LIMIT - CREDIT_LIMIT // 60
VIEW_TOKENS = 1230
EARLIEST = 3
WHOLE_UNTIL = 8
GROWTH = 900
PLANNED, ADDED = 1.05, 1.25
NEAR = 0.85
PLAN = 0.9
GATE_OUT = 240
RENDERS = 24

_PIECES = re.compile(r"[^\r\nA-Za-z0-9]?[A-Z]*[a-z]+(?:'(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL]))?"
                     r"|[^\r\nA-Za-z0-9]?[A-Z]+[a-z]*(?:'(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL]))?"
                     r"|[0-9]{1,3}| ?[^\sA-Za-z0-9]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+", re.ASCII)


@lru_cache(maxsize=64)
def text_tokens(text: str) -> int:
    words = letters = digits = spaces = signs = more = 0
    for piece, count in Counter(_PIECES.findall(text)).items():
        size, last = len(piece), piece[-1]
        if piece[0] in "0123456789":
            digits += count
        elif last.isascii() and last.isalpha():
            words += count
            letters += count * max(0, size - 3)
        elif piece.isspace():
            spaces += count
        else:
            signs += count
            more += count * max(0, size - 2)
    others = 0 if text.isascii() else sum(ord(sign) > 127 for sign in text)
    return math.ceil(1.02 * (1.115 * words + 0.113 * letters + 1.502 * digits + 0.704 * spaces + 0.692 * signs + 0.427 * more) + 1.5 * others) + 4


def picture_tokens(url: str) -> int:
    data = url.partition(",")[2]
    if not data:
        return VIEW_TOKENS
    width, height = Image.open(io.BytesIO(base64.b64decode(data))).size
    return 6 * math.ceil(width / 32) * math.ceil(height / 32) // 5 + 2


def input_tokens(call: Any) -> int:
    total = 6 + text_tokens(call.instructions) + (len(json.dumps(call.text)) // 3 if call.text else 0)
    for item in call.content:
        total += picture_tokens(item["image_url"]) if item["type"] == "input_image" else text_tokens(item["text"])
    return total


def edit_output(size: int, before: tuple[int, ...] = ()) -> int:
    return round(3200 + 0.27 * size + 0.28 * before[-1]) if before else round(4900 + 0.45 * size)


def light_output(size: int) -> int:
    return round(300 + 0.21 * size)


class Planner:

    stretch = 1.0
    mark = last_round = 0.0
    edits_made = 0
    edits_before: tuple[int, ...] = ()

    def tokens(self, call: Any) -> int:
        key = (len(call.instructions), *(len(item.get("text") or item.get("image_url") or "") for item in call.content))
        if getattr(call, "counted", (None, 0))[0] != key:
            call.counted = (key, input_tokens(call))
        return math.ceil(call.counted[1] * self.stretch)

    def worst(self, call: Any, output: int = 0) -> float:
        if not output:
            output = (min(call.reserve_output, call.max_output_tokens) if call.reserve_output
                      else RESERVE_OUTPUT.get((call.model, call.max_output_tokens), call.max_output_tokens))
        return call_credits(call.model, self.tokens(call), output)

    def note_use(self, call: Any, usage: Any) -> None:
        from . import pipeline as p
        used, _ = getattr(usage, "input_tokens", 0) or 0, self.tokens(call)
        if used > call.counted[1]:
            with self.budget._lock:
                self.stretch = max(self.stretch, 1.02 * used / call.counted[1])
        if call.model == p.LATE:
            self.edits_made += 1
            if call.effort == "high":
                self.edits_before = (*self.edits_before, int(getattr(usage, "output_tokens", 0) or 0))

    def held_back(self) -> float:
        return self.end_reserve + self.readings_held()

    def questions(self, output: int) -> float:
        from . import pipeline as p
        return sum(self.worst(self.ask_call(0, b"", b"", angle, p.LATE_ASK), output) for angle in p.GATE_ANGLES)

    def edit_cap(self, call: Any) -> int:
        from . import pipeline as p
        rate = PRICING["models"][call.model]
        left = (LINE - self.budget.credits - self.held_back() - self.questions(p.LATE_ASK)
                - self.tokens(call) * rate["input_credits_per_token"])
        return max(1, int(left // rate["output_credits_per_token"]))

    def probe(self, index: int, step: Any, module: Any, model: str, effort: str) -> Any:
        from . import pipeline as p
        insets = getattr(self, "insets_for", None)
        call = self.rewrite_call(p.REWRITE_BASE * (index + 1), model, effort, module, "",
                                 (self.gate_notes if "gate" in step.info else "") + step.nudge, True)
        if hasattr(self, "insets_for"):
            self.insets_for = insets
        return call

    def first_edit(self) -> int:
        from . import pipeline as p
        return next(i for i, step in enumerate(self.plan.steps) if step.rewrites and step.rewrites[0][0] == p.LATE)

    def edit_step(self) -> Any:
        return self.plan.steps[min(self.first_edit() + self.edits_made, len(self.plan.steps) - 1)]

    def edits(self, room: float, fixed: float, size: int) -> tuple[int, int]:
        from . import pipeline as p
        rate = PRICING["models"][p.LATE]
        high = light = 0
        before: tuple[int, ...] = ()
        while len(before) < 5 and not light:
            usual = edit_output(size, before)
            if room < fixed + (PLAN if before else 1) * usual * rate["output_credits_per_token"]:
                usual = light_output(size)
                if len(before) != 1 or room < fixed + usual * rate["output_credits_per_token"]:
                    break
                light = 1
            else:
                high += 1
            room -= fixed + usual * rate["output_credits_per_token"]
            before = (*before, usual)
            size += GROWTH
            fixed += GROWTH * rate["input_credits_per_token"]
        return high, light

    def choose(self, index: int, module: Any) -> str:
        from . import patch
        from . import pipeline as p
        self.last_round, self.mark = self.budget.credits - self.mark, self.budget.credits
        if index < EARLIEST:
            return "plan"
        first = self.first_edit()
        rate = PRICING["models"][p.LATE]["input_credits_per_token"]
        size = text_tokens(patch.numbered(module.raw))
        fixed = self.tokens(self.probe(index, self.edit_step(), module, p.LATE, "high")) * rate + self.questions(GATE_OUT)
        room = LINE - self.budget.credits - self.held_back()
        now = self.edits(room, fixed, size)
        if sum(now) < 2:
            return "plan" if index < first else "old"
        later = self.edits(room - (PLANNED if index < first else ADDED) * self.last_round, fixed + GROWTH * rate, size + GROWTH)
        if index < first:
            return "whole" if later >= min(now, (2, 0)) else "edit"
        spare = index < WHOLE_UNTIL and not hasattr(p, "LAST_CALL") and not self.renderer.over(p.CHAIN_ROOM + RENDERS)
        return "whole" if spare and later >= now else "edit"

    def next_edit(self, index: int, step: Any, module: Any) -> tuple[tuple[str, str], ...]:
        from . import patch
        from . import pipeline as p
        size = text_tokens(patch.numbered(module.raw))
        cap = self.probe(index, step, module, p.LATE, "high").max_output_tokens
        if cap >= NEAR * edit_output(size, self.edits_before):
            return ((p.LATE, "high"),)
        if self.edits_made == 1 and cap >= light_output(size):
            return ((p.LATE, "medium"),)
        if not hasattr(p, "LAST_CALL") or self.last_used >= p.LAST_TIMES or not self.edits_made:
            return ()
        self.last = True
        if self.probe(index, step, module, *p.LAST_CALL).max_output_tokens < p.LAST_NEED:
            self.last = False
            return ()
        self.last_used += 1
        return (p.LAST_CALL,)
