"""Turn a sentence into a command.

Phase 0 uses simple patterns, which cover the home-finder sentences reliably and
cost nothing. A small language model replaces this in a later phase, when the
sentences get more varied ("the one closest to the door").
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Command:
    action: str  # "find" | "count" | "unknown"
    target: str = ""
    every: bool = False  # "show me every cap" -> mark all, not just the best one


_FILLER = r"(?:my|the|a|an|all|all the|every|each|any|some|of the|of my)\s+"

_PATTERNS = [
    (r"^how many\s+(?P<t>.+?)(?:\s+are there| do i have| are in.*| in .*)?$", "count", True),
    (r"^count\s+(?:the\s+|my\s+|all\s+(?:the\s+)?)?(?P<t>.+)$", "count", True),
    (r"^(?:show me|mark|point (?:at|to)|highlight)\s+(?:all|every|each)\s+(?:the\s+|of the\s+)?(?P<t>.+)$", "find", True),
    (r"^where(?:'s| is| are)\s+(?:" + _FILLER + r")?(?P<t>.+)$", "find", False),
    (r"^(?:find|locate|show me|point (?:at|to)|mark|highlight)\s+(?:" + _FILLER + r")?(?P<t>.+)$", "find", False),
    (r"^(?:i (?:can't|cannot|can not) find|i lost)\s+(?:" + _FILLER + r")?(?P<t>.+)$", "find", False),
]


def _clean(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"^(?:hey|ok|okay)?\s*(?:laser eye|box)[,\s]*", "", text)
    text = re.sub(r"^(?:please|can you|could you)\s+", "", text)
    text = re.sub(r"[?.!]+$", "", text)
    text = re.sub(r"\s+(?:please|in this room|in the room|here)$", "", text)
    return re.sub(r"\s+", " ", text).strip()


def parse(sentence: str) -> Command:
    text = _clean(sentence)
    for pattern, action, every in _PATTERNS:
        m = re.match(pattern, text)
        if m:
            target = m.group("t").strip()
            target = re.sub(r"^(?:" + _FILLER + r")", "", target).strip()
            return Command(action=action, target=target, every=every)
    return Command(action="unknown")
