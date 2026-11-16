"""Day 8-10: the live home finder, with dots on the screen instead of a laser.

    python -m laser_eye.live                      # type requests
    python -m laser_eye.live --voice              # press v + Enter, then speak
    python -m laser_eye.live --finder moondream   # use the cloud finder instead
    python -m laser_eye.live --files data/photos/*.jpg   # test without the phone

Try: "where are my car keys", "show me every bottle cap", "how many bottles".
"""

from __future__ import annotations

import argparse
import threading
import time

import cv2

from . import draw, safety, voice
from .camera import FileCamera, PhoneCamera
from .commands import parse
from .config import SETTINGS
from .finders import make_finder
from .finders.yoloe import YoloeFinder
from .memory import Memory


class HomeFinder:
    def __init__(self, camera, finder_name: str, grid: int, use_safety: bool = True):
        self.camera = camera
        self.grid = grid
        self.lock = threading.Lock()  # the models are not thread-safe
        self.guard = YoloeFinder(SETTINGS.yoloe_weights) if use_safety or finder_name == "yoloe" else None
        self.finder = self.guard if finder_name == "yoloe" else make_finder(finder_name)
        self.use_safety = use_safety
        SETTINGS.data_dir.mkdir(parents=True, exist_ok=True)
        self.memory = Memory(SETTINGS.data_dir / "memory.sqlite")

    # ---- memory loop -------------------------------------------------
    def scan_once(self) -> None:
        frame = self.camera.photo()
        with self.lock:
            found = self.finder.find(frame, list(SETTINGS.watchlist), grid=self.grid)
        path = SETTINGS.data_dir / f"scan_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(str(path), draw.fit(frame, 1600))
        for label, pts in found.items():
            if pts:
                self.memory.log(label, pts, str(path))

    def memory_loop(self, every_min: float) -> None:
        while True:
            try:
                self.scan_once()
            except Exception as e:
                print(f"  (memory scan skipped: {e})")
            time.sleep(every_min * 60)

    # ---- one request ---------------------------------------------------
    def _memory_answer(self, target: str):
        hits = self.memory.last_seen(target)
        if not hits:
            last_word = target.split()[-1]
            for label in SETTINGS.watchlist:
                if last_word in label.split():
                    hits = self.memory.last_seen(label)
                    if hits:
                        break
        return hits

    def handle(self, sentence: str):
        cmd = parse(sentence)
        if cmd.action == "unknown" or not cmd.target:
            voice.say("Sorry, try: where are my keys, or show me every bottle cap.")
            return None
        frame = self.camera.photo()
        with self.lock:
            found = self.finder.find(frame, [cmd.target], grid=self.grid).get(cmd.target, [])
            people = self.guard.boxes(frame, ["person"]).get("person", []) if (self.use_safety and self.guard) else []

        if found and not cmd.every:
            top = max(p[2] for p in found)
            found = sorted((p for p in found if p[2] >= 0.6 * top), key=lambda p: -p[2])[:3]
        allowed, blocked = safety.split_allowed(found, safety.head_zones(people))

        shown = frame.copy()
        if allowed:
            draw.dots(shown, allowed, draw.GREEN, cmd.target)
            n = len(allowed)
            msg = f"{n} {cmd.target}" if (cmd.every or cmd.action == "count") else f"Here: {cmd.target}"
        elif blocked:
            msg = f"Found {cmd.target}, but it is too close to someone's head to mark"
        else:
            hits = self._memory_answer(cmd.target)
            if hits:
                draw.dots(shown, [(h.x, h.y, h.score) for h in hits], draw.AMBER, "last seen")
                msg = f"Not visible now. Last seen at {hits[0].when()}"
            else:
                msg = f"I can't see {cmd.target}"
        if blocked:
            draw.crosses(shown, blocked)
            if allowed:
                msg += f" ({len(blocked)} near a head, not marked)"
        draw.banner(shown, msg)
        voice.say(msg)
        cv2.imwrite(str(SETTINGS.data_dir / "last_answer.jpg"), shown)
        return shown


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--finder", default="yoloe", choices=["yoloe", "moondream"])
    ap.add_argument("--grid", type=int, default=2, help="tiles per side; 2 helps small things from the ceiling")
    ap.add_argument("--voice", action="store_true")
    ap.add_argument("--memory-every", type=float, default=5.0, help="minutes between memory scans (0 = off)")
    ap.add_argument("--no-safety", action="store_true")
    ap.add_argument("--files", nargs="*", help="test with image files instead of the phone")
    args = ap.parse_args()

    camera = FileCamera(args.files) if args.files else PhoneCamera(SETTINGS.camera_url)
    box = HomeFinder(camera, args.finder, args.grid, use_safety=not args.no_safety)
    if args.memory_every > 0:
        threading.Thread(target=box.memory_loop, args=(args.memory_every,), daemon=True).start()

    print("Laser Eye Phase 0. Type a request" + (", or v to speak" if args.voice else "") + ". q quits.")
    while True:
        text = input("> ").strip()
        if text.lower() == "q":
            break
        if args.voice and text.lower() == "v":
            print("  listening for 4 seconds...")
            text = voice.listen(4.0)
            print(f"  heard: {text!r}")
        if not text:
            continue
        t0 = time.perf_counter()
        shown = box.handle(text)
        print(f"  answered in {time.perf_counter() - t0:.1f} s")
        if shown is not None:
            try:
                cv2.imshow("Laser Eye", draw.fit(shown))
                cv2.waitKey(1500)
            except cv2.error:
                print(f"  (no screen; answer saved to {SETTINGS.data_dir / 'last_answer.jpg'})")


if __name__ == "__main__":
    main()
