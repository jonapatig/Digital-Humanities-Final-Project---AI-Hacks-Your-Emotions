from eyetrax import GazeEstimator, run_9_point_calibration
import cv2
import pygame
from google import genai
from google.genai import types
import os
import math
import time
from pathlib import Path

os.environ["GEMINI_API_KEY"] = '' # <-- Add your own gemini API key here (I don't want to upload mine to GitHub :))

BASE_DIR = Path(__file__).resolve().parent
INSTRUCTION_FILE = BASE_DIR / "instructions.txt"
STORIES_FILE = BASE_DIR / "stories"

# Set to "eyes" to use eyetrax gaze tracking, or "finger" to use mediapipe fingertip tracking.
CONTROL_MODE = "finger"

VALID_EMOTIONS = {"happy", "sad", "energy", "melancholy", "tension", "mystery"}


class AIModel:
    def __init__(self):
        self.instructions = self._read_text_file(INSTRUCTION_FILE)

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY is not set. Please set it in your environment."
            )

        self.client = genai.Client(api_key=api_key)

    @staticmethod
    def _read_text_file(path: Path) -> str:
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")
        return path.read_text(encoding="utf-8").strip()

    def generate_reply(self, prompt: str) -> str:
        response = self.client.models.generate_content(
            model="gemini-3.1-flash-lite-preview",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=self.instructions
            ),
        )
        return response.text.strip()


def setup_model():
    estimator = GazeEstimator()
    run_9_point_calibration(estimator)
    estimator.save_model("gaze_model.pkl")


class FingerTracker:
    """Tracks the tip of the index finger using MediaPipe Tasks HandLandmarker."""

    MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/latest/hand_landmarker.task"
    )
    MODEL_PATH = BASE_DIR / "hand_landmarker.task"

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        if not self.MODEL_PATH.exists():
            import urllib.request
            print(f"Downloading hand landmarker model to {self.MODEL_PATH}...")
            urllib.request.urlretrieve(self.MODEL_URL, self.MODEL_PATH)

        self._mp = mp
        self._start_ms = int(time.time() * 1000)
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.MODEL_PATH)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def get_pointer(self, frame, screen_size):
        """Return (x, y) in screen coordinates, or None if no hand detected."""
        rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(time.time() * 1000) - self._start_ms
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.hand_landmarks:
            return None
        tip = result.hand_landmarks[0][8]  # index fingertip
        sw, sh = screen_size
        return int(tip.x * sw), int(tip.y * sh)


class AudioHandler():
    def __init__(self):
        pygame.mixer.init()

        self.happy = pygame.mixer.Sound("drones/Cmaj.wav")
        self.sad = pygame.mixer.Sound("drones/Cm.wav")
        self.energetic = pygame.mixer.Sound("drones/Cmaj7.wav")
        self.melancholic = pygame.mixer.Sound("drones/Cm9.wav")
        self.tense = pygame.mixer.Sound("drones/C+.wav")
        self.mysterious = pygame.mixer.Sound("drones/Cm maj7.wav")

        pygame.mixer.set_num_channels(6)

        pygame.mixer.find_channel().play(self.happy, loops=-1)
        pygame.mixer.find_channel().play(self.sad, loops=-1)
        pygame.mixer.find_channel().play(self.energetic, loops=-1)
        pygame.mixer.find_channel().play(self.melancholic, loops=-1)
        pygame.mixer.find_channel().play(self.tense, loops=-1)
        pygame.mixer.find_channel().play(self.mysterious, loops=-1)

        self.volume_1 = 0.0
        self.volume_2 = 0.0
        self.volume_3 = 0.0
        self.volume_4 = 0.0
        self.volume_5 = 0.0
        self.volume_6 = 0.0

        self.happy.set_volume(0.0)
        self.sad.set_volume(0.0)
        self.energetic.set_volume(0.0)
        self.melancholic.set_volume(0.0)
        self.tense.set_volume(0.0)
        self.mysterious.set_volume(0.0)

    def update_volumes(self, active_emotion):
        sounds = {
            "happy":      self.happy,
            "sad":        self.sad,
            "energy":     self.energetic,
            "melancholy": self.melancholic,
            "tension":    self.tense,
            "mystery":    self.mysterious,
        }
        for name, sound in sounds.items():
            vol = sound.get_volume()
            if name == active_emotion:
                vol = min(1.0, vol + 0.01)
            else:
                vol = max(0.0, vol - 0.01)
            sound.set_volume(vol)


class StoryManager:
    GAZE_WINDOW = 3.0   # seconds of gaze history to average
    SECTION_SPACING = 120   # vertical gap between consecutive sections in a column
    SCREEN_MARGIN = 60     # empty space around the whole grid
    TOP_MARGIN = 110       # extra breathing room at the top of each column
    TEXT_COLOR = (190, 190, 195)
    ACTIVE_TEXT_COLOR = (255, 255, 255)
    TRAIL_COLOR = (110, 110, 130)
    DIVIDER_COLOR = (110, 110, 120)

    def __init__(self, screen, ai_model):
        self.screen = screen
        self.ai_model = ai_model
        self.stories = self._parse_stories()
        self.current_idx = 0
        self.section_rects = []
        self.section_emotions = []
        self.gaze_history = []   # list of (timestamp, x, y)
        self.active_section = -1
        self.font = pygame.font.SysFont("Arial", 20)
        self._load_story(0)

    def _parse_stories(self):
        raw = STORIES_FILE.read_text(encoding="utf-8")
        stories = []
        for chunk in raw.split("~"):
            sections = [s.strip() for s in chunk.split("|") if s.strip()]
            if sections:
                stories.append(sections)
        return stories

    def _classify_sections(self, sections):
        """Classify every section in a single AI call; returns list of emotion strings."""
        loading_font = pygame.font.SysFont("Arial", 32)
        sw, sh = self.screen.get_size()
        self.screen.fill((10, 10, 15))
        label = f"Classifying {len(sections)} sections..."
        surf = loading_font.render(label, True, (180, 180, 200))
        self.screen.blit(surf, (sw // 2 - surf.get_width() // 2, sh // 2 - surf.get_height() // 2))
        pygame.display.flip()
        pygame.event.pump()

        # Build numbered prompt; collapse internal newlines so each section is one line.
        prompt_lines = []
        for i, sec in enumerate(sections, start=1):
            flat = " ".join(sec.split())
            prompt_lines.append(f"{i}::{flat}")
        prompt = "\n".join(prompt_lines)

        reply = self.ai_model.generate_reply(prompt)

        # Parse "N:emotion" per line into an index-keyed dict.
        parsed = {}
        for line in reply.splitlines():
            line = line.strip().lower()
            if not line or ":" not in line:
                continue
            num_part, _, emo_part = line.partition(":")
            num_part = num_part.strip()
            emo_part = emo_part.strip()
            if not num_part.isdigit():
                continue
            parsed[int(num_part)] = emo_part if emo_part in VALID_EMOTIONS else "mystery"

        return [parsed.get(i, "mystery") for i in range(1, len(sections) + 1)]

    def _wrap_lines(self, text, max_width):
        """Return list of wrapped lines for this text at the given width."""
        font = self.font
        lines = []
        for para in text.replace("\r", "").split("\n"):
            if not para.strip():
                lines.append("")
                continue
            current = []
            for word in para.split():
                test = " ".join(current + [word])
                if font.size(test)[0] <= max_width:
                    current.append(word)
                else:
                    if current:
                        lines.append(" ".join(current))
                    current = [word]
            if current:
                lines.append(" ".join(current))
        return lines

    def _layout_rects(self, sections):
        """Two columns read top-to-bottom; each rect sized to its wrapped text."""
        sw, sh = self.screen.get_size()
        n = len(sections)
        p = self.SECTION_SPACING
        m = self.SCREEN_MARGIN
        top = self.TOP_MARGIN
        gutter = 40  # space on either side of the center divider

        col_w = (sw - 2 * m - gutter * 2) // 2
        line_h = self.font.get_linesize()

        # Compute the height each section needs once wrapped to column width.
        heights = [max(line_h, len(self._wrap_lines(s, col_w)) * line_h) for s in sections]

        # Split sections across two columns so cumulative height is roughly equal.
        total_h = sum(heights) + p * (n - 1)
        target = total_h / 2
        left_count = 1
        running = heights[0]
        for i in range(1, n):
            if running + heights[i] / 2 < target:
                left_count = i + 1
                running += heights[i] + p
            else:
                break
        left_count = max(1, min(n - 1, left_count)) if n >= 2 else n

        column_splits = [
            (sections[:left_count], heights[:left_count]),
            (sections[left_count:], heights[left_count:]),
        ]

        rects = []
        for col_idx, (col_secs, col_heights) in enumerate(column_splits):
            if not col_secs:
                continue
            col_x = m + col_idx * (col_w + gutter * 2)
            y = top
            for h in col_heights:
                rects.append(pygame.Rect(col_x, y, col_w, h))
                y += h + p

        return rects

    def _load_story(self, idx):
        self.current_idx = idx
        sections = self.stories[idx]
        self.section_emotions = self._classify_sections(sections)
        self.section_rects = self._layout_rects(sections)
        self.gaze_history = []
        self.active_section = -1

    def next_story(self):
        self._load_story((self.current_idx + 1) % len(self.stories))

    def add_gaze(self, x, y):
        now = time.time()
        self.gaze_history.append((now, x, y))
        cutoff = now - self.GAZE_WINDOW
        self.gaze_history = [(t, gx, gy) for t, gx, gy in self.gaze_history if t >= cutoff]

        if self.gaze_history and self.section_rects:
            avg_x = sum(gx for _, gx, gy in self.gaze_history) / len(self.gaze_history)
            avg_y = sum(gy for _, gx, gy in self.gaze_history) / len(self.gaze_history)
            self.active_section = min(
                range(len(self.section_rects)),
                key=lambda i: (self.section_rects[i].centerx - avg_x) ** 2
                            + (self.section_rects[i].centery - avg_y) ** 2,
            )

    def get_active_emotion(self):
        if self.active_section < 0:
            return None
        return self.section_emotions[self.active_section]

    def draw(self):
        screen = self.screen
        sections = self.stories[self.current_idx]

        # Center divider line between the two columns
        sw, sh = screen.get_size()
        pygame.draw.line(
            screen, self.DIVIDER_COLOR,
            (sw // 2, self.TOP_MARGIN),
            (sw // 2, sh - self.SCREEN_MARGIN),
            1,
        )

        for i, (rect, section) in enumerate(zip(self.section_rects, sections)):
            is_active = (i == self.active_section)
            color = self.ACTIVE_TEXT_COLOR if is_active else self.TEXT_COLOR
            self._blit_wrapped(screen, section, rect, color)



    def _blit_wrapped(self, surface, text, rect, color):
        font = self.font
        line_h = font.get_linesize()
        lines = self._wrap_lines(text, rect.width)
        y = rect.top
        for line in lines:
            if y + line_h > rect.bottom:
                break
            if line:
                surf = font.render(line, True, color)
                surface.blit(surf, (rect.left, y))
            y += line_h


def main():
    estimator = None
    finger_tracker = None
    if CONTROL_MODE == "eyes":
        setup_model()
        estimator = GazeEstimator()
        estimator.load_model("gaze_model.pkl")
    elif CONTROL_MODE == "finger":
        finger_tracker = FingerTracker()
    else:
        raise ValueError(f"Unknown CONTROL_MODE: {CONTROL_MODE!r}")

    pygame.init()

    cap = cv2.VideoCapture(0)

    screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    pygame.display.set_caption("Story Reader")

    audio_handler = AudioHandler()
    ai_model = AIModel()
    story_manager = StoryManager(screen, ai_model)

    pointer_x, pointer_y = 0, 0
    clock = pygame.time.Clock()

    while cap.isOpened():
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                cap.release()
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    cap.release()
                    pygame.quit()
                    return
                if event.key == pygame.K_SPACE:
                    story_manager.next_story()

        ret, frame = cap.read()
        if not ret:
            break

        if estimator is not None:
            features, blink = estimator.extract_features(frame)
            if features is not None and not blink:
                x, y = estimator.predict([features])[0]
                pointer_x, pointer_y = int(x), int(y)
                story_manager.add_gaze(x, y)
        else:
            point = finger_tracker.get_pointer(frame, screen.get_size())
            if point is not None:
                pointer_x, pointer_y = point
                story_manager.add_gaze(pointer_x, pointer_y)

        screen.fill((10, 10, 15))
        story_manager.draw()

        # Gaze cursor — small red dot so it doesn't obscure text
        pygame.draw.circle(screen, (255, 60, 60), (pointer_x, pointer_y), 8)
        pygame.draw.circle(screen, (255, 160, 160), (pointer_x, pointer_y), 8, 2)

        pygame.display.flip()

        audio_handler.update_volumes(story_manager.get_active_emotion())
        clock.tick(60)

    cap.release()
    pygame.quit()


if __name__ == "__main__":
    main()
