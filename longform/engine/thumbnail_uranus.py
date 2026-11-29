"""YouTube thumbnail 1280x720 for the Uranus long-form video."""
import sys, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gfx
from scenes_uranus import Uranus
from render_long import text_img, paste, F_BLACK, F_BOLD
f = gfx.space_bg(5, (0, 0))
Uranus(280, incl=0.35, light=(-0.55, 0.3, 0.78)).draw(f, 1400, 540, 0.4)
paste(f, text_img("URANUS", F_BLACK, 180, color=(255, 255, 255)), 500, 330)
paste(f, text_img("THE SIDEWAYS", F_BLACK, 105, color=(120, 200, 255)), 500, 520)
paste(f, text_img("PLANET", F_BLACK, 105, color=(120, 200, 255)), 500, 650)
cv2.imwrite(sys.argv[1], cv2.resize(f, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])
