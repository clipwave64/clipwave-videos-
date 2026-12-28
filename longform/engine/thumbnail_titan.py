"""YouTube thumbnail 1280x720 for the Titan long-form video."""
import sys, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gfx
from scenes_titan import titan_tex, titan_sphere
from scenes_saturn import Ringed, sat_tex
from render_long import text_img, paste, F_BLACK
f = gfx.space_bg(5, (0, 0))
Ringed(120, B=0.3, light=(-0.6, 0.3, 0.74)).draw(f, 1720, 190, sat_tex(), 0.3)
titan_sphere(330).composite(f, 1380, 600, titan_tex("haze"), 0.4)
paste(f, text_img("TITAN", F_BLACK, 190, color=(255, 255, 255)), 500, 330)
paste(f, text_img("IT RAINS", F_BLACK, 105, color=(90, 180, 255)), 500, 530)
paste(f, text_img("METHANE", F_BLACK, 105, color=(90, 180, 255)), 500, 660)
cv2.imwrite(sys.argv[1], cv2.resize(f, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])
