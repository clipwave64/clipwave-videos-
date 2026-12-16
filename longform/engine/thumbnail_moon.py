"""YouTube thumbnail 1280x720 for the Moon long-form video."""
import sys, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gfx
from scenes_moon import moon_sphere, moon_tex, earth_sphere, NEAR
from render_long import text_img, paste, F_BLACK
f = gfx.space_bg(5, (0, 0))
earth_sphere(120, light=(-0.5, 0.3, 0.8)).composite(f, 1780, 170, gfx.texture("earth"), 0.3)
moon_sphere(380, light=(-0.45, 0.3, 0.84)).composite(f, 1380, 610, moon_tex(), NEAR + 0.02)
paste(f, text_img("THE MOON", F_BLACK, 170, color=(255, 255, 255)), 520, 330)
paste(f, text_img("STRANGER", F_BLACK, 100, color=(110, 190, 255)), 520, 530)
paste(f, text_img("THAN IT LOOKS", F_BLACK, 90, color=(110, 190, 255)), 520, 660)
cv2.imwrite(sys.argv[1], cv2.resize(f, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])
