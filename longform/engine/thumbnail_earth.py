"""YouTube thumbnail 1280x720 for the Earth long-form video."""
import sys, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gfx
from scenes_earth import earth_sphere, earth_tex
from scenes_moon import moon_sphere, moon_tex, NEAR
from render_long import text_img, paste, F_BLACK
f = gfx.space_bg(5, (0, 0))
moon_sphere(80, light=(-0.6, 0.25, 0.76)).composite(f, 1780, 170, moon_tex(), NEAR)
earth_sphere(440, light=(-0.6, 0.3, 0.74)).composite(f, 1420, 580, earth_tex(), 0.12)
paste(f, text_img("EARTH", F_BLACK, 190, color=(255, 255, 255)), 520, 330)
paste(f, text_img("THE STRANGEST", F_BLACK, 92, color=(255, 200, 90)), 520, 530)
paste(f, text_img("PLANET WE KNOW", F_BLACK, 92, color=(255, 200, 90)), 520, 650)
cv2.imwrite(sys.argv[1], cv2.resize(f, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])
