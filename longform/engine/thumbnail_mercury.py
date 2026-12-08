"""YouTube thumbnail 1280x720 for the Mercury long-form video."""
import sys, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gfx
from scenes_mercury import merc_sphere, merc_tex, sun
from render_long import text_img, paste, F_BLACK, F_BOLD
f = gfx.space_bg(5, (0, 0))
sun(f, 1880, 120, 120, 1.0)
merc_sphere(330, light=(0.75, 0.35, 0.56), incl=0.3).composite(f, 1400, 600, merc_tex(), 0.2)
paste(f, text_img("MERCURY", F_BLACK, 170, color=(255, 255, 255)), 520, 330)
paste(f, text_img("THE SHRINKING", F_BLACK, 100, color=(110, 190, 255)), 520, 520)
paste(f, text_img("PLANET", F_BLACK, 100, color=(110, 190, 255)), 520, 650)
cv2.imwrite(sys.argv[1], cv2.resize(f, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])
