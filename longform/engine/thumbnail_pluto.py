"""YouTube thumbnail 1280x720 for the Pluto long-form video."""
import sys, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gfx
from scenes_pluto import pluto_sphere, pluto_tex, charon_sphere, charon_tex
from render_long import text_img, paste, F_BLACK, F_BOLD
f = gfx.space_bg(5, (0, 0))
charon_sphere(110, light=(-0.5, 0.3, 0.8)).composite(f, 1800, 170, charon_tex(), 0.3)
pluto_sphere(360, light=(-0.45, 0.3, 0.84), incl=0.1).composite(f, 1400, 600, pluto_tex(), 0.47)
paste(f, text_img("PLUTO", F_BLACK, 190, color=(255, 255, 255)), 500, 330)
paste(f, text_img("A FROZEN", F_BLACK, 100, color=(110, 190, 255)), 500, 530)
paste(f, text_img("HEART", F_BLACK, 100, color=(110, 190, 255)), 500, 660)
cv2.imwrite(sys.argv[1], cv2.resize(f, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])
