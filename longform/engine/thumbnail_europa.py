"""YouTube thumbnail 1280x720 for the Europa long-form video."""
import sys, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gfx
from scenes_europa import europa_tex, europa_sphere, jupiter_sphere
from scenes_jupiter import jup_tex
from render_long import text_img, paste, F_BLACK
f = gfx.space_bg(5, (0, 0))
jupiter_sphere(260).composite(f, 1760, 170, jup_tex(), 0.3)
europa_sphere(340).composite(f, 1380, 610, europa_tex(), 0.6)
paste(f, text_img("EUROPA", F_BLACK, 180, color=(255, 255, 255)), 500, 330)
paste(f, text_img("AN OCEAN", F_BLACK, 105, color=(255, 190, 90)), 500, 530)
paste(f, text_img("UNDER ICE", F_BLACK, 105, color=(255, 190, 90)), 500, 660)
cv2.imwrite(sys.argv[1], cv2.resize(f, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])
