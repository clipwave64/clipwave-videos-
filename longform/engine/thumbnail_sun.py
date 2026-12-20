"""YouTube thumbnail 1280x720 for the Sun long-form video."""
import sys, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gfx
from scenes_sun import sun_sphere, draw_sun
from render_long import text_img, paste, F_BLACK
f = gfx.space_bg(5, (0, 0))
draw_sun(f, sun_sphere(430), 1400, 560, 3.0, k=1.6)
paste(f, text_img("THE SUN", F_BLACK, 170, color=(255, 255, 255)), 520, 330)
paste(f, text_img("THE STAR", F_BLACK, 100, color=(90, 190, 255)), 520, 530)
paste(f, text_img("NEXT DOOR", F_BLACK, 100, color=(90, 190, 255)), 520, 660)
cv2.imwrite(sys.argv[1], cv2.resize(f, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])
