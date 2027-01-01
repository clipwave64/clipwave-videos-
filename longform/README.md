# Long-form videos (16:9, ~10 min, space topics)

All visuals are generated in code (procedural 3D globes, voxel terrain, cloud seas); no downloaded footage.
Fonts in `engine/fonts/` are Inter (SIL Open Font License).

    python3 longform/engine/narrate.py longform/scripts/<slug>.json longform/work/<slug>   # voice + timeline (~9 min)
    python3 longform/engine/mixaudio.py longform/work/<slug>                               # add ambient pad
    python3 longform/engine/render_long.py longform/work/<slug> <slug>.mp4 --stills 10,60  # check frames
    JOBS=2 python3 longform/engine/render_long.py longform/work/<slug> longform/work/<slug>/<slug>.mp4   # ~40 min
    python3 longform/engine/thumbnail.py thumb.jpg

Scene visuals available: see `make()` in `engine/scenes.py`.

Mars video: `scripts/mars-red-planet-secrets.json`, scenes in `engine/scenes_mars.py` (visuals named `mars_*`), thumbnail `engine/thumbnail_mars.py`.
New planets: add `engine/scenes_<planet>.py` the same way and route its visual prefix in `scenes.make`.
The daily routine makes one of these every 3 days (DAILY.md step 9).

Jupiter video: `scripts/jupiter-king-of-planets.json`, scenes in `engine/scenes_jupiter.py` (visuals `jupiter_*`, `io_volcano`, `europa_ocean`, `ganymede_scale`, `callisto`), thumbnail `engine/thumbnail_jupiter.py`.

Saturn video: `scripts/saturn-ringed-planet.json`, scenes in `engine/scenes_saturn.py` (visuals `saturn_*`, `titan_*`, `huygens_landing`, `enceladus_geysers`, `mimas_iapetus`, `cassini_finale`, `dragonfly`; `Ringed` draws the oblate planet with its rings at any tilt), thumbnail `engine/thumbnail_saturn.py`.

Uranus video: `scripts/uranus-sideways-planet.json`, scenes in `engine/scenes_uranus.py` (visuals `uranus_*`, `miranda_cliff`, `voyager_uranus`; `Uranus` draws the sideways planet with thin rings at any roll/inclination), thumbnail `engine/thumbnail_uranus.py`.

Neptune video: `scripts/neptune-windiest-planet.json`, scenes in `engine/scenes_neptune.py` (visuals `neptune_*`, `triton_closeup`, `triton_geysers`, `voyager_neptune`; `Neptune` draws the planet with its Great Dark Spot, faint rings and the Adams ring arcs), thumbnail `engine/thumbnail_neptune.py`.

Mercury video: `scripts/mercury-closest-to-the-sun.json`, scenes in `engine/scenes_mercury.py` (visuals `mercury_*`, `mariner10_flyby`, `messenger_orbit`, `bepi_journey`, `bepi_arrival`; `merc_tex()` draws the cratered surface with the Caloris Basin, `merc_terrain()` the surface/scarp landscapes), thumbnail `engine/thumbnail_mercury.py`.

Pluto video: `scripts/pluto-frozen-heart.json`, scenes in `engine/scenes_pluto.py` (visuals `pluto_*`, `nh_journey`, `nh_flyby`, `arrokoth`; `pluto_tex()` draws the crust with the heart-shaped Tombaugh Regio, `charon_tex()` Charon with its red pole, `draw_nh()` a simplified New Horizons), thumbnail `engine/thumbnail_pluto.py`.

Moon video: `scripts/moon-earths-companion.json`, scenes in `engine/scenes_moon.py` (visuals `moon_*`; `moon_tex()` draws the near-side lava plains and the heavily cratered far side, `moon_terrain()`/`lunar_view()` the grey surface with Earth in a black sky, `draw_lander()`/`draw_astronaut()` simplified Apollo figures), thumbnail `engine/thumbnail_moon.py`.

Sun video: `scripts/sun-our-star.json`, scenes in `engine/scenes_sun.py` (visuals `sun_*`, `parker_flyby`; `sun_tex()` draws the granulated photosphere with optional sunspots, `draw_sun()` the glowing boiling Sun, its own frame-clipped `glow()` keeps huge radii from running out of memory), thumbnail `engine/thumbnail_sun.py`.

Earth video: `scripts/earth-our-living-planet.json`, scenes in `engine/scenes_earth.py` (visuals `earth_*`; `earth_tex()` draws the procedural day/clear/ice/dry Earth maps, `earth_impact` reuses the Moon video's giant-impact scene, the aurora scene reuses `sun_aurora`), thumbnail `engine/thumbnail_earth.py`.

Titan video: `scripts/titan-hazy-moon.json`, scenes in `engine/scenes_titan.py` (visuals `titan_globe`, `titan_discovery`, `titan_scale`, `titan_atmosphere`, `titan_voyager`, `titan_surface`, `titan_cycle`, `titan_seas`, `titan_dunes`, `titan_flying`, `titan_interior`; `titan_tex()` draws the haze or the surface under it; other `titan_*` names, `huygens_landing` and `dragonfly` still come from the Saturn file), thumbnail `engine/thumbnail_titan.py`.

Europa video: `scripts/europa-ocean-moon.json`, scenes in `engine/scenes_europa.py` (visuals `europa_globe`, `europa_scale`, `europa_flyover`, `europa_tides`, `europa_surface`, `europa_plume`, `europa_radiation`, `europa_vents`, `europa_galileo_end`, `europa_journey`, `europa_clipper`; `europa_tex()` draws the cracked ice with chaos patches, `draw_clipper()` a simplified Europa Clipper; `europa_ocean` and the other `jupiter_*` visuals still come from the Jupiter file), thumbnail `engine/thumbnail_europa.py`.
Note: this sandbox's ffmpeg replaces `-crf 26 -preset slow` with faster settings (167 MB); re-encode with a fixed bitrate instead (`-b:v 850k -maxrate 1200k -bufsize 2400k`, aac 160k) to get under 95 MB.
