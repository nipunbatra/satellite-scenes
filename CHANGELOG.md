# Changelog

Newest version first. Scores are in `data/history.json`. Distances are kernel distances (KID x 1000) to real aerial scenes; lower is closer.

The scenes in Ohio, Michigan and Newark were kept out of the sensor fit, but they were looked at while the rules were written.

## 0.6 (2026-12-23)

### Added
- Port: each seed is a different terminal. Yard type (stacked blocks, straddle rows or both), orientation, sun, viewing angle, paint mix and framing all vary.
- Farmland: crown sizes and tree kinds vary in patches; trampled yards, bales, ponds.
- Three seeds for each scene.
- Test on unseen places. Savannah and Iowa were fetched after the generator was committed (9d2f55b).

### Changed
- Port: water glint fades out softly.

### Scores at the unseen places (0.5 to 0.6)
- Farmland (Iowa): 141 to 129. Real places are 149 from it on average.
- Port (Savannah): 162 to 155. Real ports are 143 from it on average.
- Both steps are within the spread between seeds.

### Known faults
- Farmland: a silo stands inside a wood in seed 3. Trees and silos overlap some roofs. Farmyards are still emptier than real ones.
- Port: every port has the same kinds of ship and shed.
- The resolution sweep still shows version 0.5, and the four months still show version 0.1.

## 0.5 (2026-12-23)

### Changed
- Port: denser yard with close-set containers, duller paint, lighter asphalt and ballast, finer ripples and glint, afternoon sun.
- Farmland: worn field edges, soil clods, hip roofs, road centre lines, shrubs at the wood edges.
- Sensor fit limited to physical settings: haze may only rise from red to blue. An earlier free fit had turned the trees brown.

### Known faults
- Port: structure distance is worse than in 0.4 against both real ports.
- Port: distance to Port Newark, which was not used to fit the sensor, is worse than in 0.1. Only two real ports were available, so this score is unsettled.
- Glint patches on the water have edges that are too sharp.
- Farmland: woods have too uniform a crown size. Farmyards are emptier than real ones.

## 0.4 (2026-12-23)

### Added
- View a few degrees off vertical, so tall objects lean as in real images. Labels follow the lean.
- Port: water with ripples and foam.
- Farmland: headland passes, turning marks, rounded field corners, grassed waterways, power poles, nine tree shapes.

### Known faults
- Port: ripples too coarse, yard too empty.

## 0.3 (2026-12-23)

### Added
- Farmland: a new generator. A seed gives a new mosaic of fields, roads, woods, tree lines and farmsteads. The old scene was placed by hand.
- Port: yard laid out in blocks with clustered colours, wheeled trailers, handlers, light masts, small vehicles and pavement repairs.

### Known faults
- Port: distance rose against both real ports.

## 0.2 (2026-12-23)

### Changed
- Sensor settings (gain, haze, contrast, saturation, blur) fitted to real scenes (Indiana, Wisconsin, Port of Oakland). Geometry unchanged.

### Known faults
- Almost no gain in distance. Colour was not the main problem.

## 0.1 (2026-12-23)

First port and farmland, placed and coloured by hand.
