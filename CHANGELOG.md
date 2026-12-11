# Changelog

## [0.7.0] - 2026-11-06

### Added

- `geometry.bevel_gear(..., trace_radius=R)` and `gears.bevel_gear`: a circular tooth trace
  of a face-mill cutter of radius R, tangent to the generator at mid face; with no spiral
  angle it is a Zerol gear. `geometry.arc_trace` gives its polar angle.
- `geometry.enveloped_pinion`: the pinion a ring gear cuts as the pair turns, on any axis
  (a hypoid pinion offset from the ring's axis), as an outer radius over (theta, z) for
  `radial_solid`.

## [0.6.0] - 2026-11-06

### Added

- `blender.arrow(name, tail, tip, mat)`: a straight force arrow, round shaft and cone head
  with its point at the tip.
- `blender.arc_arrow(name, centre, radius, sweep, mat)`: a curved moment arrow about the z
  axis, counterclockwise, so the moment vector points along +z by the right-hand rule.

## [0.5.0] - 2026-10-13

### Added

- `geometry.ring_gear` and `gears.ring_gear`: an internal (ring) gear in a plain rim, helical
  with the same hand as its planets; a space on +x.
- `geometry.cycloid_disc`, `cycloid_disc_solid`, `cycloid_min_radius` and `epitrochoid`:
  the disc of a cycloidal drive from the pin-centre epitrochoid moved in by the pin radius,
  and the smallest convex radius of curvature the pin must stay below (0 for the cusped
  epicycloid).
- `geometry.flexspline`: the cup of a strain wave gear bent into an ellipse, the deflection
  growing from the bottom to the open end.
- `blender.matte(color)`: coloured matte plastic, for parts told apart by colour.
- `blender.drill(ob, holes, z0, z1)`: holes through a part with exact booleans, once.
- `bin/remote-render`: `RENDER_SHELL=powershell` for hosts whose ssh shell is PowerShell
  (dolores); the cmd commands go to cmd.exe on stdin.

## [0.4.0] - 2026-10-11

### Added

- `geometry`: shaft couplings. `fork` and `cross` of a Hooke joint; `spline_shaft` and
  `spline_bore`, the ISO 4156 involute spline (30 degrees, flat root) and its hub;
  `spherical_shell` for the bell of a ball joint; `jaw_hub` and `spider` of a jaw
  coupling; and the helpers they are built from: `merge` and `place` to assemble and move
  parts, `cylinder`, `slot` (a bar with round ends), `annular_sector`.
- `spur_tooth` and `spur_outline` take the addendum and dedendum factors `ha` and `hf`
  (1 and 1.25 for gears; 0.5 and 0.75 for a spline shaft).

## [0.3.2] - 2026-10-11

### Added

- `geometry.helical_gear` and `gears.helical_gear` take `z_cut`: the gear cut across its
  thickness at that depth, the section tagged 'cut' (a spur outline turned by the helix).

## [0.3.1] - 2026-10-11

### Changed

- `gears.bevel_body` takes `hub_side` ('front' or 'back'), so the side gears of a
  differential can carry their hub outwards while their cone is that of a wheel.

## [0.3.0] - 2026-10-11

### Added

- `geometry`: `spur_tooth` (one involute tooth, fractional N allowed) with an optional
  root fillet, also through `spur_outline(fillet=...)`; `helical_gear`; the cylindrical
  `worm`; the spiral or straight `bevel_gear` shell on Tredgold's virtual spur gear, with
  `bevel_point`; bores and shafts with keys (`keyed_bore`, `keyseat_radius`,
  `keyed_shaft`), a `keyhole`, and flat parts (`ribbon`, `prism`) from the ray helpers
  `convex_exit` and `convex_entry`.
- `gears`: helical gears, worms, bevel gear shells and their bodies (`bevel_body`), and
  a shaft with a parallel key (`keyed_shaft`), as Blender objects.
- `blender`: `pivot` and `adopt`, an empty that turns a gear with its shaft and key about
  the gear's own axis; `paint_stripe`, a painted radius that turns with it.

### Changed

- `geometry.herringbone_gear` takes a bore function as well as a diameter, and a
  `fillet`; the bore is no longer twisted with the teeth.

## [0.2.0] - 2026-10-11

### Added

- `geometry`: star-shaped solids (`radial_solid`, `theta_grid`), the ISO 68-1 thread
  (`iso_thread_radius`, `helical_phase`, `iso_metric`), hexagon bolts and nuts
  (`hex_bolt`, `hex_nut`, `hexagon_radius`, `square_radius`), and gears
  (`spur_outline`, the involute outline in polar form, and `herringbone_gear`).
- `fasteners`: bolts, nuts and plates as Blender objects, whole or in section; raised
  lettering (`text_mark`).
- `gears`: herringbone gears as Blender objects.
- `blender`: `tagged_object` (a mesh with a material per face tag, flat-shaded plane
  faces), `hatched` section materials, and `heat_steel` / `heat_node` for showing a part's
  temperature by colour in heating and cooling animations.

## [0.1.0] - 2026-10-06

First release: spring geometry, Blender scene helpers and remote GPU rendering.
