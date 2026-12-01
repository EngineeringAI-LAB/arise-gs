Task: find the movable parts of this object ($category) that are NOT yet segmented, and outline each one.

## Already segmented (shown TINTED in colour in the images)
$have
Untinted regions are currently the fixed base. Look closely for small movable parts left in the base: buttons, keys, knobs, dials,
switches, levers, small doors / flaps / lids, drawers, handles that turn, wheels, casters, pegs, caps. Also large ones if missed.
Do not re-outline a tinted part; if a tinted part wrongly includes a separate movable part, outline that part (its parent is then the
tinted part).

## Images
Four close-up renders at ${size}x${size} px with a pixel grid every 128 px (x to the right, y down): view 0 front (front = $front_t3),
view 1 top (front at the bottom of the image), view 2 front-left oblique, view 3 front-right oblique. +z is up.

## Answer
For every missed movable part: "name", the "view" where it is most clearly visible, a "polygon" of 4-12 [x, y] pixel points tightly
around its visible face in that view (one polygon per part; repeated parts each get their own polygon), "parent" ("base" or the name
of the part it is mounted on), and a "joint" template:
$joints_full
If nothing is missed, return an empty "new_parts". Return only the JSON.
