Task: find every movable part of this 3D Gaussian Splatting object (closed / rest state) and how each one moves.
You cannot run code. A program will execute your plan exactly, so be precise with coordinates.

## The object
- $n Gaussians; +z is up; units are the asset's own.
- Bounding box (0.5-99.5 percentile): min $bbox_min, max $bbox_max, diagonal $diag.
- Density gaps along each axis (intervals with almost no Gaussians, often seams between parts): $gaps
- Repeat groups (candidates of similar size and shape): $groups

## Images (in this order)
1. Rasterised views of the object from 10 directions (appearance).
2. Orthographic plots of the Gaussian centres from 6 sides with a world-unit grid: read coordinates here.
3. Density and mean colour along x, y, z; red bands are gaps.
4. Numbered candidate regions (connected pieces and colour pieces) on orthographic views.

## Candidate regions
$candidates_full
$plan_spec
Control panels of appliances and devices (ovens, microwaves, cooktops, washers, dishwashers, remotes, phones, keyboards):
each separate button, key, knob or dial is a movable part even when it looks flat, flush or printed. Put them on the checklist
with their count (pushed buttons / keys: prismatic, into the panel; knobs / dials: continuous) unless the panel is one smooth
surface with no separate key outlines or symbols. Labels or logos alone are not parts.
Handles on drawers and doors: a FIXED handle (a rigid bar or D pull on standoffs, a knob, a cup pull, a recessed finger grip,
an edge pull) stays inside its drawer / door mask. A handle whose grip HANGS FROM PIVOTS and can swing is its own movable part:
bail / drop pulls (a U-shaped, arched or ring-shaped grip hanging from two small posts, often below or across a backplate, as on
batwing / Chippendale brasses), ring pulls, and campaign handles (a brass plate with a grip that folds flat into it). They are
common on traditional chests of drawers, commodes, dressers and campaign desks; when a grip hangs from its posts or plate rather
than being one rigid piece with them, treat it as swinging. Put them on the checklist with their count and give each such handle
its own part, listed after its drawer / door, with "parent" = that drawer / door, a tight "box" mask around the grip and its
posts that reaches only slightly behind the front face, and joint {"template": "edge_hinge", "axis": <the grip's long
horizontal direction>, "edge": "+z", "limit": 1.57} (it swings up and out about its pivots at the top).
Work in this order: identify the object; write the checklist (count the parts in the views); then define each part's mask
and joint. Cover every checklist item with parts. Each part's mask must cover the whole physical part (a drawer is its front
and its body, a door its full panel), not only the visible face. Return only the JSON.
