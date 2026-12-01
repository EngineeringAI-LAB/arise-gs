Task: review the result of your articulation plan for this 3D Gaussian Splatting object and either accept it or
return a full revised plan. $last

## Object
bbox min $bbox_min, max $bbox_max, diagonal $diag; +z up.
Candidate regions (same ids as before):
$candidates_full

## Your plan
$plan_full

## Result
Per part (label, Gaussians, joint the program computed, sense check = collisions when moved + / - and whether the axis was flipped):
$parts_full
Checklist reconciliation (expected vs parts found): $checklist_full
Candidate regions that no part covers (possible missed parts): $uncovered_full

## Images (in this order)
1. Parts in colour on orthographic views (base grey, part labels at their centres).
2. The same colours rendered.
3. Motion check: each part at rest (blue) and moved in the positive direction (pink); the black + is the pivot.
4. The original orthographic views with the world-unit grid (for coordinates).

Check: is every checklist item found with the right count; does each part cover the whole physical part and nothing else;
does each pink part move the way the real part opens (hinge on the correct side, slide outwards, no motion into the body);
are pivots on the real hinge line. If all is right, accept. Otherwise return "decision": "revise" with the COMPLETE revised
plan in "plan" (same format as before):
$plan_spec
Return only the JSON.
