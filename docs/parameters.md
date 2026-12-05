# Editing a parameter

Part of [mesh2cad](../README.md). These are the `params` and `edit` commands, the names they accept, and the edits they refuse.

A script is for changing a dimension and rebuilding. All three formats use the same names, so `hole_1_d` is the same hole in each of them. A four-hole grid is `hole_grid_1_d`.

`params` and `edit` close the loop on a script mesh2cad already wrote. They do not fit a mesh.

```
mesh2cad params bracket.py
mesh2cad edit bracket.py --set hole_1_d=8 --set base_x=+2 --in-place -o bracket.step
```

`params` lists every named value in a CadQuery `.py`, an OpenSCAD `.scad`, or a FreeCAD `.FCMacro`: name, current value, kind, and unit when one is known. Kinds are the ones those scripts use (`diameter`, `length`, `depth`, `radius`, `angle`, `position`, `count` for `hole_row_1_n`, `hole_grid_1_nx`, `hole_grid_1_ny`, and `hole_circle_1_n`, `direction` for `boss_1_side` and `boss_1_dir`, and `points` for an outline or a cutout). Units are millimetres, or degrees for an angle (`hole_1_csk_angle`, `hole_row_1_angle`, `hole_circle_1_angle`, `boss_1_draft_deg`, `extrude_draft`). A count has no unit. A direction has no unit: `boss_N_side` is -1 or 1. -1 grows the boss along -Z from the bottom face of a Z extrusion. 1 moves that boss onto the top face. `boss_N_dir` is the direction of a straight round boss on a flat side wall of that extrusion: 1 along +X, -1 along -X, 2 along +Y, or -2 along -Y. A round hole coaxial with that boss is `boss_N_hole_d`. A blind hole adds `boss_N_hole_depth`, measured from the end face. A through hole has no depth. A top boss does not grow `boss_N_side`. A cone frustum on the bottom face does, the same as a straight bottom boss. Names are the ones in the [CadQuery](cadquery.md), [OpenSCAD](openscad.md), and [FreeCAD](freecad.md) scripts: `base_x`, `base_y`, `base_t`, `leg_x`, `leg_y`, `hole_1_d`, `hole_row_1_n`, `hole_row_1_pitch`, `hole_grid_1_d`, `hole_grid_1_pitch_x`, `hole_circle_1_n`, `hole_circle_1_r`, `hole_circle_1_angle`, `slot_1_len`, `slot_1_w`, `slot_1_angle`, `base_hole_1_d`, `base_hole_row_1_n`, `leg_hole_1_d`, `hole_1_depth`, `hole_1_cbore_d`, `fillet_r`, `edge_fillet_r`, `outline_fillet_r`, `extrude_len`, `extrude_draft` when every side wall of a Z extrusion shares one draft angle (positive makes the top smaller; the bottom outline stays `outline`; with `outline_fillet_r` that radius is measured at the bottom, and the top radius is `outline_fillet_r - extrude_len * tan(extrude_draft)` on a convex corner and `outline_fillet_r + extrude_len * tan(extrude_draft)` on a concave corner), `outline`, `boss_1_d`, `boss_1_h`, `boss_1_x`, `boss_1_y`, `boss_1_side` when that boss is on the bottom face of a Z extrusion, `boss_1_dir`, `boss_1_z`, and `boss_1_x` or `boss_1_y` when that boss stands on a flat side wall, `boss_1_hole_d` and `boss_1_hole_depth` when a coaxial hole runs along that boss, and `boss_1_top_d` when that boss is a cone frustum, on the top or the bottom face of a Z extrusion, on a flat side wall of that extrusion, or on a box, and the same names with an axis or an index (`extrude_z_len`, `outline_z`, `cut_1`).

`edit` replaces the numeric token and leaves every other byte of the file as it was. `hole_1_d=8` sets that value. `base_x=+2` adds 2 mm, and `base_x=-1` subtracts 1 mm. A leading `+` or `-` is always a delta, so it is not how you type an absolute negative: move `base_z0` by a delta from its current value. `--in-place` rewrites the script. `--output-script new.py` writes a copy. With neither flag the script on disk stays as it is. `-o` writes the solid. CadQuery and FreeCAD write `.step` or `.stl`. OpenSCAD writes `.stl`.

The command prints volume and the bounding box before and after, and whether the result is one valid solid.

Limits, plainly:

- Only scripts mesh2cad generated, the ones with the parameter block it writes. A hand-written CadQuery file is refused.
- Outline and cutout point lists are listed and are not edited as a single number. Changing a corner of `outline` is still a text edit.
- An unknown name is refused, and the message lists the names that exist.
- A hole wider than the wall it is cut through, a mounting hole that leaves the foot or the upright of an L-bracket, a boss on a Z extrusion whose circle leaves that outline, including `boss_1_top_d`, a top diameter that is not greater than 0, a `boss_N_side` that is not -1 or 1, a `boss_N_dir` that is not -2, -1, 1, or 2, a side boss whose circle leaves its wall, including `boss_N_top_d`, a side-boss direction that does not match the coordinate that places it, a `boss_N_hole_d` that is not smaller than that boss, or not smaller than `boss_N_top_d` when that end is the smaller one, a pattern count, pitch, or bolt-circle radius that puts a hole outside that wall, two holes that overlap, a slot whose round end leaves the plate, a count that is not a whole number from 1 to 200, a counterbore or countersink that no longer clears the through-hole, a fillet that eats the short side of the base, a fillet that meets on the shortest edge of an L-bracket, an `outline_fillet_r` that makes the vertical rounds of an outline meet or that pushes a hole or a boss into one of those rounds, an `extrude_draft` that collapses the top outline, that leaves a convex or concave top radius of 0 or less when the outline also has `outline_fillet_r`, or that leaves a through-hole outside that outline, a leg thickness that is no longer smaller than the outer size, or a draft that closes a boss, is refused. So is a render that is empty or is not one valid solid. Nothing is written in those cases.
- The wall check uses the rectangular base, the L profile the bracket script extruded, or the outline of another extrusion. It is the obvious case (the hole does not fit in that face), not a full constraint solver.
- CadQuery runs in-process (`pip install 'mesh2cad[cadquery]'`). OpenSCAD and FreeCAD use the `openscad` and `freecadcmd` programs on `PATH`. If the program is missing, the script can still be rewritten and the command says the solid was not rendered. `-o` in that case writes nothing.
- Values from `--set` are numbers substituted into the existing literal. The script is executed only the same way a render already executes it.
- This does not build a PartDesign body or a constrained sketch. The number changes, then the same script runs again.

The same edits are available from the MCP server as `list_params` and `edit_params`. See [MCP](mcp.md).

Back to the [README](../README.md).
