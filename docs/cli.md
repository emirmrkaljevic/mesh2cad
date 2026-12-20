# Command line

Part of [mesh2cad](../README.md). `mesh2cad` converts a mesh, prints a fidelity report, lists parameters in a script it wrote, or edits one of those parameters and rebuilds the solid. `mesh2cad --version` prints the version.

A typical first run is:

```
mesh2cad convert plate.stl --cadquery plate.py
mesh2cad edit plate.py --set hole_grid_1_d=8 --in-place -o plate.step
```

The first command writes `plate.py`. Diameters, thicknesses, and positions are names at the top of the file. A four-hole grid is `hole_grid_1_d`. The second sets that diameter to 8 mm, rewrites the script, and writes `plate.step`. Every other byte of the file stays as it was.

`mesh2cad edit bracket.py --set base_x=+2` adds 2 mm to the current length. A leading `+` or `-` is a change from the current number, not how you set a negative value. `mesh2cad params bracket.py` prints each name, its value, and the unit when there is one.

A STEP file on its own is `mesh2cad convert part.stl -o part.step`. Add `--report report.md` for the numbers: Hausdorff and RMS deviation, volume error, face types, and the method (`exact`, `faceted-hybrid`, or `faceted`). Open that STEP file in FreeCAD, Fusion, Onshape, or another CAD tool and select a face.

If the part is outside what a script can express, or the rebuilt solid misses the check, the script is not written and the command exits with code 2. The reason is printed. The same convert can write `.scad` and `.FCMacro`.

`convert` and `report` exit with code 1 and one line on stderr when the input is missing, is a directory, is not STL, OBJ or PLY, or has no triangles, and when an output path is a directory or its folder does not exist, and when an output path (`-o`, `--report`, or a script path) is the input mesh itself, which would otherwise be overwritten. The output paths are checked before anything is converted, so a bad path leaves no file behind. `convert` also exits with code 1 when the STEP write is refused, for example for an open mesh that is not a solid. The message says which case it is: `the result holds no solid, the mesh did not close` when the sewn shape has no solid at all, `the result is not a valid solid, the mesh may have holes` when it sews into a solid that fails the validity check, as a box with a missing face does, and `solid is not positively oriented` otherwise. No STEP file is left behind, and `mesh2cad report` on the same mesh shows `valid solid: False`. A `--tol` that is zero, negative, NaN or infinity is refused the same way, before anything is converted.

Input meshes are STL, OBJ, or PLY. Open the STEP file in FreeCAD, Fusion, Onshape, or any other CAD tool. When the fit is exact, the faces are planes, cylinders, and fillets you can select and dimension. `report.md` says how close the result is to the mesh. When a fit is bad, STEP output falls back to a faceted solid instead of guessing.

## convert

```
mesh2cad convert part.stl -o part.step --tol 0.1 --report report.md
mesh2cad convert bracket.stl --cadquery bracket.py
mesh2cad convert plate.stl --openscad plate.scad
mesh2cad convert plate.stl --freecad plate.FCMacro
```

`part.stl` is the mesh. `-o` / `--output` is the STEP path. If you leave it off, the STEP file is written next to the mesh with a `.step` suffix. If you ask only for a script and do not pass `-o`, no STEP file is written.

`--tol` is about the noise or accuracy of the mesh, in model units. The default is 0.1% of the bounding-box diagonal.

`--report` writes a fidelity report (`.json` or `.md`) when STEP output is written. `--json` prints JSON to stdout: the fidelity report for STEP conversion, the script info (`output_path`, `parameters`, `check`) for a single script flag, or `scripts` alongside the report when both are requested. Without `--json`, the command prints one line: the output path, the method, the face count, whether the solid is valid, and the Hausdorff and RMS deviation.

The report records the method (`exact`, `faceted-hybrid`, or `faceted`), face types, solid validity, two-sided Hausdorff and RMS deviation, volume error, and the percent of area per surface type.

`--cadquery`, `--openscad`, and `--freecad` write an editable script. You can pass more than one, and `-o` still writes STEP. The script is checked against the mesh before it is written. If the part is outside the vocabulary, or the check fails, nothing is written for that script and the command exits with code 2 and the reason. What the scripts contain is in [CadQuery](cadquery.md), [OpenSCAD](openscad.md), and [FreeCAD](freecad.md). The refusal list is in [Limits](limits.md).

`--no-cylinders`, `--no-spheres`, and `--no-cones` turn those fits off. They are on by default.

## report

```
mesh2cad report part.stl --json
```

This runs the same fit and prints the fidelity report. It does not write STEP. `--tol`, `--json`, `--no-cylinders`, `--no-spheres`, and `--no-cones` mean the same thing as on `convert`. Without `--json` the report is Markdown on stdout.

## params

```
mesh2cad params bracket.py
```

Lists every named value in a CadQuery `.py`, an OpenSCAD `.scad`, or a FreeCAD `.FCMacro` that mesh2cad wrote: name, current value, kind, and unit when one is known. A hand-written script is refused, and the command exits with code 2. Kinds, units, and the names are in [Parameters](parameters.md). `--json` prints the same list as JSON (`script_path`, `backend`, and one object per parameter), which is easier to read from another program.

## edit

```
mesh2cad edit bracket.py --set hole_1_d=8 --set base_x=+2 --in-place -o bracket.step
```

`--set` is required and can be repeated. `hole_1_d=8` sets that value. `base_x=+2` adds 2 mm, and `base_x=-1` subtracts 1 mm. A leading `+` or `-` is always a delta, so it is not how you type an absolute negative. Move a value that is already negative by a delta from its current value.

`--in-place` rewrites the script. `--output-script new.py` writes a copy. Pass only one of those two. `--output-script` refuses a `.stl`, `.obj`, `.ply`, `.step` or `.stp` path, so a mesh or STEP file is not replaced by script text. With neither, the script on disk stays as it is. `-o` / `--output` writes the solid. CadQuery and FreeCAD write `.step` or `.stl`. OpenSCAD writes `.stl`.

The command prints volume and the bounding box before and after, and whether the result is one valid solid. `--json` prints that report as JSON instead. An unknown name, a hole that does not fit the wall, or a render that is not one valid solid is refused. Nothing is written in those cases, and the command exits with code 2. The full list of those limits is in [Parameters](parameters.md).

CadQuery runs in-process (`pip install "mesh2cad[cadquery]"`). OpenSCAD and FreeCAD use the `openscad` and `freecadcmd` programs on `PATH`. If the program is missing, the script can still be rewritten and the command says the solid was not rendered. `-o` in that case writes nothing.

## mcp

```
mesh2cad mcp
```

Runs the MCP server on stdio. If the `mcp` package is missing, the command exits with code 1 and tells you to install `mesh2cad[mcp]`. The tools are in [MCP](mcp.md).

Back to the [README](../README.md).
