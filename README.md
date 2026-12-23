# mesh2cad

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-emirmrkaljevic-mesh2cad-0f1c0e66/badge.svg)](https://www.tensorblock.co/mcp/servers/github-emirmrkaljevic-mesh2cad-0f1c0e66)

[![ci](https://github.com/emirmrkaljevic/mesh2cad/actions/workflows/ci.yml/badge.svg)](https://github.com/emirmrkaljevic/mesh2cad/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/mesh2cad)](https://pypi.org/project/mesh2cad/)
[![emirmrkaljevic/mesh2cad MCP server](https://glama.ai/mcp/servers/emirmrkaljevic/mesh2cad/badges/score.svg)](https://glama.ai/mcp/servers/emirmrkaljevic/mesh2cad)

mesh2cad converts an STL, OBJ, or PLY mesh of a simple mechanical part into editable parametric CAD. It writes a STEP solid you can open in a CAD tool, plus CadQuery, OpenSCAD, and FreeCAD scripts whose dimensions are named parameters. The fit runs on your machine. Nothing is uploaded. It is also an MCP server.

![demo](docs/demo.gif)

Hackaday covered it, and all 6 Original Prusa i3 MK3S printed parts in the test set convert exactly, as STEP and as a script. See [Press](docs/press/README.md) and [Real parts](docs/real-parts.md).

## Install

```
pip install mesh2cad
```

The `mcp` extra adds the server, the `cadquery` extra lets mesh2cad run and check a generated script, and the separate OpenSCAD and FreeCAD programs are covered in [Install](docs/install.md). On Ubuntu or Debian, where pip refuses to install into the system Python, use `pipx install mesh2cad` or a venv.

## Quick start

```
mesh2cad convert plate.stl --cadquery plate.py
mesh2cad edit plate.py --set hole_grid_1_d=8 --in-place -o plate.step
```

The first command writes `plate.py` with diameters, thicknesses, and positions as names at the top; the second sets the four-hole grid diameter to 8 mm, rewrites the script, and writes `plate.step`.

## Limitations

It is meant for simple mechanical parts: plates, brackets, and boxes with holes, bolt circles, slots, bosses (including on an extruded outline), countersunk and counterbored holes on that outline, and fillets, and a Z extrusion can also carry one radius on every vertical corner of the outline. It fits planes, cylinders, spheres, cones, and constant-radius rounds, and writes those as faces you can select. It does not recover organic or sculpted shapes, scans, or free-form surfaces; when a fit is poor it does not invent a surface, and STEP output falls back to a faceted solid that is still valid, with the report naming that fallback. A script is held to a tighter check (deviation at most max(4 times the tolerance, 0.1 mm), and volume error at most 1%), and the fitted-surface list, the parameter names, and the refusals are in [Limits](docs/limits.md).

## MCP

Install the extra with `pip install "mesh2cad[mcp]"`, then run `mesh2cad mcp` to start the server on stdio.

The tools, client config, and return values are in [MCP](docs/mcp.md).

## Docs

**Getting started**

- [Install](docs/install.md)
- [CLI reference](docs/cli.md)
- [MCP server](docs/mcp.md)

**Scripts**

- [CadQuery scripts](docs/cadquery.md)
- [OpenSCAD scripts](docs/openscad.md)
- [FreeCAD macros](docs/freecad.md)
- [Editing a parameter](docs/parameters.md)

**How it works**

- [How it works](docs/how-it-works.md)
- [Limits](docs/limits.md)
- [Benchmarks](docs/benchmarks.md)
- [Real parts](docs/real-parts.md)

**Project**

- [Development](docs/development.md)
- [Changelog](CHANGELOG.md)
- [Press](docs/press/README.md)
- [Project site](https://emirmrkaljevic.github.io/mesh2cad/)

A mesh that converts badly can go in a [GitHub issue](https://github.com/emirmrkaljevic/mesh2cad/issues/new/choose). There is a template for an STL that fails.

## License

MIT. See [LICENSE](LICENSE).

<!-- mcp-name: io.github.emirmrkaljevic/mesh2cad -->

<p align="center"><a href="https://skintoscan.com/#packages"><img src=".github/assets/skintoscan-support.svg" width="684" alt="Support my open-source work: get a SkinToScan pack"></a><br><sub>If you find this useful, you can support me by getting a SkinToScan pack, my other project. It's a one-time purchase that directly funds my open-source work.</sub></p>
<p align="center"><a href="https://skintoscan.com/checkout/?add-to-cart=138"><img src=".github/assets/skintoscan-pack-1.svg" width="220" alt="Buy Single Picture Check, €4.49"></a> <a href="https://skintoscan.com/checkout/?add-to-cart=139"><img src=".github/assets/skintoscan-pack-5.svg" width="220" alt="Buy 5 Picture Pack, €19.99 (popular)"></a> <a href="https://skintoscan.com/checkout/?add-to-cart=140"><img src=".github/assets/skintoscan-pack-15.svg" width="220" alt="Buy 15 Picture Pack, €54.99"></a></p>
