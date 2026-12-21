# ncview-rs

A fast, lightweight, cross-platform NetCDF viewer inspired by
[ncview](https://cirrus.ucsd.edu/ncview/), written in Rust with
[egui](https://github.com/emilk/egui). It is a single native executable for
Windows, Linux and macOS. It needs no X11 or Motif, and no runtime NetCDF install
when built with `--features static`.

## Features

- Opens NetCDF-3/4 files, including variables inside NetCDF-4 groups
- Opening several files concatenates them along the record (unlimited) dimension, like `ncview a.nc b.nc …`
- Variables are grouped by their dimensions. Any two dimensions can be the X/Y axes, and the other dimensions get sliders
- Handles CF metadata: `scale_factor`/`add_offset`, `_FillValue`/`missing_value` (with ncview's per-type default fill values), and `valid_min`/`valid_max`/`valid_range`
- Decodes CF time axes (`<unit> since <date>`) for the `standard`/`gregorian`, `proleptic_gregorian`, `julian`, `noleap`/`365_day`, `all_leap`/`366_day` and `360_day` calendars
- Includes all 24 ncview colormaps plus `HomeyerRainbow` from cmweather (Py-ART), and loads user `.ncmap` files from `$NCVIEWBASE`, `~/.ncview` or `--colormap-dir`
- Colour range modes: global (sampled over up to 10 frames), per frame, or manual. Linear/low/high/log scaling, invert. Nearest, bilinear or bicubic display; interpolation is done on the data values before the colormap (like matplotlib's `interpolation_stage="data"`), so colours stay on the colormap and missing values keep hard edges
- Mouse-wheel zoom, drag to pan, double-click to reset. The wheel over a dimension slider steps it (up or right: forwards). Hovering shows coordinates and the value under the cursor
- Animation along any dimension from a transport bar under the image: play forwards or backwards, step, jump to first/last, adjustable speed (fps). Keys: Space, ←, →
- Display settings (colormap with gradient previews, scaling, colour range, interpolation, flip) sit in a side panel that can be hidden; light/dark theme toggle in the header
- Clicking a point shows a profile plot along a chosen dimension, with dates on time axes. 1D variables are plotted directly
- An `ncdump -h`-style file info window, and PNG export of the current frame
- File reads run on a background thread, so the UI never blocks. Recently viewed frames are kept in a 256 MB in-memory cache

## Usage

```
ncview-rs [OPTIONS] [FILES]...

  -v, --var <VAR>            Variable to display initially
  -c, --colormap <NAME>      Initial colormap (see --list-colormaps)
      --colormap-dir <DIR>   Extra directory containing .ncmap files
      --list-colormaps       List available colormaps and exit
      --header               Print an ncdump -h style header and exit (no window)
      --dark                 Use the dark theme (light is the default)
      --renderer <MODE>      auto (default), gl or software
```

### Remote use (`ssh -X`) and machines without OpenGL

The window can be drawn two ways: with OpenGL, or with a built-in CPU renderer
that needs no OpenGL at all. `--renderer auto` picks the CPU renderer when the
X display is forwarded (`DISPLAY=localhost:10.0` and similar, as set by
`ssh -X`), and falls back to it when OpenGL cannot start. Over X11 the CPU
renderer sends only the parts of the window that changed, so moving the mouse
or stepping through frames stays light on the network. Set
`NCVIEW_PROFILE=1` to print per-frame timings to stderr.

Wildcards such as `data_*.nc` are expanded by the program itself, so they also
work in PowerShell and cmd. A file that cannot be opened is reported on stderr
with a non-zero exit code before any window appears. Without `-v`, the viewer
opens the highest-rank data variable, never a coordinate or bounds variable.

### Keyboard

| Key | Action |
|---|---|
| ← / → | Previous / next frame |
| ↑ / ↓ | Previous / next index on the second free dimension |
| Space | Play / pause (Shift+Space: backwards) |
| [ / ] | Previous / next data variable |
| c / C | Next / previous colormap |
| i | Invert colormap |
| r | Cycle range mode: global, per frame, manual |
| 1 2 3 4 | Linear, low, high, log scaling |
| f / s | Flip Y / cycle interpolation (nearest, bilinear, bicubic) |
| + / - / 0 | Zoom in / out / fit |
| Tab | Show / hide the variable list |
| d | Show / hide the display settings panel |
| h | File header |
| Ctrl+S | Save PNG |
| ? or F1 | Shortcut help |
| q / Esc | Quit |

## Building

You need a Rust toolchain (stable, edition 2024).

```sh
# Uses the system libnetcdf (e.g. `dnf install netcdf-devel`, `apt install libnetcdf-dev`)
cargo build --release

# Self-contained: builds netCDF-C + HDF5 from source and links them statically (needs cmake)
cargo build --release --features static
```

On **Windows**, use `--features static` with the MSVC toolchain and CMake
installed (Visual Studio Build Tools include both). The result is a single
`target\release\ncview-rs.exe` that you can copy to any machine. CI
(`.github/workflows/build.yml`) builds this for Windows, Linux and macOS.

The app renders with OpenGL (`glow`). On machines without a usable OpenGL
driver (some VMs or RDP sessions), switch the `eframe` feature from `glow` to
`wgpu` in `Cargo.toml` to use DirectX 12, Vulkan or Metal instead.

## Not (yet) ported from ncview

- Map overlays (coastlines, political boundaries)
- Curvilinear/projected lat-lon display (data are shown in index space with 1D coordinate labels)
- Printing to PostScript (use PNG export instead)
- Interactive range dialog with min/max percentiles, and `.ncviewrc` persistence

## Licence

GPL-3.0 (the colormap data is from ncview, © David W. Pierce, GPL-3.0).
