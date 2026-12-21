// Release builds stay console programs so `--help`, errors and exit codes
// reach the terminal; when started from Explorer the console is released
// (see `release_own_console`).

mod app;
mod calendar;
mod colormap;
mod data;
mod resample;
mod soft;
mod worker;

use std::{path::PathBuf, process::ExitCode};

use clap::Parser;
use eframe::egui;

/// A fast, cross-platform NetCDF viewer inspired by ncview.
#[derive(Parser)]
#[command(version, args_override_self = true)]
struct Cli {
    /// NetCDF files (wildcards like `*.nc` are expanded). Multiple files are
    /// concatenated along the record (unlimited) dimension.
    files: Vec<PathBuf>,
    /// Variable to display initially.
    #[arg(short, long)]
    var: Option<String>,
    /// Initial colormap name (e.g. default, jet, bw).
    #[arg(short, long)]
    colormap: Option<String>,
    /// Extra directory containing user `.ncmap` colormap files.
    #[arg(long)]
    colormap_dir: Option<PathBuf>,
    /// List available colormaps and exit.
    #[arg(long)]
    list_colormaps: bool,
    /// Print an `ncdump -h`-style header of the file(s) and exit, without a window.
    #[arg(long)]
    header: bool,
    /// Use the dark theme.
    #[arg(long)]
    dark: bool,
    /// How to draw the window. `auto` uses the CPU renderer over `ssh -X` or
    /// when OpenGL fails, and OpenGL otherwise.
    #[arg(long, value_enum, default_value_t = Renderer::Auto)]
    renderer: Renderer,
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    // Same lookup locations as ncview: $NCVIEWBASE, ~/.ncview, plus --colormap-dir.
    let mut dirs: Vec<PathBuf> = vec![];
    dirs.extend(std::env::var_os("NCVIEWBASE").map(PathBuf::from));
    dirs.extend(std::env::home_dir().map(|h| h.join(".ncview")));
    dirs.extend(cli.colormap_dir.clone());
    let colormaps = colormap::load_all(&dirs.iter().map(PathBuf::as_path).collect::<Vec<_>>());

    if cli.list_colormaps {
        for c in &colormaps {
            println!("{}", c.name);
        }
        return ExitCode::SUCCESS;
    }
    if let Some(name) = &cli.colormap
        && !colormaps.iter().any(|c| &c.name == name)
    {
        return fail(&format!("unknown colormap '{name}' (see --list-colormaps)"));
    }

    let paths = match expand_globs(cli.files) {
        Ok(p) => p,
        Err(e) => return fail(&e),
    };

    // Open before any window exists, so a bad path fails fast in the terminal.
    let dataset = if paths.is_empty() {
        if cli.header {
            return fail("--header needs a file");
        }
        None
    } else {
        match data::Dataset::open(&paths) {
            Ok(ds) => Some(ds),
            Err(e) => return fail(&format!("{e:#}")),
        }
    };
    if cli.header {
        print!("{}", dataset.map(|d| d.header).unwrap_or_default());
        return ExitCode::SUCCESS;
    }
    if let (Some(ds), Some(v)) = (&dataset, &cli.var)
        && !ds.vars.iter().any(|x| &x.path == v)
    {
        let names: Vec<&str> = ds.vars.iter().map(|x| x.path.as_str()).collect();
        return fail(&format!("no variable '{v}'; available: {}", names.join(", ")));
    }

    release_own_console();

    let opts = app::Options {
        dataset,
        var: cli.var,
        colormaps,
        colormap: cli.colormap,
        dark: cli.dark,
    };
    let size = [1200.0, 800.0];
    let use_gl = match cli.renderer {
        Renderer::Gl => true,
        Renderer::Software => false,
        Renderer::Auto => !display_is_remote(),
    };
    if !use_gl {
        return match soft::run("ncview-rs", size, |ctx| app::App::new(ctx, opts)) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => fail(&e),
        };
    }

    let native = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size(size)
            .with_title("ncview-rs"),
        ..Default::default()
    };
    match eframe::run_native(
        "ncview-rs",
        native,
        Box::new(|cc| Ok(Box::new(app::App::new(&cc.egui_ctx, opts)))),
    ) {
        Ok(()) => ExitCode::SUCCESS,
        // No usable OpenGL. A process gets only one window event loop, so
        // restart ourselves with the CPU renderer.
        Err(e) if cli.renderer == Renderer::Auto => {
            eprintln!("ncview-rs: OpenGL unavailable ({e}); using the CPU renderer");
            restart_with_software()
        }
        Err(e) => fail(&format!("cannot start the window: {e} (try --renderer software)")),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum Renderer {
    /// CPU renderer when the display is forwarded (ssh -X) or OpenGL fails, OpenGL otherwise.
    Auto,
    /// OpenGL.
    Gl,
    /// CPU renderer, no OpenGL needed.
    Software,
}

/// An X display reached over the network, such as `localhost:10.0` from `ssh -X`.
fn display_is_remote() -> bool {
    if !cfg!(all(unix, not(target_os = "macos"))) {
        return false;
    }
    if std::env::var_os("WAYLAND_DISPLAY").is_some() {
        return false;
    }
    let display = std::env::var("DISPLAY").unwrap_or_default();
    let host = display.split(':').next().unwrap_or("");
    !host.is_empty() && !host.starts_with('/') && host != "unix"
}

fn restart_with_software() -> ExitCode {
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => return fail(&format!("cannot restart: {e}")),
    };
    let status = std::process::Command::new(exe)
        .args(std::env::args_os().skip(1))
        .args(["--renderer", "software"])
        .status();
    match status {
        Ok(s) if s.success() => ExitCode::SUCCESS,
        Ok(s) => ExitCode::from(s.code().unwrap_or(1).clamp(1, 255) as u8),
        Err(e) => fail(&format!("cannot restart: {e}")),
    }
}

fn fail(msg: &str) -> ExitCode {
    eprintln!("ncview-rs: {msg}");
    ExitCode::FAILURE
}

/// Expand `*` and `?` in the file name part of each argument. Shells on
/// Linux/macOS already do this; PowerShell and cmd do not.
fn expand_globs(args: Vec<PathBuf>) -> Result<Vec<PathBuf>, String> {
    let mut out = vec![];
    for arg in args {
        let s = arg.to_string_lossy();
        let name = arg
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if arg.exists() || !(name.contains('*') || name.contains('?')) {
            out.push(arg);
            continue;
        }
        let dir = match arg.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        };
        let entries = std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut hits: Vec<PathBuf> = entries
            .flatten()
            .filter(|e| wildcard_match(&name, &e.file_name().to_string_lossy()))
            .map(|e| match arg.parent() {
                Some(p) if !p.as_os_str().is_empty() => p.join(e.file_name()),
                _ => PathBuf::from(e.file_name()),
            })
            .filter(|p| p.is_file())
            .collect();
        if hits.is_empty() {
            return Err(format!("no files match {s}"));
        }
        hits.sort();
        out.extend(hits);
    }
    Ok(out)
}

/// `*` matches any run of characters, `?` exactly one. Case-insensitive on Windows.
fn wildcard_match(pat: &str, name: &str) -> bool {
    let norm = |s: &str| -> Vec<char> {
        if cfg!(windows) {
            s.to_lowercase().chars().collect()
        } else {
            s.chars().collect()
        }
    };
    let (p, n) = (norm(pat), norm(name));
    let (mut pi, mut ni) = (0, 0);
    let (mut star, mut mark) = (None, 0);
    while ni < n.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == n[ni]) {
            pi += 1;
            ni += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            mark = ni;
            pi += 1;
        } else if let Some(s) = star {
            pi = s + 1;
            mark += 1;
            ni = mark;
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|&c| c == '*')
}

/// When started from Explorer (double-click) the program owns a fresh console
/// window; release it so only the viewer window remains. From a terminal the
/// console is shared, so it is kept and the terminal waits, like ncview.
#[cfg(windows)]
fn release_own_console() {
    unsafe extern "system" {
        fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
        fn FreeConsole() -> i32;
    }
    let mut pids = [0u32; 2];
    // SAFETY: plain Win32 calls with a valid buffer of the stated length.
    unsafe {
        if GetConsoleProcessList(pids.as_mut_ptr(), pids.len() as u32) == 1 {
            FreeConsole();
        }
    }
}

#[cfg(not(windows))]
fn release_own_console() {}

#[cfg(test)]
mod tests {
    use super::wildcard_match;

    #[test]
    fn wildcards() {
        assert!(wildcard_match("*.nc", "a.nc"));
        assert!(wildcard_match("data_??.nc", "data_01.nc"));
        assert!(!wildcard_match("data_??.nc", "data_1.nc"));
        assert!(wildcard_match("a*b*c", "a__b__c"));
        assert!(!wildcard_match("*.nc", "a.nc4"));
        assert!(wildcard_match("*", ""));
    }
}
