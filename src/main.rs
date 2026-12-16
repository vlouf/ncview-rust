#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod calendar;
mod colormap;
mod data;
mod worker;

use std::path::PathBuf;

use clap::Parser;
use eframe::egui;

/// A fast, cross-platform NetCDF viewer inspired by ncview.
#[derive(Parser)]
#[command(version)]
struct Cli {
    /// NetCDF files. Multiple files are concatenated along the record (unlimited) dimension.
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
}

fn main() -> eframe::Result {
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
        return Ok(());
    }

    let opts = app::Options {
        paths: cli.files,
        var: cli.var,
        colormaps,
        colormap: cli.colormap,
    };
    let native = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1200.0, 800.0])
            .with_title("ncview-rs"),
        ..Default::default()
    };
    eframe::run_native(
        "ncview-rs",
        native,
        Box::new(|cc| Ok(Box::new(app::App::new(&cc.egui_ctx, opts)))),
    )
}
