use std::{
    collections::{HashMap, VecDeque},
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, Sense, TextureHandle, TextureOptions, Vec2};
use egui_plot::{Line, Plot};

use crate::{
    colormap::{Colormap, Mapper, Transform},
    data::{Dataset, Slice, VarInfo, VarKind, default_var, fmt_num},
    resample::{Field, Interp},
    worker::{Meta, Request, Response, SliceKey, Worker},
};

const CACHE_BYTES: usize = 256 * 1024 * 1024;
/// Drawn for missing values: neutral, and distinct from the ends of most colormaps.
const MISSING_RGB: [u8; 3] = [128, 128, 128];

#[derive(Clone, Copy, PartialEq, Eq)]
enum RangeMode {
    Global,
    Frame,
    Manual,
}

pub struct Options {
    pub dataset: Option<Dataset>,
    pub var: Option<String>,
    pub colormaps: Vec<Colormap>,
    pub colormap: Option<String>,
    pub dark: bool,
}

/// Keyboard shortcuts, shown by `?`.
const SHORTCUTS: &[(&str, &str)] = &[
    ("Left / Right", "Previous / next frame"),
    ("Up / Down", "Previous / next index on the second free dimension"),
    ("Space", "Play / pause (Shift+Space: backwards)"),
    ("[ / ]", "Previous / next data variable"),
    ("c / C", "Next / previous colormap"),
    ("i", "Invert colormap"),
    ("r", "Cycle range mode: global, per frame, manual"),
    ("1 2 3 4", "Linear, low, high, log scaling"),
    ("f / s", "Flip Y / interpolation: nearest, bilinear, bicubic"),
    ("+ / - / 0", "Zoom in / out / fit"),
    ("Tab", "Show / hide the variable list"),
    ("d", "Show / hide the display settings"),
    ("h", "File header"),
    ("Ctrl+S", "Save PNG"),
    ("? / F1", "This help"),
    ("q / Esc", "Quit"),
];

/// Variables grouped for the sidebar: data variables by dimensions, then
/// everything that describes the grid.
struct Groups {
    data: Vec<(String, Vec<usize>)>,
    other: Vec<usize>,
}

impl Groups {
    fn new(vars: &[VarInfo]) -> Self {
        let mut data: Vec<(String, Vec<usize>)> = vec![];
        let mut other = vec![];
        for (i, v) in vars.iter().enumerate() {
            if v.kind != VarKind::Data {
                other.push(i);
                continue;
            }
            let key = v.dims.iter().map(|d| d.name.as_str()).collect::<Vec<_>>().join(" × ");
            match data.iter_mut().find(|(k, _)| *k == key) {
                Some((_, list)) => list.push(i),
                None => data.push((key, vec![i])),
            }
        }
        // Highest-rank fields first.
        data.sort_by_key(|(_, list)| std::cmp::Reverse(vars[list[0]].dims.len()));
        Self { data, other }
    }

    /// Data variables in sidebar order, for `[` / `]`.
    fn data_order(&self) -> Vec<usize> {
        self.data.iter().flat_map(|(_, l)| l.iter().copied()).collect()
    }
}

struct Series {
    var: usize,
    dim: usize,
    idx: Vec<usize>,
    data: Vec<f32>,
}

pub struct App {
    worker: Option<Worker>,
    meta: Option<Arc<Meta>>,
    groups: Groups,
    initial_var: Option<String>,
    error: Option<String>,

    var: Option<usize>,
    x: usize,
    y: usize,
    idx: Vec<usize>,
    anim_dim: Option<usize>,

    cmaps: Vec<Colormap>,
    cmap: usize,
    transform: Transform,
    invert: bool,
    range_mode: RangeMode,
    range: (f64, f64),
    /// The next slice sets the range (new variable or axes, before the scan lands).
    range_from_next: bool,
    interp: Interp,
    flip_y: bool,

    slice: Option<(SliceKey, Arc<Slice>)>,
    pending: Option<SliceKey>,
    cache: HashMap<SliceKey, Arc<Slice>>,
    cache_order: VecDeque<SliceKey>,
    cache_bytes: usize,
    texture: Option<TextureHandle>,
    texture_dirty: bool,
    /// Interpolated view of the visible part of the image at screen resolution,
    /// with the image and visible rectangles it was made for.
    view_tex: Option<(TextureHandle, Rect, Rect)>,

    zoom: f32,
    pan: Vec2,
    hover: String,

    playing: i32,
    delay_ms: u64,
    last_step: Instant,

    probe: Option<(usize, usize)>,
    series_dim: usize,
    series: Option<Series>,
    show_info: bool,
    show_help: bool,
    show_sidebar: bool,
    show_display: bool,
    /// Touchpad scroll over a slider not yet turned into a whole step.
    wheel_acc: f32,
    title: String,
}

impl App {
    pub fn new(ctx: &egui::Context, opts: Options) -> Self {
        ctx.set_theme(if opts.dark {
            egui::Theme::Dark
        } else {
            egui::Theme::Light
        });
        let cmap = opts
            .colormap
            .and_then(|n| opts.colormaps.iter().position(|c| c.name == n))
            .unwrap_or(0);
        let mut app = Self {
            worker: None,
            meta: None,
            groups: Groups::new(&[]),
            initial_var: opts.var,
            error: None,
            var: None,
            x: 0,
            y: 0,
            idx: vec![],
            anim_dim: None,
            cmaps: opts.colormaps,
            cmap,
            transform: Transform::Linear,
            invert: false,
            range_mode: RangeMode::Global,
            range: (0.0, 1.0),
            range_from_next: true,
            interp: Interp::Nearest,
            flip_y: true,
            slice: None,
            pending: None,
            cache: HashMap::new(),
            cache_order: VecDeque::new(),
            cache_bytes: 0,
            texture: None,
            texture_dirty: false,
            view_tex: None,
            zoom: 1.0,
            pan: Vec2::ZERO,
            hover: String::new(),
            playing: 0,
            delay_ms: 100,
            last_step: Instant::now(),
            probe: None,
            series_dim: 0,
            series: None,
            show_info: false,
            show_help: false,
            show_sidebar: true,
            show_display: true,
            wheel_acc: 0.0,
            title: String::new(),
        };
        if let Some(ds) = opts.dataset {
            app.worker = Some(Worker::with_dataset(ds, ctx.clone()));
        }
        app
    }

    fn open(&mut self, ctx: &egui::Context, paths: Vec<PathBuf>) {
        self.meta = None;
        self.groups = Groups::new(&[]);
        self.var = None;
        self.slice = None;
        self.pending = None;
        self.texture = None;
        self.series = None;
        self.cache.clear();
        self.cache_order.clear();
        self.cache_bytes = 0;
        self.error = None;
        self.worker = Some(Worker::spawn(paths, ctx.clone()));
    }

    fn vars(&self) -> &[VarInfo] {
        self.meta.as_ref().map_or(&[], |m| &m.vars)
    }

    fn cur(&self) -> Option<&VarInfo> {
        self.var.map(|v| &self.vars()[v])
    }

    fn select_var(&mut self, v: usize) {
        let nd = self.vars()[v].dims.len();
        self.var = Some(v);
        self.idx = vec![0; nd];
        self.x = nd - 1;
        self.y = nd.saturating_sub(2);
        self.probe = None;
        self.series = None;
        self.zoom = 1.0;
        self.pan = Vec2::ZERO;
        self.playing = 0;
        self.axes_changed();
    }

    fn axes_changed(&mut self) {
        let Some(v) = self.var else { return };
        let nd = self.vars()[v].dims.len();
        self.anim_dim = (0..nd).find(|&d| nd > 1 && d != self.x && d != self.y);
        self.series_dim = self.anim_dim.unwrap_or(self.x);
        self.range_from_next = self.range_mode != RangeMode::Manual;
        // The slice goes first so the image appears before the range scan finishes.
        self.request_slice();
        if nd >= 2 && self.range_mode == RangeMode::Global {
            self.send(Request::Scan {
                var: v,
                x: self.x,
                y: self.y,
            });
        }
    }

    fn set_range_mode(&mut self, mode: RangeMode) {
        if mode == self.range_mode {
            return;
        }
        self.range_mode = mode;
        match mode {
            RangeMode::Global => self.axes_changed(),
            RangeMode::Frame => {
                if let Some(r) = self.slice.as_ref().and_then(|(_, s)| s.range()) {
                    self.range = r;
                    self.texture_dirty = true;
                }
            }
            RangeMode::Manual => {}
        }
    }

    fn send(&self, r: Request) {
        if let Some(w) = &self.worker {
            w.send(r);
        }
    }

    fn wanted_key(&self) -> Option<SliceKey> {
        let var = self.var?;
        if self.vars()[var].dims.len() < 2 {
            return None;
        }
        let mut idx = self.idx.clone();
        idx[self.x] = 0;
        idx[self.y] = 0;
        Some(SliceKey {
            var,
            x: self.x,
            y: self.y,
            idx,
        })
    }

    fn request_slice(&mut self) {
        let Some(key) = self.wanted_key() else {
            if let Some(v) = self.var {
                self.request_series(v, 0, vec![0]);
            }
            return;
        };
        if let Some(s) = self.cache.get(&key).cloned() {
            self.show_slice(key, s);
        } else if self.pending.as_ref() != Some(&key) {
            self.pending = Some(key.clone());
            self.send(Request::Slice(key));
        }
    }

    fn request_series(&self, var: usize, dim: usize, idx: Vec<usize>) {
        self.send(Request::Series { var, dim, idx });
    }

    fn show_slice(&mut self, key: SliceKey, s: Arc<Slice>) {
        if (self.range_mode == RangeMode::Frame || self.range_from_next)
            && let Some(r) = s.range()
        {
            self.range = r;
            self.range_from_next = false;
        }
        self.slice = Some((key, s));
        self.texture_dirty = true;
    }

    fn cache_insert(&mut self, key: SliceKey, s: Arc<Slice>) {
        let bytes = |s: &Slice| s.data.len() * 4;
        if let Some(old) = self.cache.remove(&key) {
            self.cache_bytes -= bytes(&old);
            self.cache_order.retain(|k| k != &key);
        }
        self.cache_bytes += bytes(&s);
        while self.cache_bytes > CACHE_BYTES {
            let Some(old) = self.cache_order.pop_front() else { break };
            if let Some(o) = self.cache.remove(&old) {
                self.cache_bytes -= bytes(&o);
            }
        }
        self.cache_order.push_back(key.clone());
        self.cache.insert(key, s);
    }

    fn poll_worker(&mut self) {
        let Some(w) = &self.worker else { return };
        let msgs: Vec<Response> = w.rx.try_iter().collect();
        for msg in msgs {
            match msg {
                Response::Opened(Ok(meta)) => {
                    let first = self
                        .initial_var
                        .take()
                        .and_then(|n| meta.vars.iter().position(|v| v.path == n))
                        .or_else(|| default_var(&meta.vars));
                    self.groups = Groups::new(&meta.vars);
                    self.meta = Some(Arc::new(meta));
                    if let Some(v) = first {
                        self.select_var(v);
                    }
                }
                Response::Opened(Err(e)) => self.error = Some(e),
                Response::Slice(key, Ok(s)) => {
                    if self.pending.as_ref() == Some(&key) {
                        self.pending = None;
                    }
                    self.cache_insert(key.clone(), s.clone());
                    if self.wanted_key().as_ref() == Some(&key) {
                        self.show_slice(key, s);
                    }
                }
                Response::Slice(_, Err(e)) => {
                    self.pending = None;
                    self.error = Some(e);
                }
                Response::Series { var, dim, idx, data } => match data {
                    Ok(data) => self.series = Some(Series { var, dim, idx, data }),
                    Err(e) => self.error = Some(e),
                },
                Response::Scan { var, x, y, range } => {
                    if self.range_mode == RangeMode::Global
                        && (Some(var), x, y) == (self.var, self.x, self.y)
                        && let Some(r) = range
                    {
                        self.range = r;
                        self.range_from_next = false;
                        self.texture_dirty = true;
                    }
                }
            }
        }
    }

    fn mapper(&self) -> Mapper<'_> {
        Mapper {
            cmap: &self.cmaps[self.cmap],
            min: self.range.0,
            max: self.range.1,
            transform: self.transform,
            invert: self.invert,
            missing: MISSING_RGB,
        }
    }

    fn render_rgb(&self, s: &Slice) -> ColorImage {
        let m = self.mapper();
        let mut px = Vec::with_capacity(s.nx * s.ny);
        for row in 0..s.ny {
            let j = if self.flip_y { s.ny - 1 - row } else { row };
            px.extend(s.data[j * s.nx..(j + 1) * s.nx].iter().map(|&v| {
                let [r, g, b] = m.color(v);
                Color32::from_rgb(r, g, b)
            }));
        }
        ColorImage::new([s.nx, s.ny], px)
    }

    fn update_texture(&mut self, ctx: &egui::Context) {
        if !self.texture_dirty {
            return;
        }
        self.texture_dirty = false;
        let Some((_, s)) = &self.slice else { return };
        let img = self.render_rgb(s);
        // Only drawn directly when no interpolated view applies: then cells are at
        // most one screen pixel, and LINEAR is the better minifier.
        let opts = if self.interp == Interp::Nearest {
            TextureOptions::NEAREST
        } else {
            TextureOptions::LINEAR
        };
        self.view_tex = None;
        match &mut self.texture {
            Some(t) => t.set(img, opts),
            None => self.texture = Some(ctx.load_texture("field", img, opts)),
        }
    }

    fn step(&mut self, delta: i64) {
        let Some(d) = self.anim_dim else { return };
        let Some(len) = self.cur().map(|v| v.dims[d].len as i64) else {
            return;
        };
        self.idx[d] = (self.idx[d] as i64 + delta).rem_euclid(len) as usize;
        self.request_slice();
    }

    fn animate(&mut self, ctx: &egui::Context) {
        if self.playing == 0 {
            return;
        }
        let delay = Duration::from_millis(self.delay_ms);
        let elapsed = self.last_step.elapsed();
        if self.pending.is_none() && elapsed >= delay {
            self.last_step = Instant::now();
            self.step(self.playing as i64);
        }
        ctx.request_repaint_after(delay.saturating_sub(elapsed).max(Duration::from_millis(5)));
    }

    fn save_png(&self) {
        let Some((key, s)) = &self.slice else { return };
        let name = format!("{}.png", self.vars()[key.var].path.replace('/', "_"));
        let Some(path) = rfd::FileDialog::new()
            .set_file_name(name)
            .add_filter("PNG", &["png"])
            .save_file()
        else {
            return;
        };
        let img = self.render_rgb(s);
        let scale = (512 / s.nx.max(s.ny)).max(1);
        let (w, h) = (s.nx * scale, s.ny * scale);
        let mut buf = vec![0u8; w * h * 3];
        for (k, px) in buf.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let c = img.pixels()[(k / w / scale) * s.nx + (k % w) / scale];
            px.copy_from_slice(&[c.r(), c.g(), c.b()]);
        }
        let res = std::fs::File::create(&path).map_err(|e| e.to_string()).and_then(|f| {
            let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w as u32, h as u32);
            enc.set_color(png::ColorType::Rgb);
            enc.write_header()
                .and_then(|mut wr| wr.write_image_data(&buf))
                .map_err(|e| e.to_string())
        });
        if let Err(e) = res {
            eprintln!("saving {}: {e}", path.display());
        }
    }

    // ---------------------------------------------------------------- UI

    fn header(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.set_min_height(30.0);
            if ui.button("📂 Open").on_hover_text("Open NetCDF files").clicked()
                && let Some(files) = rfd::FileDialog::new()
                    .add_filter("NetCDF", &["nc", "nc4", "cdf", "netcdf"])
                    .pick_files()
            {
                self.open(ui.ctx(), files);
            }
            if icon_toggle(ui, "☰", "Variable list (Tab)", self.show_sidebar) {
                self.show_sidebar = !self.show_sidebar;
            }
            ui.separator();
            if let Some(m) = &self.meta {
                let mut files = m
                    .paths
                    .first()
                    .and_then(|p| p.file_name())
                    .map(|f| f.to_string_lossy().into_owned())
                    .unwrap_or_default();
                if m.paths.len() > 1 {
                    files += &format!(" +{}", m.paths.len() - 1);
                }
                let all: Vec<String> = m.paths.iter().map(|p| p.display().to_string()).collect();
                ui.weak(files).on_hover_text(all.join("\n"));
                if let Some(v) = self.var.map(|v| &m.vars[v]) {
                    ui.weak("›");
                    ui.strong(v.title());
                    let dims: Vec<&str> = v.dims.iter().map(|d| d.name.as_str()).collect();
                    ui.weak(format!("({})", dims.join(", ")));
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if icon_button(ui, "❓", "Keyboard shortcuts (?)") {
                    self.show_help = !self.show_help;
                }
                let dark = ui.visuals().dark_mode;
                if icon_button(ui, if dark { "☀" } else { "🌙" }, "Switch light / dark theme") {
                    ui.ctx()
                        .set_theme(if dark { egui::Theme::Light } else { egui::Theme::Dark });
                }
                ui.add_enabled_ui(self.slice.is_some(), |ui| {
                    if icon_button(ui, "💾", "Save the current frame as PNG (Ctrl+S)") {
                        self.save_png();
                    }
                });
                ui.add_enabled_ui(self.meta.is_some(), |ui| {
                    if icon_toggle(ui, "ℹ", "File header (h)", self.show_info) {
                        self.show_info = !self.show_info;
                    }
                });
                if icon_toggle(ui, "🎨", "Display settings (d)", self.show_display) {
                    self.show_display = !self.show_display;
                }
            });
        });
    }

    fn display_panel(&mut self, ui: &mut egui::Ui) {
        let before = (self.cmap, self.invert, self.transform, self.interp, self.flip_y);
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            section(ui, "Colormap");
            let width = ui.available_width();
            egui::ComboBox::from_id_salt("cmap")
                .width(width)
                .height(420.0)
                .selected_text(&self.cmaps[self.cmap].name)
                .show_ui(ui, |ui| {
                    for (i, c) in self.cmaps.iter().enumerate() {
                        ui.horizontal(|ui| {
                            if swatch(ui, c, false, Vec2::new(64.0, 14.0)).clicked() {
                                self.cmap = i;
                            }
                            ui.selectable_value(&mut self.cmap, i, &c.name);
                        });
                    }
                });
            swatch(ui, &self.cmaps[self.cmap], self.invert, Vec2::new(width, 14.0));
            ui.checkbox(&mut self.invert, "Invert (i)");

            section(ui, "Scaling");
            ui.horizontal_wrapped(|ui| {
                for (k, t) in Transform::ALL.into_iter().enumerate() {
                    let short = t.label().split(' ').next().unwrap_or_default();
                    ui.selectable_value(&mut self.transform, t, short)
                        .on_hover_text(format!("{} ({})", t.label(), k + 1));
                }
            });

            section(ui, "Range");
            let mut mode = self.range_mode;
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut mode, RangeMode::Global, "Global")
                    .on_hover_text("Sampled over up to 10 frames");
                ui.selectable_value(&mut mode, RangeMode::Frame, "Frame")
                    .on_hover_text("Fitted to the current frame");
                ui.selectable_value(&mut mode, RangeMode::Manual, "Manual");
            });
            self.set_range_mode(mode);
            let speed = ((self.range.1 - self.range.0).abs() / 200.0).max(1e-9);
            let mut edited = false;
            egui::Grid::new("range").num_columns(2).show(ui, |ui| {
                for (name, v) in [("Min", &mut self.range.0), ("Max", &mut self.range.1)] {
                    ui.label(name);
                    let drag = egui::DragValue::new(v).speed(speed).custom_formatter(|v, _| fmt_num(v));
                    edited |= ui.add_sized([ui.available_width(), 20.0], drag).changed();
                    ui.end_row();
                }
            });
            if edited {
                self.range_mode = RangeMode::Manual;
                self.texture_dirty = true;
            }

            section(ui, "Image");
            ui.horizontal(|ui| {
                for m in Interp::ALL {
                    ui.selectable_value(&mut self.interp, m, m.label())
                        .on_hover_text("Interpolation of data values (s)");
                }
            });
            ui.checkbox(&mut self.flip_y, "Flip Y (f)");
        });
        if before != (self.cmap, self.invert, self.transform, self.interp, self.flip_y) {
            self.texture_dirty = true;
        }
    }

    /// Axis pickers and sliders for the free dimensions, except the animated one
    /// (that one lives in the transport bar).
    fn dim_strip(&mut self, ui: &mut egui::Ui) {
        let Some(meta) = self.meta.clone() else { return };
        let Some(vi) = self.var.map(|v| &meta.vars[v]) else {
            return;
        };
        if vi.dims.len() < 2 {
            return;
        }
        let mut axes = [self.x, self.y];
        let mut idx_changed = false;
        ui.horizontal_wrapped(|ui| {
            for (k, label) in ["X", "Y"].into_iter().enumerate() {
                ui.strong(label);
                let mut pick = axes[k];
                egui::ComboBox::from_id_salt(label)
                    .selected_text(&vi.dims[axes[k]].name)
                    .show_ui(ui, |ui| {
                        for (d, dim) in vi.dims.iter().enumerate() {
                            ui.selectable_value(&mut pick, d, format!("{}  ({})", dim.name, dim.len));
                        }
                    });
                // Picking the other axis' dimension swaps them.
                if pick == axes[1 - k] {
                    axes[1 - k] = axes[k];
                }
                axes[k] = pick;
            }
            for (d, dim) in vi.dims.iter().enumerate() {
                if d == self.x || d == self.y || Some(d) == self.anim_dim {
                    continue;
                }
                ui.separator();
                ui.strong(&dim.name);
                let mut i = self.idx[d];
                let r = ui.add(egui::Slider::new(&mut i, 0..=dim.len.saturating_sub(1)));
                wheel_step(ui, &r, &mut self.wheel_acc, &mut i, dim.len);
                if i != self.idx[d] {
                    self.idx[d] = i;
                    idx_changed = true;
                }
                ui.monospace(dim.label(self.idx[d]).trim_end());
            }
        });
        if axes != [self.x, self.y] {
            [self.x, self.y] = axes;
            self.probe = None;
            self.series = None;
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
            self.axes_changed();
        } else if idx_changed {
            self.request_slice();
        }
    }

    /// Media-player style controls for the animated dimension.
    fn transport(&mut self, ui: &mut egui::Ui) {
        let Some(vi) = self.cur().cloned() else { return };
        let Some(ad) = self.anim_dim else { return };
        let len = vi.dims[ad].len;
        let mut idx = self.idx[ad];
        ui.horizontal(|ui| {
            ui.set_min_height(30.0);
            if icon_button(ui, "⏮", "First frame") {
                self.playing = 0;
                idx = 0;
            }
            if icon_button(ui, "⏪", "Previous frame (←)") {
                self.playing = 0;
                idx = (idx + len - 1) % len;
            }
            let back = if self.playing == -1 { "⏸" } else { "⏴" };
            if icon_toggle(ui, back, "Play backwards (Shift+Space)", self.playing == -1) {
                self.playing = if self.playing == -1 { 0 } else { -1 };
            }
            let fwd = if self.playing == 1 { "⏸" } else { "⏵" };
            if icon_toggle(ui, fwd, "Play / pause (Space)", self.playing == 1) {
                self.playing = if self.playing == 1 { 0 } else { 1 };
            }
            if icon_button(ui, "⏩", "Next frame (→)") {
                self.playing = 0;
                idx = (idx + 1) % len;
            }
            if icon_button(ui, "⏭", "Last frame") {
                self.playing = 0;
                idx = len - 1;
            }
            ui.separator();

            let free: Vec<usize> = (0..vi.dims.len()).filter(|&d| d != self.x && d != self.y).collect();
            let mut anim = ad;
            if free.len() > 1 {
                egui::ComboBox::from_id_salt("anim_dim")
                    .selected_text(&vi.dims[ad].name)
                    .show_ui(ui, |ui| {
                        for &d in &free {
                            ui.selectable_value(&mut anim, d, &vi.dims[d].name);
                        }
                    })
                    .response
                    .on_hover_text("Dimension to animate");
            } else {
                ui.strong(&vi.dims[ad].name);
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let fps_text = |ms: u64| {
                    1000u64
                        .checked_div(ms)
                        .map_or("Max".to_string(), |f| format!("{f} fps"))
                };
                egui::ComboBox::from_id_salt("fps")
                    .width(70.0)
                    .selected_text(fps_text(self.delay_ms))
                    .show_ui(ui, |ui| {
                        for ms in [1000, 500, 200, 100, 67, 40, 0] {
                            ui.selectable_value(&mut self.delay_ms, ms, fps_text(ms));
                        }
                    })
                    .response
                    .on_hover_text("Playback speed");
                ui.monospace(format!("{}/{}", idx + 1, len));
                ui.strong(vi.dims[ad].label(idx).trim_end());
                ui.spacing_mut().slider_width = (ui.available_width() - 8.0).max(60.0);
                let r = ui.add(egui::Slider::new(&mut idx, 0..=len.saturating_sub(1)).show_value(false));
                if wheel_step(ui, &r, &mut self.wheel_acc, &mut idx, len) {
                    self.playing = 0;
                }
            });
            if anim != ad {
                self.anim_dim = Some(anim);
                self.series_dim = anim;
            }
        });
        if idx != self.idx[ad] {
            self.idx[ad] = idx;
            self.request_slice();
        }
    }

    fn var_list(&mut self, ui: &mut egui::Ui) {
        let Some(meta) = self.meta.clone() else { return };
        let vars = &meta.vars;
        let mut pick = None;
        let current = self.var;
        let item = |ui: &mut egui::Ui, i: usize, pick: &mut Option<usize>| {
            let v = &vars[i];
            if ui
                .selectable_label(current == Some(i), &v.path)
                .on_hover_text(v.title())
                .clicked()
            {
                *pick = Some(i);
            }
        };
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
        egui::ScrollArea::vertical().show(ui, |ui| {
            for (key, list) in &self.groups.data {
                egui::CollapsingHeader::new(key).default_open(true).show(ui, |ui| {
                    for &i in list {
                        item(ui, i, &mut pick);
                    }
                });
            }
            if !self.groups.other.is_empty() {
                // Starts open when the selection lives here (e.g. `-v lat`) or there is no data variable.
                let open = self.groups.data.is_empty() || current.is_some_and(|c| self.groups.other.contains(&c));
                egui::CollapsingHeader::new("Coordinates")
                    .default_open(open)
                    .show(ui, |ui| {
                        for &i in &self.groups.other {
                            item(ui, i, &mut pick);
                        }
                    });
            }
        });
        if let Some(i) = pick {
            self.select_var(i);
        }
    }

    fn image_view(&mut self, ui: &mut egui::Ui) {
        let Some((key, s)) = self.slice.clone() else {
            ui.centered_and_justified(|ui| {
                if self.pending.is_some() || (self.worker.is_some() && self.meta.is_none()) {
                    ui.spinner();
                } else {
                    ui.label("Open a NetCDF file (📂 Open or pass files on the command line)");
                }
            });
            return;
        };
        let Some(tex) = self.texture.clone() else { return };

        let bar_h = 36.0;
        let avail = ui.available_size() - Vec2::new(0.0, bar_h);
        let (resp, painter) = ui.allocate_painter(avail.max(Vec2::splat(10.0)), Sense::click_and_drag());
        let area = resp.rect;

        let aspect = s.nx as f32 / s.ny as f32;
        let fit = if area.width() / area.height() > aspect {
            Vec2::new(area.height() * aspect, area.height())
        } else {
            Vec2::new(area.width(), area.width() / aspect)
        };

        if resp.hovered() {
            let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            let factor = pinch * (scroll / 200.0).exp();
            if factor != 1.0
                && let Some(p) = resp.hover_pos()
            {
                let new_zoom = (self.zoom * factor).clamp(0.1, 200.0);
                let c = area.center() + self.pan;
                self.pan += (p - c) * (1.0 - new_zoom / self.zoom);
                self.zoom = new_zoom;
            }
        }
        if resp.dragged() {
            self.pan += resp.drag_delta();
        }
        if resp.double_clicked() {
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
        }

        let img_rect = Rect::from_center_size(area.center() + self.pan, fit * self.zoom);
        painter.rect_filled(area, 0.0, ui.visuals().extreme_bg_color);
        let full_uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        match self.interpolated_view(ui.ctx(), &s, img_rect, area) {
            Some((t, vis)) => painter.image(t, vis, full_uv, Color32::WHITE),
            None => painter
                .with_clip_rect(area)
                .image(tex.id(), img_rect, full_uv, Color32::WHITE),
        };
        if s.range().is_none() {
            let vi = &self.vars()[key.var];
            let at: Vec<String> = vi
                .dims
                .iter()
                .enumerate()
                .filter(|&(d, _)| d != key.x && d != key.y)
                .map(|(d, di)| format!("{} = {}", di.name, di.label(key.idx[d]).trim_end()))
                .collect();
            let msg = if at.is_empty() {
                "All values missing".to_string()
            } else {
                format!("All values missing at {}", at.join(", "))
            };
            let galley = painter.layout_no_wrap(msg, egui::FontId::proportional(16.0), Color32::WHITE);
            let r = Rect::from_center_size(area.center(), galley.size() + Vec2::new(24.0, 14.0));
            painter.rect_filled(r, 6.0, Color32::from_black_alpha(170));
            painter.galley(r.center() - galley.size() / 2.0, galley, Color32::WHITE);
        }

        let to_cell = |p: Pos2| -> Option<(usize, usize)> {
            if !img_rect.contains(p) {
                return None;
            }
            let u = (p - img_rect.min) / img_rect.size();
            let i = ((u.x * s.nx as f32) as usize).min(s.nx - 1);
            let row = ((u.y * s.ny as f32) as usize).min(s.ny - 1);
            let j = if self.flip_y { s.ny - 1 - row } else { row };
            Some((i, j))
        };
        let cell_center = |i: usize, j: usize| -> Pos2 {
            let row = if self.flip_y { s.ny - 1 - j } else { j };
            img_rect.min + Vec2::new((i as f32 + 0.5) / s.nx as f32, (row as f32 + 0.5) / s.ny as f32) * img_rect.size()
        };

        let vi = &self.vars()[key.var];
        let (dx, dy) = (&vi.dims[key.x], &vi.dims[key.y]);
        self.hover = resp
            .hover_pos()
            .and_then(to_cell)
            .map(|(i, j)| {
                let v = s.data[j * s.nx + i];
                let val = if v.is_nan() {
                    "missing".to_string()
                } else {
                    fmt_num(v as f64)
                };
                format!(
                    "{}={}  {}={}  →  {} = {}",
                    dx.name,
                    dx.label(i),
                    dy.name,
                    dy.label(j),
                    vi.path,
                    val
                )
            })
            .unwrap_or_default();

        if resp.clicked()
            && let Some((i, j)) = resp.interact_pointer_pos().and_then(to_cell)
        {
            self.probe = Some((i, j));
            self.request_probe();
        }
        if let Some((i, j)) = self.probe {
            let c = cell_center(i, j);
            painter
                .with_clip_rect(area)
                .circle_stroke(c, 5.0, (2.0, Color32::WHITE));
        }

        self.colorbar(ui, bar_h);
    }

    /// Texture of the visible part of `img_rect`, interpolated in data space at
    /// screen resolution, or `None` when the plain cell texture should be drawn
    /// (nearest mode, or cells no bigger than a screen pixel).
    fn interpolated_view(
        &mut self,
        ctx: &egui::Context,
        s: &Slice,
        img_rect: Rect,
        area: Rect,
    ) -> Option<(egui::TextureId, Rect)> {
        let ppp = ctx.pixels_per_point();
        let vis = img_rect.intersect(area);
        let cell = img_rect.size() * ppp / Vec2::new(s.nx as f32, s.ny as f32);
        if self.interp == Interp::Nearest || !vis.is_positive() || cell.max_elem() <= 1.0 {
            self.view_tex = None;
            return None;
        }
        if let Some((t, r, v)) = &self.view_tex
            && *r == img_rect
            && *v == vis
        {
            return Some((t.id(), vis));
        }
        const MAX_SIDE: f32 = 4096.0;
        let w = (vis.width() * ppp).round().clamp(1.0, MAX_SIDE) as usize;
        let h = (vis.height() * ppp).round().clamp(1.0, MAX_SIDE) as usize;
        let img = self.render_view(s, img_rect, vis, w, h);
        match &mut self.view_tex {
            Some((t, r, v)) => {
                t.set(img, TextureOptions::NEAREST);
                (*r, *v) = (img_rect, vis);
            }
            None => {
                let t = ctx.load_texture("field-view", img, TextureOptions::NEAREST);
                self.view_tex = Some((t, img_rect, vis));
            }
        }
        self.view_tex.as_ref().map(|(t, _, _)| (t.id(), vis))
    }

    fn render_view(&self, s: &Slice, img_rect: Rect, vis: Rect, w: usize, h: usize) -> ColorImage {
        let m = self.mapper();
        let field = Field {
            data: &s.data,
            nx: s.nx,
            ny: s.ny,
        };
        let (mode, flip) = (self.interp, self.flip_y);
        // Output pixel centre -> continuous cell-centre coordinates.
        let sx = s.nx as f32 / img_rect.width();
        let sy = s.ny as f32 / img_rect.height();
        let x_of = |px: usize| (vis.left() - img_rect.left() + (px as f32 + 0.5) * vis.width() / w as f32) * sx - 0.5;
        let y_of = |py: usize| {
            let r = (vis.top() - img_rect.top() + (py as f32 + 0.5) * vis.height() / h as f32) * sy - 0.5;
            if flip { s.ny as f32 - 1.0 - r } else { r }
        };
        let xs: Vec<f32> = (0..w).map(x_of).collect();
        let mut px = vec![Color32::BLACK; w * h];
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
        let rows_per = h.div_ceil(threads).max(1);
        std::thread::scope(|sc| {
            for (c, chunk) in px.chunks_mut(rows_per * w).enumerate() {
                let (m, field, xs, y_of) = (&m, &field, &xs, &y_of);
                sc.spawn(move || {
                    for (k, row) in chunk.chunks_mut(w).enumerate() {
                        let y = y_of(c * rows_per + k);
                        for (p, &x) in row.iter_mut().zip(xs) {
                            let [r, g, b] = m.color(field.sample(x, y, mode));
                            *p = Color32::from_rgb(r, g, b);
                        }
                    }
                });
            }
        });
        ColorImage::new([w, h], px)
    }

    fn request_probe(&self) {
        let (Some((i, j)), Some(var)) = (self.probe, self.var) else {
            return;
        };
        let mut idx = self.idx.clone();
        idx[self.x] = i;
        idx[self.y] = j;
        self.request_series(var, self.series_dim, idx);
    }

    fn colorbar(&self, ui: &mut egui::Ui, h: f32) {
        let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), h), Sense::hover());
        let bar = Rect::from_min_size(rect.min + Vec2::new(60.0, 4.0), Vec2::new(rect.width() - 120.0, 14.0));
        let painter = ui.painter_at(rect);
        let m = self.mapper();
        let n = 128;
        for k in 0..n {
            let t = k as f64 / (n - 1) as f64;
            let v = m.min + t * (m.max - m.min);
            let [r, g, b] = m.color(v as f32);
            let x0 = bar.left() + bar.width() * k as f32 / n as f32;
            let x1 = bar.left() + bar.width() * (k + 1) as f32 / n as f32 + 0.5;
            painter.rect_filled(
                Rect::from_x_y_ranges(x0..=x1, bar.y_range()),
                0.0,
                Color32::from_rgb(r, g, b),
            );
        }
        let font = egui::FontId::proportional(12.0);
        let col = ui.visuals().text_color();
        let ty = bar.bottom() + 2.0;
        painter.text(
            Pos2::new(bar.left(), ty),
            egui::Align2::LEFT_TOP,
            fmt_num(m.min),
            font.clone(),
            col,
        );
        painter.text(
            Pos2::new(bar.center().x, ty),
            egui::Align2::CENTER_TOP,
            fmt_num((m.min + m.max) / 2.0),
            font.clone(),
            col,
        );
        painter.text(
            Pos2::new(bar.right(), ty),
            egui::Align2::RIGHT_TOP,
            fmt_num(m.max),
            font,
            col,
        );
    }

    fn plot_panel(&mut self, ui: &mut egui::Ui) {
        let Some(series) = &self.series else { return };
        let Some(vi) = self.meta.as_ref().and_then(|m| m.vars.get(series.var)) else {
            return;
        };
        let dim = &vi.dims[series.dim];
        let mut choose = None;
        ui.horizontal(|ui| {
            ui.strong(format!("{} along {}", vi.path, dim.name));
            if vi.dims.len() > 1 {
                ui.label("profile dim:");
                for (d, di) in vi.dims.iter().enumerate() {
                    if ui.selectable_label(series.dim == d, &di.name).clicked() && series.dim != d {
                        choose = Some(d);
                    }
                }
            }
            let fixed: Vec<String> = vi
                .dims
                .iter()
                .enumerate()
                .filter(|&(d, _)| d != series.dim)
                .map(|(d, di)| format!("{}={}", di.name, di.label(series.idx[d])))
                .collect();
            ui.weak(fixed.join("  "));
            if series.data.iter().all(|v| v.is_nan()) {
                ui.colored_label(Color32::YELLOW, "(all values missing)");
            }
        });
        let pts: Vec<[f64; 2]> = series
            .data
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, &v)| [dim.value(i), v as f64])
            .collect();
        let time = dim.time.clone();
        let mut plot = Plot::new("series").allow_scroll(false);
        if let Some(t) = time {
            plot = plot.x_axis_formatter(move |mark, _| t.format(mark.value));
        }
        plot.show(ui, |p| p.line(Line::new(vi.path.clone(), pts)));
        if let Some(d) = choose {
            self.series_dim = d;
            if self.wanted_key().is_none() {
                self.request_series(series.var, d, series.idx.clone());
            } else {
                self.request_probe();
            }
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.ui_root(ui);
    }
}

impl App {
    /// The whole window, for either renderer (OpenGL through eframe, or the CPU one in `soft`).
    pub fn ui_root(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.poll_worker();
        self.handle_keys(&ctx);
        self.animate(&ctx);
        self.update_texture(&ctx);
        self.update_title(&ctx);

        egui::Panel::top("header").show(ui, |ui| self.header(ui));
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.horizontal(|ui| {
                if let Some(e) = &self.error {
                    ui.colored_label(ui.visuals().error_fg_color, e);
                } else {
                    ui.monospace(&self.hover);
                }
            });
        });
        if self.show_sidebar {
            egui::Panel::left("vars")
                .resizable(true)
                .default_size(220.0)
                .min_size(160.0)
                .show(ui, |ui| self.var_list(ui));
        }
        if self.show_display && self.meta.is_some() {
            egui::Panel::right("display")
                .resizable(false)
                .exact_size(220.0)
                .show(ui, |ui| self.display_panel(ui));
        }

        let one_d = self.cur().is_some_and(|v| v.dims.len() == 1);
        if self.series.is_some() && !one_d {
            egui::Panel::bottom("plot")
                .resizable(true)
                .default_size(220.0)
                .show(ui, |ui| self.plot_panel(ui));
        }
        if self.anim_dim.is_some() {
            egui::Panel::bottom("transport").show(ui, |ui| self.transport(ui));
        }
        egui::CentralPanel::default().show(ui, |ui| {
            self.dim_strip(ui);
            if one_d {
                self.plot_panel(ui);
            } else {
                self.image_view(ui);
            }
        });

        if self.show_info
            && let Some(meta) = self.meta.clone()
        {
            egui::Window::new("File info")
                .open(&mut self.show_info)
                .default_size([600.0, 500.0])
                .show(&ctx, |ui| {
                    egui::ScrollArea::both().show(ui, |ui| ui.monospace(meta.header.as_str()));
                });
        }
        if self.show_help {
            egui::Window::new("Keyboard shortcuts")
                .open(&mut self.show_help)
                .resizable(false)
                .collapsible(false)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(&ctx, |ui| {
                    egui::Grid::new("keys")
                        .num_columns(2)
                        .spacing([24.0, 6.0])
                        .show(ui, |ui| {
                            for (k, what) in SHORTCUTS {
                                ui.strong(*k);
                                ui.label(*what);
                                ui.end_row();
                            }
                        });
                });
        }
    }
}

impl App {
    /// Window title: file, variable and current frame, so several windows are
    /// easy to tell apart in the taskbar.
    fn update_title(&mut self, ctx: &egui::Context) {
        let mut title = String::from("ncview-rs");
        if let Some(m) = &self.meta {
            if let Some(f) = m.paths.first().and_then(|p| p.file_name()) {
                title = format!("{} - ncview-rs", f.to_string_lossy());
            }
            if let Some(v) = self.var.map(|v| &m.vars[v]) {
                let mut at: Vec<String> = vec![];
                for (d, di) in v.dims.iter().enumerate() {
                    if d != self.x && d != self.y && v.dims.len() > 1 {
                        at.push(format!("{} = {}", di.name, di.label(self.idx[d]).trim_end()));
                    }
                }
                let at = if at.is_empty() {
                    String::new()
                } else {
                    format!(" [{}]", at.join(", "))
                };
                title = format!("{}{at} - {title}", v.path);
            }
        }
        if title != self.title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.title = title;
        }
    }

    /// Second free (non-display) dimension, stepped with ↑/↓.
    fn level_dim(&self) -> Option<usize> {
        let v = self.cur()?;
        (0..v.dims.len()).find(|&d| d != self.x && d != self.y && Some(d) != self.anim_dim)
    }

    fn step_level(&mut self, delta: i64) {
        let Some(d) = self.level_dim() else { return };
        let Some(len) = self.cur().map(|v| v.dims[d].len as i64) else {
            return;
        };
        self.idx[d] = (self.idx[d] as i64 + delta).rem_euclid(len) as usize;
        self.request_slice();
    }

    fn step_var(&mut self, delta: i64) {
        let order = self.groups.data_order();
        if order.is_empty() {
            return;
        }
        let pos = self.var.and_then(|v| order.iter().position(|&i| i == v));
        let next = match pos {
            Some(p) => order[(p as i64 + delta).rem_euclid(order.len() as i64) as usize],
            None => order[0],
        };
        self.select_var(next);
    }

    fn zoom_by(&mut self, factor: f32) {
        let z = (self.zoom * factor).clamp(0.1, 200.0);
        self.pan *= z / self.zoom;
        self.zoom = z;
    }

    fn handle_keys(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let (keys, text, mods) = ctx.input(|i| {
            let keys: Vec<egui::Key> = i
                .events
                .iter()
                .filter_map(|e| match e {
                    egui::Event::Key { key, pressed: true, .. } => Some(*key),
                    _ => None,
                })
                .collect();
            let text: String = i
                .events
                .iter()
                .filter_map(|e| match e {
                    egui::Event::Text(t) => Some(t.as_str()),
                    _ => None,
                })
                .collect();
            (keys, text, i.modifiers)
        });

        for key in keys {
            use egui::Key;
            match key {
                Key::ArrowLeft | Key::ArrowRight => {
                    self.playing = 0;
                    self.step(if key == Key::ArrowLeft { -1 } else { 1 });
                }
                // Up moves to the next index, like a spin box.
                Key::ArrowUp => self.step_level(1),
                Key::ArrowDown => self.step_level(-1),
                Key::Space => {
                    let dir = if mods.shift { -1 } else { 1 };
                    self.playing = if self.playing == dir { 0 } else { dir };
                }
                Key::Tab => self.show_sidebar = !self.show_sidebar,
                Key::F1 => self.show_help = !self.show_help,
                Key::S if mods.command => self.save_png(),
                Key::Escape if self.show_help || self.show_info => {
                    self.show_help = false;
                    self.show_info = false;
                }
                Key::Escape => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
                _ => {}
            }
        }
        if mods.command {
            return; // Ctrl+<letter> is a shortcut, not text.
        }
        let before = (self.cmap, self.invert, self.transform, self.interp, self.flip_y);
        for c in text.chars() {
            match c {
                '[' => self.step_var(-1),
                ']' => self.step_var(1),
                'c' => self.cmap = (self.cmap + 1) % self.cmaps.len(),
                'C' => self.cmap = (self.cmap + self.cmaps.len() - 1) % self.cmaps.len(),
                'i' => self.invert = !self.invert,
                'r' => self.set_range_mode(match self.range_mode {
                    RangeMode::Global => RangeMode::Frame,
                    RangeMode::Frame => RangeMode::Manual,
                    RangeMode::Manual => RangeMode::Global,
                }),
                '1'..='4' => self.transform = Transform::ALL[c as usize - '1' as usize],
                'f' => self.flip_y = !self.flip_y,
                's' => self.interp = self.interp.next(),
                '+' | '=' => self.zoom_by(1.25),
                '-' => self.zoom_by(0.8),
                '0' => {
                    self.zoom = 1.0;
                    self.pan = Vec2::ZERO;
                }
                'h' => self.show_info = !self.show_info,
                'd' => self.show_display = !self.show_display,
                '?' => self.show_help = !self.show_help,
                'q' => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
                _ => {}
            }
        }
        if before != (self.cmap, self.invert, self.transform, self.interp, self.flip_y) {
            self.texture_dirty = true;
        }
    }
}

fn icon_button(ui: &mut egui::Ui, icon: &str, tip: &str) -> bool {
    icon_toggle(ui, icon, tip, false)
}

/// A square, frameless icon button; `on` draws it highlighted.
fn icon_toggle(ui: &mut egui::Ui, icon: &str, tip: &str, on: bool) -> bool {
    let text = egui::RichText::new(icon).size(16.0);
    ui.add(egui::Button::selectable(on, text).min_size(Vec2::splat(28.0)))
        .on_hover_text(tip)
        .clicked()
}

fn section(ui: &mut egui::Ui, title: &str) {
    ui.add_space(10.0);
    ui.label(egui::RichText::new(title.to_uppercase()).small().strong().weak());
    ui.add_space(2.0);
}

/// The colormap as a horizontal gradient.
fn swatch(ui: &mut egui::Ui, c: &Colormap, invert: bool, size: Vec2) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let painter = ui.painter_at(rect);
    let n = c.colors.len().clamp(1, 64);
    for k in 0..n {
        let t = k as f32 / (n.max(2) - 1) as f32;
        let t = if invert { 1.0 - t } else { t };
        let [r, g, b] = c.colors[((t * (c.colors.len() - 1) as f32).round() as usize).min(c.colors.len() - 1)];
        let x0 = rect.left() + rect.width() * k as f32 / n as f32;
        let x1 = rect.left() + rect.width() * (k + 1) as f32 / n as f32 + 0.5;
        painter.rect_filled(
            Rect::from_x_y_ranges(x0..=x1, rect.y_range()),
            0.0,
            Color32::from_rgb(r, g, b),
        );
    }
    painter.rect_stroke(
        rect,
        2.0,
        ui.visuals().widgets.noninteractive.bg_stroke,
        egui::StrokeKind::Inside,
    );
    resp
}

/// Touchpad scroll distance (points) per slider step.
const WHEEL_POINTS_PER_STEP: f32 = 24.0;

/// Steps an index slider with the mouse wheel while the pointer is over it:
/// scrolling up or right moves forwards. Returns whether `idx` changed.
fn wheel_step(ui: &egui::Ui, resp: &egui::Response, acc: &mut f32, idx: &mut usize, len: usize) -> bool {
    if !resp.contains_pointer() || len == 0 {
        return false;
    }
    let events = ui.input(|i| i.events.clone());
    let mut steps = 0;
    for e in &events {
        if let egui::Event::MouseWheel { unit, delta, .. } = e {
            steps += wheel_steps(*unit, *delta, acc);
        }
    }
    if steps == 0 {
        return false;
    }
    let new = (*idx as i64 + steps).clamp(0, len as i64 - 1) as usize;
    let changed = new != *idx;
    *idx = new;
    changed
}

/// Whole steps for one wheel event. Notched wheels step once per line; smooth
/// (point) scrolling is accumulated in `acc`.
fn wheel_steps(unit: egui::MouseWheelUnit, delta: Vec2, acc: &mut f32) -> i64 {
    let d = delta.y + delta.x;
    match unit {
        egui::MouseWheelUnit::Line | egui::MouseWheelUnit::Page => {
            *acc = 0.0;
            if d == 0.0 {
                0
            } else {
                d.signum() as i64 * (d.abs().round() as i64).max(1)
            }
        }
        egui::MouseWheelUnit::Point => {
            *acc += d;
            let n = (*acc / WHEEL_POINTS_PER_STEP).trunc();
            *acc -= n * WHEEL_POINTS_PER_STEP;
            n as i64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::MouseWheelUnit::{Line, Point};

    #[test]
    fn wheel_lines_step_once_per_notch() {
        let mut acc = 0.0;
        assert_eq!(wheel_steps(Line, Vec2::new(0.0, 1.0), &mut acc), 1);
        assert_eq!(wheel_steps(Line, Vec2::new(0.0, -2.0), &mut acc), -2);
        assert_eq!(wheel_steps(Line, Vec2::new(0.0, 0.3), &mut acc), 1);
    }

    #[test]
    fn touchpad_scroll_accumulates() {
        let mut acc = 0.0;
        let mut total = 0;
        for _ in 0..10 {
            total += wheel_steps(Point, Vec2::new(0.0, 6.0), &mut acc);
        }
        assert_eq!(total, 2); // 60 points
        for _ in 0..10 {
            total += wheel_steps(Point, Vec2::new(0.0, -6.0), &mut acc);
        }
        assert_eq!(total, 0);
    }
}
