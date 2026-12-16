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
    data::{Slice, VarInfo, fmt_num},
    worker::{Meta, Request, Response, SliceKey, Worker},
};

const CACHE_BYTES: usize = 256 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum RangeMode {
    Global,
    Frame,
    Manual,
}

pub struct Options {
    pub paths: Vec<PathBuf>,
    pub var: Option<String>,
    pub colormaps: Vec<Colormap>,
    pub colormap: Option<String>,
}

struct Series {
    var: usize,
    dim: usize,
    idx: Vec<usize>,
    data: Vec<f32>,
}

pub struct App {
    worker: Option<Worker>,
    meta: Option<Meta>,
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
    smooth: bool,
    flip_y: bool,

    slice: Option<(SliceKey, Arc<Slice>)>,
    pending: Option<SliceKey>,
    cache: HashMap<SliceKey, Arc<Slice>>,
    cache_order: VecDeque<SliceKey>,
    texture: Option<TextureHandle>,
    texture_dirty: bool,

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
}

impl App {
    pub fn new(ctx: &egui::Context, opts: Options) -> Self {
        let cmap = opts
            .colormap
            .and_then(|n| opts.colormaps.iter().position(|c| c.name == n))
            .unwrap_or(0);
        let mut app = Self {
            worker: None,
            meta: None,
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
            smooth: false,
            flip_y: true,
            slice: None,
            pending: None,
            cache: HashMap::new(),
            cache_order: VecDeque::new(),
            texture: None,
            texture_dirty: false,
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
        };
        if !opts.paths.is_empty() {
            app.open(ctx, opts.paths);
        }
        app
    }

    fn open(&mut self, ctx: &egui::Context, paths: Vec<PathBuf>) {
        self.meta = None;
        self.var = None;
        self.slice = None;
        self.pending = None;
        self.texture = None;
        self.series = None;
        self.cache.clear();
        self.cache_order.clear();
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
        if nd >= 2 && self.range_mode == RangeMode::Global {
            self.send(Request::Scan {
                var: v,
                x: self.x,
                y: self.y,
            });
        }
        self.request_slice();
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
        if (self.range_mode == RangeMode::Frame || self.slice.is_none() && self.range_mode != RangeMode::Manual)
            && let Some(r) = s.range()
        {
            self.range = r;
        }
        self.slice = Some((key, s));
        self.texture_dirty = true;
    }

    fn cache_insert(&mut self, key: SliceKey, s: Arc<Slice>) {
        let bytes = |s: &Slice| s.data.len() * 4;
        let mut total: usize = self.cache.values().map(|s| bytes(s)).sum::<usize>() + bytes(&s);
        while total > CACHE_BYTES {
            let Some(old) = self.cache_order.pop_front() else { break };
            if let Some(o) = self.cache.remove(&old) {
                total -= bytes(&o);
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
                        .or_else(|| meta.vars.iter().position(|v| v.dims.len() >= 2))
                        .or_else(|| meta.vars.iter().position(|v| !is_coord(v)))
                        .or_else(|| (!meta.vars.is_empty()).then_some(0));
                    self.meta = Some(meta);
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
            missing: [0, 0, 0],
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
        let opts = if self.smooth {
            TextureOptions::LINEAR
        } else {
            TextureOptions::NEAREST
        };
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

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            if ui.button("📂 Open…").clicked()
                && let Some(files) = rfd::FileDialog::new()
                    .add_filter("NetCDF", &["nc", "nc4", "cdf", "netcdf"])
                    .pick_files()
            {
                self.open(ui.ctx(), files);
            }
            ui.separator();
            let has_anim = self.anim_dim.is_some();
            ui.add_enabled_ui(has_anim, |ui| {
                if ui.button("⏮").on_hover_text("First frame").clicked()
                    && let Some(d) = self.anim_dim
                {
                    self.idx[d] = 0;
                    self.request_slice();
                }
                if ui.button("◀◀").on_hover_text("Play backwards").clicked() {
                    self.playing = -1;
                }
                if ui.button("◀").on_hover_text("Step back").clicked() {
                    self.playing = 0;
                    self.step(-1);
                }
                if ui.button("⏸").on_hover_text("Pause").clicked() {
                    self.playing = 0;
                }
                if ui.button("▶").on_hover_text("Step forward").clicked() {
                    self.playing = 0;
                    self.step(1);
                }
                if ui.button("▶▶").on_hover_text("Play").clicked() {
                    self.playing = 1;
                }
                ui.add(
                    egui::Slider::new(&mut self.delay_ms, 0..=1000)
                        .suffix(" ms")
                        .text("delay"),
                );
            });
            ui.separator();

            let before = (self.cmap, self.invert, self.transform, self.smooth, self.flip_y);
            egui::ComboBox::from_id_salt("cmap")
                .selected_text(&self.cmaps[self.cmap].name)
                .show_ui(ui, |ui| {
                    for (i, c) in self.cmaps.iter().enumerate() {
                        ui.selectable_value(&mut self.cmap, i, &c.name);
                    }
                });
            ui.checkbox(&mut self.invert, "Invert");
            egui::ComboBox::from_id_salt("xform")
                .selected_text(self.transform.label())
                .show_ui(ui, |ui| {
                    for t in Transform::ALL {
                        ui.selectable_value(&mut self.transform, t, t.label());
                    }
                });
            ui.checkbox(&mut self.smooth, "Smooth");
            ui.checkbox(&mut self.flip_y, "Flip Y");
            if before != (self.cmap, self.invert, self.transform, self.smooth, self.flip_y) {
                self.texture_dirty = true;
            }
            ui.separator();

            ui.label("Range:");
            let prev_mode = self.range_mode;
            egui::ComboBox::from_id_salt("rmode")
                .selected_text(match self.range_mode {
                    RangeMode::Global => "Global",
                    RangeMode::Frame => "Per frame",
                    RangeMode::Manual => "Manual",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.range_mode, RangeMode::Global, "Global")
                        .on_hover_text("Sampled over up to 10 frames");
                    ui.selectable_value(&mut self.range_mode, RangeMode::Frame, "Per frame");
                    ui.selectable_value(&mut self.range_mode, RangeMode::Manual, "Manual");
                });
            if prev_mode != self.range_mode {
                match self.range_mode {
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
            let speed = ((self.range.1 - self.range.0).abs() / 200.0).max(1e-9);
            let r0 = ui.add(
                egui::DragValue::new(&mut self.range.0)
                    .speed(speed)
                    .custom_formatter(|v, _| fmt_num(v)),
            );
            ui.label("to");
            let r1 = ui.add(
                egui::DragValue::new(&mut self.range.1)
                    .speed(speed)
                    .custom_formatter(|v, _| fmt_num(v)),
            );
            if r0.changed() || r1.changed() {
                self.range_mode = RangeMode::Manual;
                self.texture_dirty = true;
            }
            ui.separator();
            if ui.button("ℹ Info").clicked() {
                self.show_info = !self.show_info;
            }
            if ui
                .add_enabled(self.slice.is_some(), egui::Button::new("💾 PNG"))
                .clicked()
            {
                self.save_png();
            }
        });
    }

    fn var_list(&mut self, ui: &mut egui::Ui) {
        let mut groups: Vec<(String, Vec<usize>)> = vec![];
        for (i, v) in self.vars().iter().enumerate() {
            let key = v.dims.iter().map(|d| d.name.as_str()).collect::<Vec<_>>().join(" × ");
            match groups.iter_mut().find(|(k, _)| *k == key) {
                Some((_, list)) => list.push(i),
                None => groups.push((key, vec![i])),
            }
        }
        let mut pick = None;
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
        egui::ScrollArea::vertical().show(ui, |ui| {
            for (key, list) in &groups {
                egui::CollapsingHeader::new(key).default_open(true).show(ui, |ui| {
                    for &i in list {
                        let v = &self.vars()[i];
                        let r = ui.selectable_label(self.var == Some(i), &v.path);
                        if r.on_hover_text(v.title()).clicked() {
                            pick = Some(i);
                        }
                    }
                });
            }
        });
        if let Some(i) = pick {
            self.select_var(i);
        }
    }

    fn dim_controls(&mut self, ui: &mut egui::Ui) {
        let Some(vi) = self.cur().cloned() else { return };
        ui.heading(vi.title());
        if vi.dims.len() < 2 {
            return;
        }
        let mut axes = (self.x, self.y);
        let mut idx_changed = false;
        egui::Grid::new("dims").num_columns(4).striped(true).show(ui, |ui| {
            ui.strong("Dim");
            ui.strong("Size");
            ui.strong("Axis");
            ui.strong("Value");
            ui.end_row();
            for (d, dim) in vi.dims.iter().enumerate() {
                ui.label(&dim.name);
                ui.label(dim.len.to_string());
                ui.horizontal(|ui| {
                    if ui.selectable_label(axes.0 == d, "X").clicked() && axes.1 != d {
                        axes.0 = d;
                    }
                    if ui.selectable_label(axes.1 == d, "Y").clicked() && axes.0 != d {
                        axes.1 = d;
                    }
                });
                if d == self.x || d == self.y {
                    ui.label(format!("{} … {}", dim.label(0), dim.label(dim.len - 1)));
                } else {
                    ui.horizontal(|ui| {
                        let mut i = self.idx[d];
                        let r = ui.add(egui::Slider::new(&mut i, 0..=dim.len.saturating_sub(1)).show_value(true));
                        if r.changed() {
                            self.idx[d] = i;
                            idx_changed = true;
                        }
                        ui.label(dim.label(self.idx[d]));
                        if self.anim_dim == Some(d) {
                            ui.label("⟲");
                        } else if ui.small_button("animate").clicked() {
                            self.anim_dim = Some(d);
                            self.series_dim = d;
                        }
                    });
                }
                ui.end_row();
            }
        });
        if axes != (self.x, self.y) {
            (self.x, self.y) = axes;
            self.probe = None;
            self.series = None;
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
            self.axes_changed();
        } else if idx_changed {
            self.request_slice();
        }
    }

    fn image_view(&mut self, ui: &mut egui::Ui) {
        let Some((key, s)) = self.slice.clone() else {
            ui.centered_and_justified(|ui| {
                if self.pending.is_some() || (self.worker.is_some() && self.meta.is_none()) {
                    ui.spinner();
                } else {
                    ui.label("Open a NetCDF file (📂 Open… or pass files on the command line)");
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
        painter.rect_filled(area, 0.0, Color32::from_gray(30));
        painter.with_clip_rect(area).image(
            tex.id(),
            img_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );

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
        let Some(vi) = self.vars().get(series.var) else { return };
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

fn is_coord(v: &VarInfo) -> bool {
    v.dims.len() == 1 && v.dims[0].name == v.path
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_worker();
        self.handle_keys(&ctx);
        self.animate(&ctx);
        self.update_texture(&ctx);

        egui::Panel::top("toolbar").show(ui, |ui| self.toolbar(ui));
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.horizontal(|ui| {
                if let Some(e) = &self.error {
                    ui.colored_label(Color32::LIGHT_RED, e);
                } else if let Some(m) = &self.meta {
                    let files = m
                        .paths
                        .iter()
                        .filter_map(|p| p.file_name())
                        .map(|f| f.to_string_lossy())
                        .collect::<Vec<_>>();
                    ui.weak(files.join(", "));
                    ui.separator();
                    ui.monospace(&self.hover);
                }
            });
        });
        egui::Panel::left("vars")
            .resizable(true)
            .default_size(220.0)
            .min_size(160.0)
            .show(ui, |ui| self.var_list(ui));

        let one_d = self.cur().is_some_and(|v| v.dims.len() == 1);
        if self.series.is_some() && !one_d {
            egui::Panel::bottom("plot")
                .resizable(true)
                .default_size(220.0)
                .show(ui, |ui| self.plot_panel(ui));
        }
        egui::CentralPanel::default().show(ui, |ui| {
            self.dim_controls(ui);
            ui.separator();
            if one_d {
                self.plot_panel(ui);
            } else {
                self.image_view(ui);
            }
        });

        if self.show_info {
            let header = self.meta.as_ref().map(|m| m.header.clone()).unwrap_or_default();
            egui::Window::new("File info")
                .open(&mut self.show_info)
                .default_size([600.0, 500.0])
                .show(&ctx, |ui| {
                    egui::ScrollArea::both().show(ui, |ui| ui.monospace(header));
                });
        }
    }
}

impl App {
    fn handle_keys(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let (space, left, right) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::Space),
                i.key_pressed(egui::Key::ArrowLeft),
                i.key_pressed(egui::Key::ArrowRight),
            )
        });
        if space {
            self.playing = if self.playing == 0 { 1 } else { 0 };
        }
        if left {
            self.playing = 0;
            self.step(-1);
        }
        if right {
            self.playing = 0;
            self.step(1);
        }
    }
}
