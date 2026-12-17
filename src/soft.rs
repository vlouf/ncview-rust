//! CPU renderer: egui is rasterised into a plain pixel buffer and sent to the
//! window without OpenGL. This is what runs over `ssh -X`, where remote GLX is
//! usually unavailable, and on machines without a working GL driver.
//!
//! On X11 the frame goes out with plain `PutImage` requests covering only the
//! rows that changed, so hovering or stepping a slider sends a few kilobytes
//! instead of the whole window. Elsewhere (Windows, Wayland, macOS) it is
//! presented through `softbuffer`.

use std::{
    collections::HashMap,
    num::NonZeroU32,
    rc::Rc,
    time::{Duration, Instant},
};

use eframe::egui::{
    self, Color32, TextureFilter, TextureId, ViewportCommand, ViewportId,
    epaint::{ImageData, ImageDelta, Mesh, Primitive},
};
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    window::{Window, WindowId},
};

use crate::app::App;

/// Background behind everything, before egui paints its panels.
const CLEAR: u32 = 0x00_20_20_20;

/// Wakes the event loop when egui (or the I/O thread) asks for a repaint.
struct Wake(Instant);

pub fn run(title: &str, size: [f32; 2], make_app: impl FnOnce(&egui::Context) -> App) -> Result<(), String> {
    let event_loop = EventLoop::<Wake>::with_user_event()
        .build()
        .map_err(|e| e.to_string())?;
    let ctx = egui::Context::default();
    let proxy = event_loop.create_proxy();
    ctx.set_request_repaint_callback(move |info| {
        let _ = proxy.send_event(Wake(Instant::now() + info.delay));
    });
    let app = make_app(&ctx);
    let mut runner = Runner {
        ctx,
        app,
        title: title.to_string(),
        size,
        gfx: None,
        textures: HashMap::new(),
        frame: Frame::default(),
        next_repaint: None,
        error: None,
    };
    event_loop.run_app(&mut runner).map_err(|e| e.to_string())?;
    runner.error.map_or(Ok(()), Err)
}

struct Gfx {
    window: Rc<Window>,
    state: egui_winit::State,
    presenter: Presenter,
    /// The next present must cover the whole window (new size, exposed, …).
    full: bool,
}

struct Runner {
    ctx: egui::Context,
    app: App,
    title: String,
    size: [f32; 2],
    gfx: Option<Gfx>,
    textures: HashMap<TextureId, Texture>,
    frame: Frame,
    next_repaint: Option<Instant>,
    error: Option<String>,
}

impl Runner {
    fn schedule(&mut self, at: Instant) {
        self.next_repaint = Some(self.next_repaint.map_or(at, |t| t.min(at)));
    }

    fn paint(&mut self, event_loop: &ActiveEventLoop) {
        let Some(gfx) = &mut self.gfx else { return };
        let t0 = Instant::now();
        let raw = gfx.state.take_egui_input(&gfx.window);
        let app = &mut self.app;
        let mut out = self.ctx.run_ui(raw, |ui| app.ui_root(ui));
        let set = std::mem::take(&mut out.textures_delta.set);
        let free = std::mem::take(&mut out.textures_delta.free);
        gfx.state.handle_platform_output(&gfx.window, out.platform_output);

        for (id, deltas) in set {
            for delta in deltas {
                set_texture(&mut self.textures, id, delta);
            }
        }
        let ppp = out.pixels_per_point;
        let t1 = Instant::now();
        let prims = self.ctx.tessellate(out.shapes, ppp);

        let size = gfx.window.inner_size();
        let (w, h) = (size.width as usize, size.height as usize);
        if w > 0 && h > 0 {
            let resized = self.frame.begin(w, h);
            for p in &prims {
                let clip = p.clip_rect;
                let clip = [
                    (clip.min.x * ppp).round().clamp(0.0, w as f32) as usize,
                    (clip.min.y * ppp).round().clamp(0.0, h as f32) as usize,
                    (clip.max.x * ppp).round().clamp(0.0, w as f32) as usize,
                    (clip.max.y * ppp).round().clamp(0.0, h as f32) as usize,
                ];
                match &p.primitive {
                    Primitive::Mesh(mesh) => {
                        if let Some(tex) = self.textures.get(&mesh.texture_id) {
                            draw_mesh(&mut self.frame.pixels, w, clip, mesh, tex, ppp);
                        }
                    }
                    Primitive::Clear(r) => {
                        let x0 = ((r.min.x * ppp).round().max(0.0) as usize).max(clip[0]);
                        let y0 = ((r.min.y * ppp).round().max(0.0) as usize).max(clip[1]);
                        let x1 = ((r.max.x * ppp).round().max(0.0) as usize).min(clip[2]);
                        let y1 = ((r.max.y * ppp).round().max(0.0) as usize).min(clip[3]);
                        for y in y0..y1.max(y0) {
                            self.frame.pixels[y * w + x0..y * w + x1.max(x0)].fill(CLEAR);
                        }
                    }
                    Primitive::Callback(_) => {}
                }
            }
            let t2 = Instant::now();
            let damage = if gfx.full || resized {
                vec![DamageRect { x: 0, y: 0, w, h }]
            } else {
                self.frame.damage()
            };
            if !damage.is_empty()
                && let Err(e) = gfx.presenter.present(&self.frame.pixels, w, h, &damage)
            {
                self.error = Some(format!("drawing the window failed: {e}"));
                event_loop.exit();
            }
            if std::env::var_os("NCVIEW_PROFILE").is_some() {
                eprintln!(
                    "ui {:?} tess+raster {:?} damage+present {:?} prims {} rects {}",
                    t1 - t0,
                    t2 - t1,
                    t2.elapsed(),
                    prims.len(),
                    damage.len()
                );
            }
            gfx.full = false;
            self.frame.end();
        }

        for id in free {
            self.textures.remove(&id);
        }
        if let Some(vo) = out.viewport_output.get(&ViewportId::ROOT) {
            for cmd in &vo.commands {
                match cmd {
                    ViewportCommand::Close => event_loop.exit(),
                    ViewportCommand::Title(t) => gfx.window.set_title(t),
                    _ => {}
                }
            }
            if vo.repaint_delay < Duration::from_secs(3600) {
                let at = Instant::now() + vo.repaint_delay;
                self.schedule(at);
            }
        }
    }
}

impl ApplicationHandler<Wake> for Runner {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(&self.title)
            .with_inner_size(winit::dpi::LogicalSize::new(self.size[0], self.size[1]));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Rc::new(w),
            Err(e) => {
                self.error = Some(format!("cannot create the window: {e}"));
                event_loop.exit();
                return;
            }
        };
        let presenter = match Presenter::new(window.clone()) {
            Ok(p) => p,
            Err(e) => {
                self.error = Some(format!("cannot draw to the window: {e}"));
                event_loop.exit();
                return;
            }
        };
        let state = egui_winit::State::new(
            self.ctx.clone(),
            ViewportId::ROOT,
            &*window,
            Some(window.scale_factor() as f32),
            window.theme(),
            Some(16384),
        );
        window.request_redraw();
        self.gfx = Some(Gfx {
            window,
            state,
            presenter,
            full: true,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(gfx) = &mut self.gfx else { return };
        match &event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
                return;
            }
            WindowEvent::RedrawRequested => {
                self.paint(event_loop);
                return;
            }
            WindowEvent::Resized(_)
            | WindowEvent::ScaleFactorChanged { .. }
            | WindowEvent::Occluded(false)
            | WindowEvent::Focused(true) => {
                gfx.full = true;
                gfx.window.request_redraw();
            }
            _ => {}
        }
        if gfx.state.on_window_event(&gfx.window, &event).repaint {
            gfx.window.request_redraw();
        }
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, wake: Wake) {
        self.schedule(wake.0);
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        match self.next_repaint {
            Some(t) if t <= Instant::now() => {
                self.next_repaint = None;
                if let Some(gfx) = &self.gfx {
                    gfx.window.request_redraw();
                }
                event_loop.set_control_flow(ControlFlow::Wait);
            }
            Some(t) => event_loop.set_control_flow(ControlFlow::WaitUntil(t)),
            None => event_loop.set_control_flow(ControlFlow::Wait),
        }
    }
}

// ------------------------------------------------------------------ frame

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DamageRect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

/// The pixels being drawn (0x00RRGGBB) and those last sent to the window.
#[derive(Default)]
struct Frame {
    w: usize,
    h: usize,
    pixels: Vec<u32>,
    shown: Vec<u32>,
}

impl Frame {
    /// Clear for a new frame; true when the size changed.
    fn begin(&mut self, w: usize, h: usize) -> bool {
        let resized = (w, h) != (self.w, self.h);
        if resized {
            (self.w, self.h) = (w, h);
            self.shown = vec![CLEAR; w * h];
        }
        self.pixels.clear();
        self.pixels.resize(w * h, CLEAR);
        resized
    }

    fn end(&mut self) {
        std::mem::swap(&mut self.pixels, &mut self.shown);
    }

    /// Bands of changed rows, each with the horizontal extent of its changes.
    /// Bands closer than a few rows are merged to keep the request count low.
    fn damage(&self) -> Vec<DamageRect> {
        let w = self.w;
        let mut out: Vec<DamageRect> = vec![];
        for y in 0..self.h {
            let (a, b) = (&self.pixels[y * w..(y + 1) * w], &self.shown[y * w..(y + 1) * w]);
            if a == b {
                continue;
            }
            let x0 = a.iter().zip(b).position(|(p, q)| p != q).unwrap_or(0);
            let x1 = w - a.iter().zip(b).rev().position(|(p, q)| p != q).unwrap_or(0);
            match out.last_mut() {
                Some(r) if y <= r.y + r.h + 4 => {
                    let (l, rr) = (r.x.min(x0), (r.x + r.w).max(x1));
                    r.x = l;
                    r.w = rr - l;
                    r.h = y + 1 - r.y;
                }
                _ => out.push(DamageRect {
                    x: x0,
                    y,
                    w: x1 - x0,
                    h: 1,
                }),
            }
        }
        if out.len() > 32 {
            let (x0, y0) = (out.iter().map(|r| r.x).min().unwrap(), out[0].y);
            let x1 = out.iter().map(|r| r.x + r.w).max().unwrap();
            let y1 = out.last().map(|r| r.y + r.h).unwrap();
            out = vec![DamageRect {
                x: x0,
                y: y0,
                w: x1 - x0,
                h: y1 - y0,
            }];
        }
        out
    }
}

// ---------------------------------------------------------------- textures

struct Texture {
    w: usize,
    h: usize,
    pixels: Vec<Color32>,
    linear: bool,
}

fn set_texture(textures: &mut HashMap<TextureId, Texture>, id: TextureId, delta: ImageDelta) {
    let ImageData::Color(img) = &delta.image;
    let [iw, ih] = img.resolution();
    let linear = delta.options.magnification == TextureFilter::Linear;
    match delta.pos {
        None => {
            textures.insert(
                id,
                Texture {
                    w: iw,
                    h: ih,
                    pixels: img.pixels().to_vec(),
                    linear,
                },
            );
        }
        Some([px, py]) => {
            let Some(t) = textures.get_mut(&id) else { return };
            for y in 0..ih.min(t.h.saturating_sub(py)) {
                let n = iw.min(t.w.saturating_sub(px));
                let dst = (py + y) * t.w + px;
                t.pixels[dst..dst + n].copy_from_slice(&img.pixels()[y * iw..y * iw + n]);
            }
            t.linear = linear;
        }
    }
}

impl Texture {
    #[inline]
    fn sample(&self, u: f32, v: f32) -> [f32; 4] {
        if !self.linear {
            let x = ((u * self.w as f32) as isize).clamp(0, self.w as isize - 1) as usize;
            let y = ((v * self.h as f32) as isize).clamp(0, self.h as isize - 1) as usize;
            return rgba(self.pixels[y * self.w + x]);
        }
        let tx = u * self.w as f32 - 0.5;
        let ty = v * self.h as f32 - 0.5;
        let (fx, fy) = (tx - tx.floor(), ty - ty.floor());
        let clampx = |x: f32| (x as isize).clamp(0, self.w as isize - 1) as usize;
        let clampy = |y: f32| (y as isize).clamp(0, self.h as isize - 1) as usize;
        let (x0, x1) = (clampx(tx.floor()), clampx(tx.floor() + 1.0));
        let (y0, y1) = (clampy(ty.floor()), clampy(ty.floor() + 1.0));
        let p = |x: usize, y: usize| rgba(self.pixels[y * self.w + x]);
        let (a, b, c, d) = (p(x0, y0), p(x1, y0), p(x0, y1), p(x1, y1));
        let mut out = [0.0; 4];
        for k in 0..4 {
            let top = a[k] + (b[k] - a[k]) * fx;
            let bot = c[k] + (d[k] - c[k]) * fx;
            out[k] = top + (bot - top) * fy;
        }
        out
    }
}

#[inline]
fn rgba(c: Color32) -> [f32; 4] {
    [c.r() as f32, c.g() as f32, c.b() as f32, c.a() as f32]
}

// -------------------------------------------------------------- rasteriser

#[inline]
fn edge(a: [f32; 2], b: [f32; 2], p: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

/// Blend a premultiplied colour (0–255 channels) over a 0x00RRGGBB pixel.
#[inline]
fn blend(dst: &mut u32, s: [f32; 4]) {
    if s[3] >= 254.5 {
        *dst = ((s[0] as u32) << 16) | ((s[1] as u32) << 8) | s[2] as u32;
        return;
    }
    if s[3] <= 0.0 && s[0] <= 0.0 && s[1] <= 0.0 && s[2] <= 0.0 {
        return;
    }
    let k = 1.0 - s[3] / 255.0;
    let d = *dst;
    let r = (s[0] + ((d >> 16) & 0xff) as f32 * k).min(255.0);
    let g = (s[1] + ((d >> 8) & 0xff) as f32 * k).min(255.0);
    let b = (s[2] + (d & 0xff) as f32 * k).min(255.0);
    *dst = ((r as u32) << 16) | ((g as u32) << 8) | b as u32;
}

/// Draw one egui mesh (premultiplied alpha, blended in gamma space as egui
/// expects) with the top-left fill rule, so shared edges are drawn once.
fn draw_mesh(fb: &mut [u32], fbw: usize, clip: [usize; 4], mesh: &Mesh, tex: &Texture, ppp: f32) {
    let [cx0, cy0, cx1, cy1] = clip;
    if cx0 >= cx1 || cy0 >= cy1 {
        return;
    }
    for tri in mesh.indices.chunks_exact(3) {
        let v = [
            &mesh.vertices[tri[0] as usize],
            &mesh.vertices[tri[1] as usize],
            &mesh.vertices[tri[2] as usize],
        ];
        let mut p = [
            [v[0].pos.x * ppp, v[0].pos.y * ppp],
            [v[1].pos.x * ppp, v[1].pos.y * ppp],
            [v[2].pos.x * ppp, v[2].pos.y * ppp],
        ];
        let mut vv = v;
        let mut area = edge(p[0], p[1], p[2]);
        if area.abs() < 1e-6 {
            continue;
        }
        if area < 0.0 {
            p.swap(1, 2);
            vv.swap(1, 2);
            area = -area;
        }
        let minx = p
            .iter()
            .map(|q| q[0])
            .fold(f32::INFINITY, f32::min)
            .floor()
            .max(cx0 as f32) as usize;
        let maxx = p
            .iter()
            .map(|q| q[0])
            .fold(f32::NEG_INFINITY, f32::max)
            .ceil()
            .min(cx1 as f32) as usize;
        let miny = p
            .iter()
            .map(|q| q[1])
            .fold(f32::INFINITY, f32::min)
            .floor()
            .max(cy0 as f32) as usize;
        let maxy = p
            .iter()
            .map(|q| q[1])
            .fold(f32::NEG_INFINITY, f32::max)
            .ceil()
            .min(cy1 as f32) as usize;
        if minx >= maxx || miny >= maxy {
            continue;
        }

        // Per-vertex attributes; constant ones are sampled once.
        let col = [rgba(vv[0].color), rgba(vv[1].color), rgba(vv[2].color)];
        let uv = [
            [vv[0].uv.x, vv[0].uv.y],
            [vv[1].uv.x, vv[1].uv.y],
            [vv[2].uv.x, vv[2].uv.y],
        ];
        let const_col = col[0] == col[1] && col[1] == col[2];
        let const_uv = uv[0] == uv[1] && uv[1] == uv[2];
        let const_src = (const_col && const_uv).then(|| mul(col[0], tex.sample(uv[0][0], uv[0][1])));
        let const_tex = const_uv.then(|| tex.sample(uv[0][0], uv[0][1]));

        // Edge e_i is opposite vertex i. Each edge function is linear along a
        // row (e = a*x + b), so the covered span of a row is solved directly.
        // Top-left edges include exact zeros, so shared edges are drawn once.
        let edges = [(p[1], p[2]), (p[2], p[0]), (p[0], p[1])];
        let top_left = edges.map(|(a, b)| {
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            dy < 0.0 || (dy == 0.0 && dx > 0.0)
        });
        let slope = edges.map(|(a, b)| -(b[1] - a[1]));
        let inv = 1.0 / area;
        let opaque = const_src.filter(|s| s[3] >= 254.5).map(pack);
        for y in miny..maxy {
            let py = y as f32 + 0.5;
            let offs = edges.map(|(a, b)| (b[0] - a[0]) * (py - a[1]) + (b[1] - a[1]) * a[0]);
            let (mut lo, mut hi) = (minx as i64, maxx as i64);
            for i in 0..3 {
                let (a, b) = (slope[i], offs[i]);
                if a == 0.0 {
                    if !(b > 0.0 || (b == 0.0 && top_left[i])) {
                        hi = lo;
                    }
                } else if a > 0.0 {
                    let l = -b / a - 0.5;
                    lo = lo.max(if top_left[i] { l.ceil() } else { l.floor() + 1.0 } as i64);
                } else {
                    let u = -b / a - 0.5;
                    hi = hi.min(if top_left[i] { u.floor() + 1.0 } else { u.ceil() } as i64);
                }
            }
            if lo >= hi {
                continue;
            }
            let row = &mut fb[y * fbw + lo as usize..y * fbw + hi as usize];
            if let Some(c) = opaque {
                row.fill(c);
                continue;
            }
            if let Some(s) = const_src {
                row.iter_mut().for_each(|d| blend(d, s));
                continue;
            }
            for (k, d) in row.iter_mut().enumerate() {
                let px = (lo as usize + k) as f32 + 0.5;
                let w0 = (slope[0] * px + offs[0]) * inv;
                let w1 = (slope[1] * px + offs[1]) * inv;
                let w2 = 1.0 - w0 - w1;
                let c = if const_col {
                    col[0]
                } else {
                    [0, 1, 2, 3].map(|k| col[0][k] * w0 + col[1][k] * w1 + col[2][k] * w2)
                };
                let t = const_tex.unwrap_or_else(|| {
                    let u = uv[0][0] * w0 + uv[1][0] * w1 + uv[2][0] * w2;
                    let v = uv[0][1] * w0 + uv[1][1] * w1 + uv[2][1] * w2;
                    tex.sample(u, v)
                });
                blend(d, mul(c, t));
            }
        }
    }
}

#[inline]
fn pack(s: [f32; 4]) -> u32 {
    ((s[0] as u32) << 16) | ((s[1] as u32) << 8) | s[2] as u32
}

#[inline]
fn mul(c: [f32; 4], t: [f32; 4]) -> [f32; 4] {
    [
        c[0] * t[0] / 255.0,
        c[1] * t[1] / 255.0,
        c[2] * t[2] / 255.0,
        c[3] * t[3] / 255.0,
    ]
}

// --------------------------------------------------------------- output

enum Presenter {
    #[cfg(all(unix, not(target_os = "macos")))]
    X11(x11::X11),
    Soft {
        surface: softbuffer::Surface<Rc<Window>, Rc<Window>>,
        // Kept alive for the surface.
        _context: softbuffer::Context<Rc<Window>>,
    },
}

impl Presenter {
    fn new(window: Rc<Window>) -> Result<Self, String> {
        #[cfg(all(unix, not(target_os = "macos")))]
        if let Some(x) = x11::X11::for_window(&window) {
            return Ok(Self::X11(x));
        }
        let context = softbuffer::Context::new(window.clone()).map_err(|e| e.to_string())?;
        let surface = softbuffer::Surface::new(&context, window).map_err(|e| e.to_string())?;
        Ok(Self::Soft {
            surface,
            _context: context,
        })
    }

    fn present(&mut self, px: &[u32], w: usize, h: usize, _damage: &[DamageRect]) -> Result<(), String> {
        match self {
            #[cfg(all(unix, not(target_os = "macos")))]
            Self::X11(x) => x.present(px, w, _damage),
            Self::Soft { surface, .. } => {
                let (Some(nw), Some(nh)) = (NonZeroU32::new(w as u32), NonZeroU32::new(h as u32)) else {
                    return Ok(());
                };
                surface.resize(nw, nh).map_err(|e| e.to_string())?;
                let mut buf = surface.buffer_mut().map_err(|e| e.to_string())?;
                buf.copy_from_slice(px);
                buf.present().map_err(|e| e.to_string())
            }
        }
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
mod x11 {
    use winit::{
        raw_window_handle::{HasWindowHandle, RawWindowHandle},
        window::Window,
    };
    use x11rb::{
        connection::{Connection, RequestConnection},
        protocol::xproto::{ChangeWindowAttributesAux, ConnectionExt, CreateGCAux, ImageFormat, ImageOrder},
        rust_connection::RustConnection,
    };

    use super::DamageRect;

    /// Our own connection to the X server that draws into winit's window.
    pub struct X11 {
        conn: RustConnection,
        window: u32,
        gc: u32,
        depth: u8,
        msb_first: bool,
        max_request: usize,
        buf: Vec<u8>,
    }

    impl X11 {
        /// `None` when the window is not an X11 window or the visual is not
        /// 24/32-bit true colour (softbuffer then takes over).
        pub fn for_window(window: &Window) -> Option<Self> {
            let id = match window.window_handle().ok()?.as_raw() {
                RawWindowHandle::Xlib(h) => h.window as u32,
                RawWindowHandle::Xcb(h) => h.window.get(),
                _ => return None,
            };
            let (conn, _) = x11rb::connect(None).ok()?;
            let geom = conn.get_geometry(id).ok()?.reply().ok()?;
            let depth = geom.depth;
            let setup = conn.setup();
            let format = setup.pixmap_formats.iter().find(|f| f.depth == depth)?;
            if format.bits_per_pixel != 32 || (depth != 24 && depth != 32) {
                return None;
            }
            let msb_first = setup.image_byte_order == ImageOrder::MSB_FIRST;
            let gc = conn.generate_id().ok()?;
            conn.create_gc(gc, id, &CreateGCAux::new().graphics_exposures(0))
                .ok()?
                .check()
                .ok()?;
            // Let the server keep the window contents when it is covered.
            let _ = conn.change_window_attributes(
                id,
                &ChangeWindowAttributesAux::new().backing_store(x11rb::protocol::xproto::BackingStore::WHEN_MAPPED),
            );
            conn.flush().ok()?;
            let max_request = conn.maximum_request_bytes();
            Some(Self {
                conn,
                window: id,
                gc,
                depth,
                msb_first,
                max_request,
                buf: vec![],
            })
        }

        pub fn present(&mut self, px: &[u32], fbw: usize, damage: &[DamageRect]) -> Result<(), String> {
            let alpha = if self.depth == 32 { 0xff00_0000 } else { 0 };
            for r in damage {
                if r.w == 0 || r.h == 0 {
                    continue;
                }
                // Split large rectangles so each request stays under the server limit.
                let rows_per_req = (self.max_request.saturating_sub(64) / (r.w * 4)).max(1);
                let mut y = r.y;
                while y < r.y + r.h {
                    let n = rows_per_req.min(r.y + r.h - y);
                    self.buf.clear();
                    for yy in y..y + n {
                        for &p in &px[yy * fbw + r.x..yy * fbw + r.x + r.w] {
                            let p = p | alpha;
                            let bytes = if self.msb_first {
                                p.to_be_bytes()
                            } else {
                                p.to_le_bytes()
                            };
                            self.buf.extend_from_slice(&bytes);
                        }
                    }
                    self.conn
                        .put_image(
                            ImageFormat::Z_PIXMAP,
                            self.window,
                            self.gc,
                            r.w as u16,
                            n as u16,
                            r.x as i16,
                            y as i16,
                            0,
                            self.depth,
                            &self.buf,
                        )
                        .map_err(|e| e.to_string())?
                        .ignore_error();
                    y += n;
                }
            }
            self.conn.flush().map_err(|e| e.to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn damage_merges_nearby_rows() {
        let mut f = Frame::default();
        f.begin(10, 20);
        f.end();
        f.begin(10, 20);
        f.pixels[2 * 10 + 3] = 1;
        f.pixels[4 * 10 + 6] = 1;
        f.pixels[15 * 10 + 1] = 1;
        let d = f.damage();
        assert_eq!(
            d,
            vec![
                DamageRect { x: 3, y: 2, w: 4, h: 3 },
                DamageRect {
                    x: 1,
                    y: 15,
                    w: 1,
                    h: 1
                }
            ]
        );
    }

    #[test]
    fn quad_covers_each_pixel_once() {
        // Two half-transparent triangles sharing a diagonal: no double blend on the seam.
        let mut mesh = Mesh::default();
        let c = Color32::from_rgba_premultiplied(100, 0, 0, 128);
        mesh.add_colored_rect(egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(8.0, 8.0)), c);
        let tex = Texture {
            w: 1,
            h: 1,
            pixels: vec![Color32::WHITE],
            linear: false,
        };
        let mut fb = vec![0u32; 64];
        draw_mesh(&mut fb, 8, [0, 0, 8, 8], &mesh, &tex, 1.0);
        assert!(fb.iter().all(|&p| p == fb[0]), "uneven coverage: {fb:?}");
        assert_eq!(fb[0] >> 16, 100);
    }
}
