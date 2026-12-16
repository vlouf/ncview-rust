//! Background I/O thread: owns the `Dataset` so file reads never block the UI.
//! netCDF-C/HDF5 are not thread-safe, so all reads go through this one thread.

use std::{
    path::PathBuf,
    sync::{Arc, mpsc},
    thread,
};

use eframe::egui;

use crate::data::{Dataset, Slice, VarInfo};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SliceKey {
    pub var: usize,
    pub x: usize,
    pub y: usize,
    pub idx: Vec<usize>,
}

pub enum Request {
    Slice(SliceKey),
    Series { var: usize, dim: usize, idx: Vec<usize> },
    Scan { var: usize, x: usize, y: usize },
}

pub struct Meta {
    pub vars: Vec<VarInfo>,
    pub header: String,
    pub paths: Vec<PathBuf>,
}

pub enum Response {
    Opened(Result<Meta, String>),
    Slice(SliceKey, Result<Arc<Slice>, String>),
    Series {
        var: usize,
        dim: usize,
        idx: Vec<usize>,
        data: Result<Vec<f32>, String>,
    },
    Scan {
        var: usize,
        x: usize,
        y: usize,
        range: Option<(f64, f64)>,
    },
}

pub struct Worker {
    tx: mpsc::Sender<Request>,
    pub rx: mpsc::Receiver<Response>,
}

impl Worker {
    /// Open `paths` on the worker thread (used by the in-app Open dialog).
    pub fn spawn(paths: Vec<PathBuf>, ctx: egui::Context) -> Self {
        Self::start(ctx, move || Dataset::open(&paths).map_err(|e| format!("{e:#}")))
    }

    /// Hand an already opened dataset to a new worker thread.
    pub fn with_dataset(ds: Dataset, ctx: egui::Context) -> Self {
        Self::start(ctx, move || Ok(ds))
    }

    fn start(ctx: egui::Context, open: impl FnOnce() -> Result<Dataset, String> + Send + 'static) -> Self {
        let (tx, req_rx) = mpsc::channel::<Request>();
        let (resp_tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let send = |r: Response| {
                let ok = resp_tx.send(r).is_ok();
                ctx.request_repaint();
                ok
            };
            let ds = match open() {
                Ok(ds) => {
                    let meta = Meta {
                        vars: ds.vars.clone(),
                        header: ds.header.clone(),
                        paths: ds.paths.clone(),
                    };
                    send(Response::Opened(Ok(meta)));
                    ds
                }
                Err(e) => {
                    send(Response::Opened(Err(e)));
                    return;
                }
            };
            while let Ok(first) = req_rx.recv() {
                // Coalesce queued slice requests: only the newest one matters,
                // and it runs before anything else so the image appears first.
                let mut batch = vec![first];
                batch.extend(req_rx.try_iter());
                let mut slice = None;
                let mut rest = vec![];
                for req in batch {
                    match req {
                        Request::Slice(k) => slice = Some(k),
                        other => rest.push(other),
                    }
                }
                let ordered = slice.map(Request::Slice).into_iter().chain(rest);
                for req in ordered {
                    let resp = match req {
                        Request::Slice(k) => {
                            let r = ds
                                .slice(k.var, k.x, k.y, &k.idx)
                                .map(Arc::new)
                                .map_err(|e| format!("{e:#}"));
                            Response::Slice(k, r)
                        }
                        Request::Series { var, dim, idx } => {
                            let data = ds.series(var, dim, &idx).map_err(|e| format!("{e:#}"));
                            Response::Series { var, dim, idx, data }
                        }
                        Request::Scan { var, x, y } => {
                            let range = ds.scan_range(var, x, y, 10).ok().flatten();
                            Response::Scan { var, x, y, range }
                        }
                    };
                    if !send(resp) {
                        return;
                    }
                }
            }
        });
        Self { tx, rx }
    }

    pub fn send(&self, r: Request) {
        let _ = self.tx.send(r);
    }
}
