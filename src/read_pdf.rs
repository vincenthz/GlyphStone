use hayro::{PixmapSettings, RenderSettings, render};
use hayro_interpret::{
    InterpreterSettings,
    hayro_syntax::page::{Page, Pages},
};
use hayro_svg::{SvgRenderSettings, convert};
use std::{path::Path, sync::Arc};

pub struct Pdf(hayro::hayro_syntax::Pdf, InterpreterSettings);

impl Pdf {
    pub fn interpreter_settings(&self) -> &InterpreterSettings {
        &self.1
    }

    pub fn from_file<P: AsRef<Path>>(path: P) -> anyhow::Result<Pdf> {
        let data = std::fs::read(path)?;
        let data = Arc::new(data);
        let pdf = hayro::hayro_syntax::Pdf::new(data)
            .map_err(|e| anyhow::anyhow!("pdf failed {:?}", e))?;
        let interpreter_settings = InterpreterSettings::default();

        Ok(Pdf(pdf, interpreter_settings))
    }

    pub fn nth_pages(&self) -> usize {
        self.0.pages().len()
    }

    pub fn pages<'a>(&'a self) -> &'a Pages<'a> {
        self.0.pages()
    }
}

pub fn render_page_png<'a>(
    interpreter_settings: &InterpreterSettings,
    render_settings: &RenderSettings,
    pixmap_settings: &PixmapSettings,
    page: &'a Page<'a>,
) -> anyhow::Result<Vec<u8>> {
    let cache = hayro::RenderCache::new();
    let pixmap = render(
        page,
        &cache,
        interpreter_settings,
        render_settings,
        pixmap_settings,
    );
    pixmap
        .into_png()
        .map_err(|e| anyhow::anyhow!("png encoding failed: {:?}", e))
}

pub fn render_page_svg<'a>(
    interpreter_settings: &InterpreterSettings,
    page: &'a Page<'a>,
) -> Vec<u8> {
    let cache = hayro_svg::RenderCache::new();
    convert(
        page,
        &cache,
        interpreter_settings,
        &SvgRenderSettings::default(),
    )
    .into_bytes()
}
