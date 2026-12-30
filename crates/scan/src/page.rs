//! From a file to a picture: a photo or a screenshot, or one page of a .pdf.
use crate::Picture;
use hayro::{hayro_interpret::InterpreterSettings, hayro_syntax::Pdf, render, vello_cpu::color::palette::css::WHITE, PixmapSettings, RenderCache, RenderSettings};

/// The points of an inch in a picture of a page. Small print needs them, and more of them only take longer.
pub const FINE: f32 = 200.0;
pub fn is_picture(v: &[u8]) -> bool { let is = |m: &[u8]| v.starts_with(m); is(b"\x89PNG") || is(b"\xff\xd8\xff") || is(b"GIF8") || is(b"BM") || is(b"RIFF") && v.get(8..12) == Some(b"WEBP") || is(b"II*\0") || is(b"MM\0*") }
/// A photo or a screenshot, the right way up when the camera wrote which way it was held.
pub fn picture(v: &[u8]) -> Result<Picture, String> {
    use image::{DynamicImage, ImageDecoder, ImageReader}; let bad = |_| "This picture could not be opened.".to_string(); let mut r = ImageReader::new(std::io::Cursor::new(v)).with_guessed_format().map_err(|_| "This picture could not be opened.")?; let mut l = image::Limits::default(); l.max_alloc = Some(1 << 30); r.limits(l);
    let mut d = r.into_decoder().map_err(bad)?; let way = d.orientation().ok(); let mut p = DynamicImage::from_decoder(d).map_err(bad)?; if let Some(o) = way { p.apply_orientation(o) }
    // what can be seen through is on white paper
    let p = p.to_rgba8(); let (w, h) = (p.width() as usize, p.height() as usize); let mut rgb = Vec::with_capacity(w * h * 3); for q in p.pixels() { let a = q.0[3] as u32; for c in 0..3 { rgb.push(((q.0[c] as u32 * a + 255 * (255 - a)) / 255) as u8) } } Ok(Picture { w, h, rgb })
}
/// The pages of a .pdf, to be drawn one by one.
pub struct Pages(Pdf);
impl Pages {
    pub fn open(v: Vec<u8>) -> Result<Pages, String> { Pdf::new(v).map(Pages).map_err(|_| "This .pdf could not be drawn.".into()) }
    pub fn len(&self) -> usize { self.0.pages().len() }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    /// The page `n`, from 0, and how many of its points there are in one of the page's own (72 to the inch).
    pub fn draw(&self, n: usize) -> Option<(Picture, f32)> {
        let p = self.0.pages().get(n)?; let (w, h) = p.render_dimensions(); if !(w > 1.0 && h > 1.0) { return None } let k = (FINE / 72.0).min(6000.0 / w.max(h));
        let m = render(p, &RenderCache::new(), &InterpreterSettings::default(), &RenderSettings::default(), &PixmapSettings { x_scale: k, y_scale: k, bg_color: WHITE }); let (w, h) = (m.width() as usize, m.height() as usize); let mut rgb = Vec::with_capacity(w * h * 3); for q in m.data_as_u8_slice().chunks_exact(4) { rgb.extend_from_slice(&q[..3]) } Some((Picture { w, h, rgb }, k))
    }
}
