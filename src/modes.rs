//! Visual rendering primitives and the five visualization modes.

use std::collections::VecDeque;

use crate::config::{Config, GradientConfig};
use crate::dsp::SpectrumAnalyzer;
use crate::theme::{Rgb, Theme};

pub const ATTR_BOLD: u8 = 1;
pub const ATTR_DIM: u8 = 2;
/// Reverse video: lets top-anchored partial blocks reuse the lower-eighth block glyphs
/// while drawing the "empty" part in the terminal's own background color.
pub const ATTR_REVERSE: u8 = 4;

/// Sub-cell vertical block glyphs, 0/8 through 8/8.
const BLOCKS: [char; 9] = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// Braille dot bit values indexed by [row within cell (0=top)][column within cell].
const BRAILLE_BITS: [[u8; 2]; 4] = [[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]];

// ---------------------------------------------------------------------------
// Double-buffered screen
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Cell {
    pub ch: char,
    pub fg: Rgb,
    pub bg: Option<Rgb>,
    pub attrs: u8,
}

impl Cell {
    pub const BLANK: Cell = Cell {
        ch: ' ',
        fg: Rgb::new(210, 214, 224),
        bg: None,
        attrs: 0,
    };
}

pub struct ScreenBuffer {
    pub width: usize,
    pub height: usize,
    pub cells: Vec<Cell>,
}

impl ScreenBuffer {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            cells: vec![Cell::BLANK; width * height],
        }
    }

    pub fn resize(&mut self, width: usize, height: usize) {
        self.width = width.max(1);
        self.height = height.max(1);
        self.cells = vec![Cell::BLANK; self.width * self.height];
    }

    pub fn clear(&mut self) {
        self.cells.fill(Cell::BLANK);
    }

    #[inline]
    fn index(&self, x: i32, y: i32) -> Option<usize> {
        if x < 0 || y < 0 {
            return None;
        }
        let (x, y) = (x as usize, y as usize);
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(y * self.width + x)
    }

    /// Place a character with default background.
    #[inline]
    pub fn put(&mut self, x: i32, y: i32, ch: char, fg: Rgb, attrs: u8) {
        if let Some(idx) = self.index(x, y) {
            self.cells[idx] = Cell {
                ch,
                fg,
                bg: None,
                attrs,
            };
        }
    }

    /// Place a character with an explicit background color.
    #[inline]
    pub fn put_bg(&mut self, x: i32, y: i32, ch: char, fg: Rgb, bg: Option<Rgb>, attrs: u8) {
        if let Some(idx) = self.index(x, y) {
            self.cells[idx] = Cell { ch, fg, bg, attrs };
        }
    }

    /// Fill a rectangle with spaces using the given background color.
    pub fn fill_rect(&mut self, x: i32, y: i32, w: usize, h: usize, bg: Rgb) {
        for dy in 0..h {
            for dx in 0..w {
                if let Some(idx) = self.index(x + dx as i32, y + dy as i32) {
                    self.cells[idx] = Cell {
                        ch: ' ',
                        fg: Cell::BLANK.fg,
                        bg: Some(bg),
                        attrs: 0,
                    };
                }
            }
        }
    }

    /// Draw `text` clipped to `max_chars` characters (all rendered glyphs are width 1).
    #[allow(clippy::too_many_arguments)]
    pub fn put_str_bg(
        &mut self,
        x: i32,
        y: i32,
        text: &str,
        fg: Rgb,
        bg: Option<Rgb>,
        attrs: u8,
        max_chars: usize,
    ) -> usize {
        let mut written = 0usize;
        for ch in text.chars() {
            if written >= max_chars {
                break;
            }
            self.put_bg(x + written as i32, y, ch, fg, bg, attrs);
            written += 1;
        }
        written
    }
}

// ---------------------------------------------------------------------------
// Braille canvas
// ---------------------------------------------------------------------------

/// A 2x4-dot-per-cell Braille drawing surface with per-cell representative color.
struct BrailleCanvas {
    cols: usize,
    rows: usize,
    masks: Vec<u8>,
    colors: Vec<Rgb>,
    priority: Vec<f32>,
}

impl BrailleCanvas {
    fn new(cols: usize, rows: usize) -> Self {
        let n = cols * rows;
        Self {
            cols,
            rows,
            masks: vec![0; n],
            colors: vec![Rgb::new(255, 255, 255); n],
            priority: vec![-1.0; n],
        }
    }

    /// Plot a single dot in absolute dot coordinates (x right, y down).
    #[inline]
    fn plot(&mut self, dx: i32, dy: i32, color: Rgb, priority: f32) {
        if dx < 0 || dy < 0 {
            return;
        }
        let (dx, dy) = (dx as usize, dy as usize);
        let cx = dx / 2;
        let cy = dy / 4;
        if cx >= self.cols || cy >= self.rows {
            return;
        }
        let lx = dx % 2;
        let ly = dy % 4;
        let idx = cy * self.cols + cx;
        self.masks[idx] |= BRAILLE_BITS[ly][lx];
        if priority >= self.priority[idx] {
            self.priority[idx] = priority;
            self.colors[idx] = color;
        }
    }

    fn render(&self, screen: &mut ScreenBuffer) {
        for cy in 0..self.rows.min(screen.height) {
            for cx in 0..self.cols.min(screen.width) {
                let idx = cy * self.cols + cx;
                let mask = self.masks[idx];
                if mask != 0 {
                    let ch = char::from_u32(0x2800 + mask as u32).unwrap_or(' ');
                    screen.put(cx as i32, cy as i32, ch, self.colors[idx], 0);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Bar layouts (bars + mirror)
// ---------------------------------------------------------------------------

/// Compute (number_of_bars, horizontal_offset) for the configured width/gap.
fn bars_layout(width: usize, bar_w: usize, gap: usize) -> (usize, usize) {
    let bar_w = bar_w.max(1);
    if width <= bar_w {
        return (1, 0);
    }
    let unit = bar_w + gap;
    let n = ((width + gap) / unit).max(1);
    let used = n * bar_w + (n - 1) * gap;
    let offset = width.saturating_sub(used) / 2;
    (n, offset)
}

/// How many low bands are folded into the center lane (sub-bass + bass anchor).
const CENTER_AGG: usize = 5;

/// Number of distinct symmetric frequency lanes for the bars/mirror layout.
fn symmetric_lanes(n_bars: usize) -> usize {
    n_bars.div_ceil(2).max(1)
}

/// Number of spectrum bands needed for the bars/mirror layout at this width.
/// The center lane combines the lowest `CENTER_AGG` bands into one strong bass anchor,
/// and the remaining lanes map one-to-one outward up to the treble.
pub fn bars_band_count(width: usize, cfg: &Config) -> usize {
    let (n_bars, _) = bars_layout(width, cfg.visual.bar_width, cfg.visual.bar_gap);
    symmetric_lanes(n_bars) + CENTER_AGG - 1
}

/// Distance of bar `i` from the horizontal center, in lanes: 0 = center (bass).
#[inline]
fn symmetric_lane(i: usize, n_bars: usize) -> usize {
    if n_bars <= 1 {
        return 0;
    }
    let center = (n_bars - 1) as f32 / 2.0;
    let d = (i as f32 - center).abs();
    if n_bars % 2 == 1 {
        d.round() as usize
    } else {
        (d - 0.5).max(0.0).round() as usize
    }
}

/// Symmetric, center-outwards band lookup shared by `bars` and `mirror`.
/// Bass sits at the center and the spectrum blooms outward to the treble at both edges.
#[inline]
fn symmetric_band(i: usize, n_bars: usize, n_lanes: usize, bands: &[f32]) -> f32 {
    if bands.is_empty() || n_lanes == 0 {
        return 0.0;
    }
    let lane = symmetric_lane(i, n_bars).min(n_lanes - 1);
    if lane == 0 {
        // Center lane: strongest of the low bands (sub-bass/bass thump anchor).
        let hi = CENTER_AGG.min(bands.len());
        return bands[..hi]
            .iter()
            .fold(0.0f32, |m, &v| m.max(v))
            .clamp(0.0, 1.0);
    }
    let rest_bands = bands.len().saturating_sub(CENTER_AGG);
    let rest_lanes = n_lanes.saturating_sub(1);
    let offset = if rest_bands == 0 || rest_lanes == 0 {
        0
    } else {
        // Rounded linear mapping of remaining lanes onto remaining bands.
        ((lane - 1) * rest_bands + rest_lanes / 2) / rest_lanes
    };
    let idx = (CENTER_AGG + offset).min(bands.len() - 1);
    bands[idx].clamp(0.0, 1.0)
}

/// Stereo variant of `symmetric_band`: the left half follows the left channel and the
/// right half follows the right channel. For an odd bar count the single center bass
/// bar combines both channels so either side still anchors the low end.
#[inline]
fn stereo_band(i: usize, n_bars: usize, n_lanes: usize, left: &[f32], right: &[f32]) -> f32 {
    if n_bars == 0 {
        return 0.0;
    }
    let center = n_bars / 2;
    if n_bars % 2 == 1 && i == center {
        return symmetric_band(i, n_bars, n_lanes, left)
            .max(symmetric_band(i, n_bars, n_lanes, right));
    }
    if i < center {
        symmetric_band(i, n_bars, n_lanes, left)
    } else {
        symmetric_band(i, n_bars, n_lanes, right)
    }
}

/// Blend a bar's tip color toward white for a soft luminous crest.
#[inline]
fn crest(color: Rgb, amount: f32) -> Rgb {
    color.lerp(Rgb::new(255, 255, 255), amount)
}
/// Center frequency (geometric mean of the band range) for each symmetric lane,
/// matching the band aggregation used by `symmetric_band`.
fn lane_center_freqs(lanes: usize, cfg: &Config) -> Vec<f32> {
    let lanes = lanes.max(1);
    let band_count = lanes + CENTER_AGG - 1;
    let nyquist = cfg.audio.sample_rate as f32 / 2.0;
    let min_f = cfg.dsp.min_freq.max(1.0).min(nyquist / 2.0);
    let max_f = cfg.dsp.max_freq.min(nyquist).max(min_f * 2.0);
    let ratio = (max_f / min_f).max(1.0001);
    let edge = |b: f32| min_f * ratio.powf(b / band_count as f32);
    (0..lanes)
        .map(|lane| {
            let (lo, hi) = if lane == 0 {
                (min_f, edge(CENTER_AGG as f32))
            } else {
                let idx = (CENTER_AGG + lane - 1) as f32;
                (edge(idx), edge(idx + 1.0))
            };
            (lo * hi).sqrt()
        })
        .collect()
}

/// Compact frequency label: `50`, `500`, `1k`, `2k`, ...
fn format_freq_hz(f: f32) -> String {
    if f >= 1000.0 {
        let k = f / 1000.0;
        if (k - k.round()).abs() < 0.05 {
            format!("{k:.0}k")
        } else {
            format!("{k:.1}k")
        }
    } else {
        format!("{f:.0}")
    }
}

/// Nice 1-2-5 frequency ticks mapped to the nearest symmetric lane.
fn freq_ticks(lanes: usize, cfg: &Config) -> Vec<(usize, String)> {
    if lanes == 0 {
        return Vec::new();
    }
    let centers = lane_center_freqs(lanes, cfg);
    let nyquist = cfg.audio.sample_rate as f32 / 2.0;
    let min_f = cfg.dsp.min_freq.max(1.0).min(nyquist / 2.0);
    let max_f = cfg.dsp.max_freq.min(nyquist).max(min_f * 2.0);
    // Per lane: (log-distance to lane center, tick frequency).
    let mut best: Vec<Option<(f32, f32)>> = vec![None; lanes];
    let mut decade = 10f32.powf(min_f.log10().floor());
    while decade <= max_f {
        for mult in [1.0f32, 2.0, 5.0] {
            let f = mult * decade;
            if f < min_f || f > max_f {
                continue;
            }
            let Some((lane, &center)) = centers
                .iter()
                .enumerate()
                .min_by(|a, b| (f / a.1).ln().abs().total_cmp(&(f / b.1).ln().abs()))
            else {
                continue;
            };
            let diff = (f / center).ln().abs();
            if best[lane].map_or(true, |(d, _)| diff < d) {
                best[lane] = Some((diff, f));
            }
        }
        decade *= 10.0;
    }
    best.into_iter()
        .enumerate()
        .filter_map(|(lane, v)| v.map(|(_, f)| (lane, format_freq_hz(f))))
        .collect()
}

/// Draw frequency labels along the bottom row, centered under the bars that
/// represent each frequency (mirrored on both sides, bass in the middle).
#[allow(clippy::too_many_arguments)]
fn draw_freq_labels(
    screen: &mut ScreenBuffer,
    theme: &Theme,
    cfg: &Config,
    n_bars: usize,
    offset: usize,
    bar_w: usize,
    gap: usize,
    lanes: usize,
    y: i32,
) {
    let width = screen.width;
    if width == 0 || y < 0 || y as usize >= screen.height {
        return;
    }
    let mut lane_x: Vec<Vec<f32>> = vec![Vec::new(); lanes];
    for i in 0..n_bars {
        let lane = symmetric_lane(i, n_bars).min(lanes.saturating_sub(1));
        let x0 = (offset + i * (bar_w + gap)) as f32;
        lane_x[lane].push(x0 + (bar_w as f32 - 1.0) / 2.0);
    }
    let fg = theme.sample(0.18).scale(0.72);
    let mut occupied = vec![false; width];
    // Twice the horizontal midpoint of the bar layout (always an integer).
    let mid2 = (2 * offset + n_bars.saturating_sub(1) * (bar_w + gap) + (bar_w - 1)) as i32;
    for (lane, text) in freq_ticks(lanes, cfg) {
        let chars: Vec<char> = text.chars().collect();
        let w = chars.len();
        if w == 0 || w > width {
            continue;
        }
        let xs = &lane_x[lane];
        if xs.is_empty() {
            continue;
        }
        let w_i = w as i32;
        let limit = width as i32 - w_i;
        let mut spans: Vec<i32> = Vec::with_capacity(2);
        if lane == 0 {
            // The center lane of an even bar count covers two adjacent bars; label
            // their midpoint once.
            let cx = if xs.len() > 1 {
                xs.iter().sum::<f32>() / xs.len() as f32
            } else {
                xs[0]
            };
            let start = ((cx - (w_i as f32 - 1.0) / 2.0).round() as i32).clamp(0, limit);
            spans.push(start);
        } else if xs.len() == 2 {
            // Mirror the left label around the bar-layout midpoint so both sides
            // stay symmetric, shifting the pair inward if it clips an edge.
            let left_cx = xs[0].min(xs[1]);
            let mut left = (left_cx - (w_i as f32 - 1.0) / 2.0).floor() as i32;
            let mut right = mid2 - left - (w_i - 1);
            if left < 0 {
                let shift = -left;
                left = 0;
                right -= shift;
            }
            if right > limit {
                let shift = right - limit;
                right = limit;
                left += shift;
            }
            if left < 0 || right < 0 || left > limit || right > limit {
                continue;
            }
            spans.push(left);
            spans.push(right);
        } else {
            for &cx in xs {
                let start = ((cx - (w_i as f32 - 1.0) / 2.0).round() as i32).clamp(0, limit);
                spans.push(start);
            }
        }
        spans.sort_unstable();
        // Keep at least one blank cell between labels and skip the whole tick
        // (both sides) if either side collides, preserving symmetry.
        let mut blocked = false;
        for pair in spans.windows(2) {
            if pair[1] < pair[0] + w_i + 1 {
                blocked = true;
            }
        }
        for &s in &spans {
            let su = s as usize;
            let eu = su + w;
            if (su.saturating_sub(1)..=eu.min(width - 1)).any(|idx| occupied[idx]) {
                blocked = true;
            }
        }
        if blocked {
            continue;
        }
        for &s in &spans {
            for (dx, ch) in chars.iter().enumerate() {
                screen.put(s + dx as i32, y, *ch, fg, 0);
            }
            let su = s as usize;
            for idx in su..su + w {
                occupied[idx] = true;
            }
        }
    }
}

/// Symmetrical spectrum fountain: smooth gradient columns mirrored left/right around the
/// center, with bass at the center, treble at the edges, a hot luminous crest on every bar,
/// and a faint glowing floor line.
pub fn draw_bars(
    screen: &mut ScreenBuffer,
    theme: &Theme,
    grad: &GradientConfig,
    cfg: &Config,
    bands_left: &[f32],
    bands_right: &[f32],
) {
    let height = screen.height;
    let width = screen.width;
    if height == 0 || width == 0 || bands_left.is_empty() || bands_right.is_empty() {
        return;
    }
    let bar_w = cfg.visual.bar_width.max(1);
    let gap = cfg.visual.bar_gap;
    let (n_bars, offset) = bars_layout(width, bar_w, gap);
    let lanes = symmetric_lanes(n_bars);

    // Reserve the bottom row for frequency labels when enabled.
    let show_labels = cfg.visual.freq_labels && height >= 2 && width >= 12;
    let chart_h = if show_labels { height - 1 } else { height };

    // Soft glowing floor line across the whole width (bars overwrite it where they stand).
    let floor_fg = theme.sample(0.18).scale(0.34);
    let floor_y = (chart_h - 1) as i32;
    for x in 0..width {
        screen.put(x as i32, floor_y, '▁', floor_fg, 0);
    }

    for i in 0..n_bars {
        let value = stereo_band(i, n_bars, lanes, bands_left, bands_right);
        if value <= 0.0005 {
            continue;
        }
        let x0 = (offset + i * (bar_w + gap)) as i32;
        let eighths = (value * chart_h as f32 * 8.0).round() as usize;
        let full = (eighths / 8).min(chart_h);
        let rem = eighths % 8;
        let top_full_y = chart_h - full; // topmost full cell (valid when full > 0)

        for r in 0..full {
            let y = (chart_h - 1 - r) as i32;
            let v = (r as f32 + 0.65) / chart_h as f32;
            let mut color = theme.color(v, value, grad);
            let is_top = rem == 0 && y as usize == top_full_y;
            let mut attrs = 0;
            if is_top {
                color = crest(color, 0.42);
                attrs = ATTR_BOLD;
            }
            for dx in 0..bar_w {
                screen.put(x0 + dx as i32, y, '█', color, attrs);
            }
        }
        if rem > 0 && full < chart_h {
            let y = (chart_h - 1 - full) as i32;
            let v = (full as f32 + rem as f32 / 8.0) / chart_h as f32;
            let color = crest(theme.color(v, value, grad), 0.48);
            for dx in 0..bar_w {
                screen.put(x0 + dx as i32, y, BLOCKS[rem], color, ATTR_BOLD);
            }
        }
    }

    if show_labels {
        draw_freq_labels(
            screen,
            theme,
            cfg,
            n_bars,
            offset,
            bar_w,
            gap,
            lanes,
            (height - 1) as i32,
        );
    }
}

/// Fully symmetrical spectrum "eye": bars mirrored left/right around the vertical center
/// (bass in the middle, treble toward the edges) and mirrored up/down around a central
/// horizon. The result is a pulsing diamond of light with luminous crests and a faint
/// glowing axis.
pub fn draw_mirror(
    screen: &mut ScreenBuffer,
    theme: &Theme,
    grad: &GradientConfig,
    cfg: &Config,
    bands_left: &[f32],
    bands_right: &[f32],
) {
    let height = screen.height;
    let width = screen.width;
    if height == 0 || width == 0 || bands_left.is_empty() || bands_right.is_empty() {
        return;
    }
    let bar_w = cfg.visual.bar_width.max(1);
    let gap = cfg.visual.bar_gap;
    let (n_bars, offset) = bars_layout(width, bar_w, gap);
    let lanes = symmetric_lanes(n_bars);

    // Rows above and below the horizontal center boundary.
    let top_rows = height.div_ceil(2);
    let bottom_rows = height - top_rows;

    // Faint glowing horizon line through the middle (bars overwrite it where they stand).
    let axis_fg = theme.sample(0.18).scale(0.32);
    let axis_y = if bottom_rows > 0 {
        top_rows
    } else {
        top_rows.saturating_sub(1)
    };
    for x in 0..width {
        screen.put(x as i32, axis_y as i32, '─', axis_fg, 0);
    }

    for i in 0..n_bars {
        let value = stereo_band(i, n_bars, lanes, bands_left, bands_right);
        if value <= 0.0005 {
            continue;
        }
        let x0 = (offset + i * (bar_w + gap)) as i32;

        // ---- Upper half: grows upward from the center ----
        if top_rows > 0 {
            let eighths = (value * top_rows as f32 * 8.0).round() as usize;
            let full = (eighths / 8).min(top_rows);
            let rem = eighths % 8;
            for r in 0..full {
                let y = (top_rows - 1 - r) as i32;
                let v = 0.5 + 0.5 * ((r as f32 + 0.65) / top_rows as f32);
                let mut color = theme.color(v, value, grad);
                let is_crest = r + 1 == full && rem == 0;
                let mut attrs = 0;
                if is_crest {
                    color = crest(color, 0.42);
                    attrs = ATTR_BOLD;
                }
                for dx in 0..bar_w {
                    screen.put(x0 + dx as i32, y, '█', color, attrs);
                }
            }
            if rem > 0 && full < top_rows {
                let y = (top_rows - 1 - full) as i32;
                let v = 0.5 + 0.5 * ((full as f32 + rem as f32 / 8.0) / top_rows as f32);
                let color = crest(theme.color(v, value, grad), 0.48);
                for dx in 0..bar_w {
                    screen.put(x0 + dx as i32, y, BLOCKS[rem], color, ATTR_BOLD);
                }
            }
        }

        // ---- Lower half: grows downward from the center (exact mirror of the upper half) ----
        if bottom_rows > 0 {
            let eighths = (value * bottom_rows as f32 * 8.0).round() as usize;
            let full = (eighths / 8).min(bottom_rows);
            let rem = eighths % 8;
            for r in 0..full {
                let y = (top_rows + r) as i32;
                let v = 0.5 - 0.5 * ((r as f32 + 0.65) / bottom_rows as f32);
                let mut color = theme.color(v, value, grad);
                let is_crest = r + 1 == full && rem == 0;
                let mut attrs = 0;
                if is_crest {
                    color = crest(color, 0.42);
                    attrs = ATTR_BOLD;
                }
                for dx in 0..bar_w {
                    screen.put(x0 + dx as i32, y, '█', color, attrs);
                }
            }
            if rem > 0 && full < bottom_rows {
                // Top-anchored partial cell, exact mirror of the upper half:
                // reverse video turns the lower-block glyph into a "hole" filled with
                // the terminal's background, leaving the top `rem/8` painted in bar color.
                let y = (top_rows + full) as i32;
                let v = 0.5 - 0.5 * ((full as f32 + rem as f32 / 8.0) / bottom_rows as f32);
                let color = crest(theme.color(v, value, grad), 0.48);
                let glyph = BLOCKS[8 - rem];
                for dx in 0..bar_w {
                    screen.put(x0 + dx as i32, y, glyph, color, ATTR_REVERSE);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Braille waveform mode
// ---------------------------------------------------------------------------

/// High-resolution oscilloscope waveform rendered with Unicode Braille dots.
pub fn draw_braille(
    screen: &mut ScreenBuffer,
    theme: &Theme,
    grad: &GradientConfig,
    cfg: &Config,
    analyzer_left: &mut SpectrumAnalyzer,
    analyzer_right: &mut SpectrumAnalyzer,
) {
    let mut canvas = BrailleCanvas::new(screen.width, screen.height);
    let dots_w = (screen.width * 2) as i32;
    let dots_h = (screen.height * 4) as i32;
    if dots_w <= 0 || dots_h <= 0 {
        return;
    }

    let gain_left = analyzer_left.wave_gain * cfg.visual.braille_scale;
    let gain_right = analyzer_right.wave_gain * cfg.visual.braille_scale;
    let wave_left = analyzer_left.waveform_snapshot();
    let wave_right = analyzer_right.waveform_snapshot();

    // Split the oscilloscope vertically: left channel on top, right channel below.
    let top_rows = dots_h / 2;
    let bottom_rows = dots_h - top_rows;
    let left_span = top_rows as f32;
    let right_span = bottom_rows as f32;
    draw_braille_trace(
        &mut canvas,
        wave_left,
        gain_left,
        theme,
        grad,
        dots_w,
        0.0,
        left_span,
    );
    draw_braille_trace(
        &mut canvas,
        wave_right,
        gain_right,
        theme,
        grad,
        dots_w,
        left_span,
        left_span + right_span,
    );
    canvas.render(screen);
}

#[allow(clippy::too_many_arguments)]
fn draw_braille_trace(
    canvas: &mut BrailleCanvas,
    wave: &[f32],
    gain: f32,
    theme: &Theme,
    grad: &GradientConfig,
    dots_w: i32,
    y0: f32,
    y1: f32,
) {
    let rows = y1 - y0;
    if rows <= 0.0 {
        return;
    }
    let center = y0 + (rows - 1.0) / 2.0;
    if wave.len() < 2 {
        // Idle: draw a subtle flat baseline for this channel.
        let cy = center.round() as i32;
        let color = theme.sample(0.25).scale(0.55);
        for x in 0..dots_w {
            canvas.plot(x, cy, color, -0.5);
        }
        return;
    }

    let wave_len = wave.len();
    let half = (rows * 0.46).max(1.0);
    let y_span = (rows - 1.0).max(1.0);
    let mut prev_y: Option<i32> = None;
    for x in 0..dots_w {
        let t = if dots_w <= 1 {
            0.0
        } else {
            x as f32 / (dots_w - 1) as f32
        };
        let pos = t * (wave_len - 1) as f32;
        let i0 = pos.floor() as usize;
        let i1 = (i0 + 1).min(wave_len - 1);
        let frac = pos - i0 as f32;
        let sample = wave[i0] * (1.0 - frac) + wave[i1] * frac;
        let norm = (sample * gain).clamp(-1.0, 1.0);
        let y = (center - norm * half).round().clamp(y0, (y1 - 1.0).max(y0)) as i32;
        let amp = norm.abs();
        let v = 1.0 - ((y as f32 - y0) / y_span).clamp(0.0, 1.0);
        let color = theme.color(v, amp, grad).scale(0.55 + 0.45 * amp);
        let priority = amp + 0.01;

        match prev_y {
            Some(py) => {
                let (lo, hi) = if py <= y { (py, y) } else { (y, py) };
                for yy in lo..=hi {
                    canvas.plot(x, yy, color, priority);
                }
            }
            None => canvas.plot(x, y, color, priority),
        }
        prev_y = Some(y);
    }
}

// ---------------------------------------------------------------------------
// Radial mode
// ---------------------------------------------------------------------------

/// Circular frequency pulse rendered with Braille dots.
/// Bass sits at the bottom (6 o'clock) and frequencies rise symmetrically
/// around both sides up to the treble at the top (12 o'clock).
pub fn draw_radial(
    screen: &mut ScreenBuffer,
    theme: &Theme,
    grad: &GradientConfig,
    bands_left: &[f32],
    bands_right: &[f32],
) {
    let mut canvas = BrailleCanvas::new(screen.width, screen.height);
    let dots_w = (screen.width * 2) as f32;
    let dots_h = (screen.height * 4) as f32;
    if dots_w < 4.0 || dots_h < 4.0 || bands_left.is_empty() || bands_right.is_empty() {
        return;
    }
    let cx = (dots_w - 1.0) / 2.0;
    let cy = (dots_h - 1.0) / 2.0;
    let max_r = cx.min(cy) - 0.5;
    if max_r < 3.0 {
        canvas.render(screen);
        return;
    }
    let rin = max_r * 0.24;
    let ring_color = theme.sample(0.22).scale(0.55);
    let span = (max_r - rin).max(1.0);
    let max_r_sq = max_r * max_r;

    for dy in 0..(dots_h as i32) {
        let oy = dy as f32 - cy;
        if oy.abs() > max_r + 0.5 {
            continue;
        }
        let half_sq = max_r_sq - oy * oy;
        if half_sq < 0.0 {
            continue;
        }
        let half = half_sq.sqrt();
        let x_start = (cx - half).floor().max(0.0) as i32;
        let x_end = (cx + half).ceil().min(dots_w - 1.0) as i32;
        for dx in x_start..=x_end {
            let ox = dx as f32 - cx;
            let r2 = ox * ox + oy * oy;
            if r2 > max_r_sq {
                continue;
            }
            let r = r2.sqrt();
            if r < rin - 0.45 {
                continue;
            }
            // Angle measured from straight down: 0 at bottom (bass), PI at top (treble).
            let bands = if ox < 0.0 { bands_left } else { bands_right };
            let band_len = bands.len();
            let a = ox.atan2(oy).abs() / std::f32::consts::PI;
            let bi = ((a * (band_len - 1) as f32).round() as usize).min(band_len - 1);
            let amp = bands[bi].clamp(0.0, 1.0);
            let outer = rin + amp * span;

            if amp > 0.012 && r >= rin && r <= outer {
                let v = ((r - rin) / span).clamp(0.0, 1.0);
                let color = theme.color(v, amp, grad);
                let priority = 0.1 + amp + v * 0.05;
                canvas.plot(dx, dy, color, priority);
            } else if (r - rin).abs() <= 0.42 {
                canvas.plot(dx, dy, ring_color, -0.5);
            }
        }
    }
    canvas.render(screen);
}

// ---------------------------------------------------------------------------
// Waterfall mode
// ---------------------------------------------------------------------------

/// Scrolling Braille spectrogram: frequency across the width, time scrolling upward,
/// newest audio appearing along the bottom edge.
pub fn draw_waterfall(
    screen: &mut ScreenBuffer,
    theme: &Theme,
    grad: &GradientConfig,
    history: &VecDeque<Vec<f32>>,
) {
    let w = screen.width;
    let h = screen.height;
    if w == 0 || h == 0 || history.is_empty() {
        return;
    }
    let dots_h = h * 4;
    let hist_len = history.len();
    let threshold = 0.03f32;

    for row in 0..h {
        for col in 0..w {
            let mut mask = 0u8;
            let mut max_amp = 0.0f32;
            for (ly, bits) in BRAILLE_BITS.iter().enumerate() {
                let y = row * 4 + ly;
                let age = dots_h - 1 - y; // 0 = newest dot row (bottom)
                if age >= hist_len {
                    continue;
                }
                let slice = &history[hist_len - 1 - age];
                let x0 = col * 2;
                if x0 >= slice.len() {
                    continue;
                }
                let a0 = slice[x0];
                if a0 > threshold {
                    mask |= bits[0];
                    if a0 > max_amp {
                        max_amp = a0;
                    }
                }
                if x0 + 1 < slice.len() {
                    let a1 = slice[x0 + 1];
                    if a1 > threshold {
                        mask |= bits[1];
                        if a1 > max_amp {
                            max_amp = a1;
                        }
                    }
                }
            }
            if mask != 0 {
                let ch = char::from_u32(0x2800 + mask as u32).unwrap_or(' ');
                let v = 1.0 - (row as f32 + 0.5) / h as f32;
                let amp = max_amp.clamp(0.0, 1.0);
                let color = theme.color(v, amp, grad).scale(0.45 + 0.55 * amp);
                let attrs = if amp > 0.82 { ATTR_BOLD } else { 0 };
                screen.put(col as i32, row as i32, ch, color, attrs);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg() -> Config {
        Config::default()
    }

    #[test]
    fn layout_is_centered_and_symmetric() {
        let cfg = test_cfg();
        for width in [20usize, 41, 80, 99, 100, 137, 200] {
            let (n_bars, offset) = bars_layout(width, cfg.visual.bar_width, cfg.visual.bar_gap);
            assert!(n_bars >= 1);
            let used = n_bars * cfg.visual.bar_width.max(1)
                + n_bars.saturating_sub(1) * cfg.visual.bar_gap;
            assert!(used <= width, "width {width}: used {used}");
            assert!(
                width - used - offset <= 2,
                "width {width}: lopsided margins"
            );
            // Left/right margins differ by at most one cell.
            assert!((offset as i32 - (width - used - offset) as i32).abs() <= 2);
        }
    }

    #[test]
    fn lanes_mirror_exactly() {
        for n_bars in 1..=40usize {
            for i in 0..n_bars {
                assert_eq!(
                    symmetric_lane(i, n_bars),
                    symmetric_lane(n_bars - 1 - i, n_bars),
                    "n_bars={n_bars} i={i}"
                );
            }
            let lanes = symmetric_lanes(n_bars);
            assert_eq!(symmetric_lane(0, n_bars), lanes - 1);
            let center = n_bars / 2;
            assert_eq!(symmetric_lane(center, n_bars), 0);
        }
    }

    #[test]
    fn band_count_matches_lanes() {
        let cfg = test_cfg();
        let (n_bars, _) = bars_layout(100, cfg.visual.bar_width, cfg.visual.bar_gap);
        let lanes = symmetric_lanes(n_bars);
        assert_eq!(bars_band_count(100, &cfg), lanes + CENTER_AGG - 1);
    }

    #[test]
    fn symmetric_band_center_uses_lowest_bands() {
        let bands: Vec<f32> = (0..21).map(|i| i as f32 / 20.0).collect();
        let n_bars = 33usize;
        let lanes = symmetric_lanes(n_bars);
        // Center lane picks the strongest of the lowest CENTER_AGG bands.
        let center = symmetric_band(16, n_bars, lanes, &bands);
        assert!((center - 4.0 / 20.0).abs() < 1e-6);
        // Outermost lane reaches the highest band, on both sides.
        let left = symmetric_band(0, n_bars, lanes, &bands);
        let right = symmetric_band(32, n_bars, lanes, &bands);
        assert!((left - 1.0).abs() < 1e-6);
        assert_eq!(left, right);
        // Every mirrored pair matches.
        for i in 0..n_bars {
            assert_eq!(
                symmetric_band(i, n_bars, lanes, &bands),
                symmetric_band(n_bars - 1 - i, n_bars, lanes, &bands)
            );
        }
    }

    #[test]
    fn stereo_bars_use_left_and_right_channels_separately() {
        let bands_left: Vec<f32> = (0..21).map(|i| i as f32 / 20.0).collect();
        let bands_right = vec![0.0f32; 21];
        let n_bars = 32usize;
        let lanes = symmetric_lanes(n_bars);
        for i in 0..n_bars {
            let v = stereo_band(i, n_bars, lanes, &bands_left, &bands_right);
            if i < n_bars / 2 {
                assert!(v > 0.0, "left bar {i} got {v}");
            } else {
                assert_eq!(v, 0.0, "right bar {i} got {v}");
            }
        }
        // Odd layout: the single center bass bar combines both channels.
        let empty_left = vec![0.0f32; 21];
        let mut right_bass = vec![0.0f32; 21];
        right_bass[0] = 0.8;
        let center = 16;
        let center_val = stereo_band(center, 33, symmetric_lanes(33), &empty_left, &right_bass);
        assert!((center_val - 0.8).abs() < 1e-6);
    }

    #[test]
    fn freq_labels_are_symmetric_and_centered_under_bars() {
        let cfg = test_cfg();
        let (width, height) = (80usize, 24usize);
        let mut screen = ScreenBuffer::new(width, height);
        let (engine, _) = crate::theme::ThemeEngine::build(&cfg, None);
        let theme = engine.current();
        let bands = vec![0.25f32; bars_band_count(width, &cfg)];
        draw_bars(&mut screen, theme, &cfg.gradient, &cfg, &bands, &bands);

        let row_y = height - 1;
        let row: Vec<char> = (0..width)
            .map(|x| screen.cells[row_y * width + x].ch)
            .collect();
        let mut spans: Vec<(usize, usize, String)> = Vec::new();
        let mut x = 0;
        while x < width {
            if row[x] == ' ' {
                x += 1;
                continue;
            }
            let start = x;
            while x < width && row[x] != ' ' {
                x += 1;
            }
            spans.push((start, x - start, row[start..x].iter().collect()));
        }
        let words: Vec<&str> = spans.iter().map(|(_, _, s)| s.as_str()).collect();
        for required in ["50", "200", "500", "1k", "2k", "5k", "10k"] {
            assert!(words.contains(&required), "missing {required}: {words:?}");
        }
        // Every label has an identical mirror twin at the reflected column,
        // and the center label sits on the bar layout midpoint.
        for (start, len, label) in &spans {
            let mirror = width - start - len;
            assert!(
                spans
                    .iter()
                    .any(|(s, l, t)| *s == mirror && *l == *len && t == label),
                "label {label} at {start} has no mirror at {mirror}: {spans:?}"
            );
        }
        let center = &spans.iter().find(|(_, _, t)| t == "50").unwrap().0;
        assert_eq!(*center, 39);

        let mut cfg_off = cfg.clone();
        cfg_off.visual.freq_labels = false;
        screen.clear();
        draw_bars(
            &mut screen,
            theme,
            &cfg_off.gradient,
            &cfg_off,
            &bands,
            &bands,
        );
        let bottom: String = (0..width)
            .map(|x| screen.cells[row_y * width + x].ch)
            .collect();
        assert!(!bottom.chars().any(|c| c.is_ascii_digit()));
    }

    #[test]
    fn single_lane_center_covers_full_frequency_range() {
        let mut cfg = test_cfg();
        cfg.visual.bar_width = 16;
        let (n_bars, _) = bars_layout(12, cfg.visual.bar_width, cfg.visual.bar_gap);
        assert_eq!((n_bars, symmetric_lanes(n_bars)), (1, 1));
        let centers = lane_center_freqs(1, &cfg);
        let expected = (cfg.dsp.min_freq * cfg.dsp.max_freq).sqrt();
        assert!(
            (centers[0] - expected).abs() < 1.0,
            "{} vs {expected}",
            centers[0]
        );
        let ticks = freq_ticks(1, &cfg);
        assert_eq!(ticks.len(), 1);
        assert_eq!(ticks[0].0, 0);
    }
}
