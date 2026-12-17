//! KOPITIAM's bundled fonts, as plain bytes. Nothing else inside.
//!
//! # Why got this crate
//!
//! The JetBrains Mono Nerd Font used to sit inside `kopitiam-neovim`
//! (`icons::FONT_TTF`). That one is a terminal editor lah: crossterm,
//! portable-pty, sysinfo, uuid… none of them compile for
//! `wasm32-unknown-unknown`. So a browser GUI that wanted the same glyphs
//! (OUTRAM PARK's `bugis`, for kovan-web) cannot depend on kvim at all, and
//! copying the 2.4 MB TTF somewhere else means two copies that drift (gh-119).
//!
//! So the bytes moved here: `#![no_std]`, **zero dependencies**, no `alloc`.
//! It builds on every target Rust supports, wasm32 included. `kopitiam-neovim`
//! re-exports these consts as `icons::FONT_TTF` and `icons::FONT_LICENSE`, so
//! its public API is the same as before; there is still only **one** copy of
//! the font in the whole tree.
//!
//! # What this crate does NOT do
//!
//! It does not write the font to disk (kvim's `icons::install_font` does that,
//! for Termux) and it does not register it with any GUI toolkit (the consumer
//! does, e.g. `egui::FontData::from_static(JETBRAINS_MONO_NERD_TTF)`). Adding
//! either here would drag in `std` or a GUI dependency and break the reason
//! this crate exists. Don't lah.
//!
//! # Licence — must follow the font wherever it goes
//!
//! The font is **JetBrains Mono Nerd Font Mono**, Regular weight, under the
//! **SIL Open Font License 1.1**; the Nerd Fonts patcher is MIT. The OFL
//! governs the font as a separate work: it does not infect the AGPL-3.0 code,
//! but its copyright and licence text must travel with the font, and the font
//! may not be sold on its own. That is why [`JETBRAINS_MONO_NERD_LICENSE`] is
//! embedded beside the bytes and not just linked. Anybody shipping
//! [`JETBRAINS_MONO_NERD_TTF`] must ship that text too, hor.

#![no_std]
#![forbid(unsafe_code)]

/// JetBrains Mono Nerd Font Mono, Regular: the TrueType file, byte for byte
/// (~2.4 MB).
///
/// A **complete monospace font with the Nerd glyphs patched in**, not a
/// symbols-only font: Termux reads exactly one font with no fallback chain, so
/// a symbols-only file would give icons and no letters. A GUI can register it
/// as a fallback behind its own text font to get the Nerd icons (devicons,
/// the Private Use Area codepoints) and box-drawing glyphs.
///
/// Licence: OFL-1.1 — ship [`JETBRAINS_MONO_NERD_LICENSE`] with it.
pub const JETBRAINS_MONO_NERD_TTF: &[u8] = include_bytes!("../assets/JetBrainsMonoNerdFontMono-Regular.ttf");

/// The OFL-1.1 licence text of [`JETBRAINS_MONO_NERD_TTF`]. Must travel with
/// the font.
pub const JETBRAINS_MONO_NERD_LICENSE: &str = include_str!("../assets/LICENSE-JetBrainsMono-OFL.txt");

#[cfg(test)]
mod tests {
    use super::*;

    /// The bytes are a whole TrueType/OpenType font, not a truncated or
    /// LFS-pointer file: the magic is `00 01 00 00`, `true` or `OTTO`, and
    /// the size is between 1 and 4 MB (the same checks kvim's own tests
    /// made before the move).
    #[test]
    fn the_font_is_a_whole_truetype_file() {
        let magic = &JETBRAINS_MONO_NERD_TTF[..4];
        assert!(magic == [0x00, 0x01, 0x00, 0x00] || magic == b"true" || magic == b"OTTO", "magic = {magic:?}");
        assert!(JETBRAINS_MONO_NERD_TTF.len() > 1_000_000, "font looks truncated: {} bytes", JETBRAINS_MONO_NERD_TTF.len());
        assert!(JETBRAINS_MONO_NERD_TTF.len() < 4 * 1024 * 1024, "font larger than expected");
    }

    /// The licence text is the real OFL-1.1, not an empty placeholder.
    #[test]
    fn the_licence_is_the_ofl() {
        assert!(JETBRAINS_MONO_NERD_LICENSE.contains("SIL OPEN FONT LICENSE"));
        assert!(JETBRAINS_MONO_NERD_LICENSE.contains("Version 1.1"));
    }
}
