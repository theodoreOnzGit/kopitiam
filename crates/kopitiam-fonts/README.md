# kopitiam-fonts

KOPITIAM's bundled fonts, as plain bytes. That's all lah.

```rust
let ttf: &'static [u8] = kopitiam_fonts::JETBRAINS_MONO_NERD_TTF;      // ~2.4 MB TrueType
let ofl: &'static str  = kopitiam_fonts::JETBRAINS_MONO_NERD_LICENSE;  // must ship with it
```

- **`#![no_std]`, zero dependencies, no `alloc`.** Builds on every target,
  `wasm32-unknown-unknown` included, so a browser GUI can use the same font as
  the terminal.
- **One copy only.** `kopitiam-neovim` (kvim) re-exports these as
  `icons::FONT_TTF` and `icons::FONT_LICENSE` — same bytes, same API as before
  0.4.2. Don't copy the TTF anywhere else, hor; depend on this crate.
- **No disk, no GUI code here.** Writing the font to `~/.termux/font.ttf` is
  kvim's job (`icons::install_font`); registering it with egui or whatever is
  the consumer's job (e.g. `egui::FontData::from_static`).

## The font

**JetBrains Mono Nerd Font Mono**, Regular: a complete monospace font with the
Nerd Fonts glyphs (devicons, box drawing, Powerline) patched in.

## Licence

The crate's code is **AGPL-3.0-only**, like the rest of KOPITIAM. The font is a
separate work under the **SIL Open Font License 1.1** (the Nerd Fonts patcher is
MIT). The OFL does not infect the AGPL code, but its copyright and licence text
must travel with the font, and the font may not be sold on its own. So if you
ship `JETBRAINS_MONO_NERD_TTF`, ship `JETBRAINS_MONO_NERD_LICENSE` too.

Part of [KOPITIAM](https://github.com/theodoreOnzGit/kopitiam). gh-119.
