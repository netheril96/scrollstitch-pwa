#![deny(warnings)]

use wasm_bindgen::prelude::*;

/// Returns the `stitch-core` crate version across the WASM boundary.
#[wasm_bindgen]
pub fn core_version() -> String {
    stitch_core::crate_version().to_owned()
}
