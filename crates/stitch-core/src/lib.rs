#![deny(warnings)]

pub mod background;
pub mod chrome;
pub mod encoder;
pub mod matcher;
pub mod scaler;
pub mod stitcher;
pub mod store;
pub mod types;

/// Returns the crate version string for workspace wiring verification.
pub const fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::crate_version;

    #[test]
    fn crate_version_is_non_empty() {
        assert!(!crate_version().is_empty());
    }
}
