//! Optical models and their tabulated data shared by CPU and GPU setup.
pub mod coat;
pub mod ggx_energy;
mod glass;
mod glass_tables;
pub use glass::{GlassEnergy, pack_glass_table};
