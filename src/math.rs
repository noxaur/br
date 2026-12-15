use std::ops::{Add, Mul, Neg, Sub};

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Vec3(pub f64, pub f64, pub f64);
impl Vec3 {
    pub const ZERO: Self = Self::splat(0.);
    pub const fn splat(x: f64) -> Self {
        Self(x, x, x)
    }
    pub fn array(self) -> [f64; 3] {
        [self.0, self.1, self.2]
    }
    pub fn map(self, f: impl Fn(f64) -> f64) -> Self {
        Self(f(self.0), f(self.1), f(self.2))
    }
    pub fn dot(self, b: Self) -> f64 {
        self.0 * b.0 + self.1 * b.1 + self.2 * b.2
    }
    pub fn cross(self, b: Self) -> Self {
        Self(
            self.1 * b.2 - self.2 * b.1,
            self.2 * b.0 - self.0 * b.2,
            self.0 * b.1 - self.1 * b.0,
        )
    }
    pub fn length(self) -> f64 {
        self.dot(self).sqrt()
    }
    pub fn unit(self) -> Self {
        let l = self.length();
        if l > 0. { self * l.recip() } else { self }
    }
    pub fn min(self, b: Self) -> Self {
        Self(self.0.min(b.0), self.1.min(b.1), self.2.min(b.2))
    }
    pub fn max(self, b: Self) -> Self {
        Self(self.0.max(b.0), self.1.max(b.1), self.2.max(b.2))
    }
    pub fn largest(self) -> f64 {
        self.0.max(self.1).max(self.2)
    }
    pub fn smallest(self) -> f64 {
        self.0.min(self.1).min(self.2)
    }
}
impl Add for Vec3 {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self(self.0 + b.0, self.1 + b.1, self.2 + b.2)
    }
}
impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self(self.0 - b.0, self.1 - b.1, self.2 - b.2)
    }
}
impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        self * -1.
    }
}
impl Mul for Vec3 {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Self(self.0 * b.0, self.1 * b.1, self.2 * b.2)
    }
}
impl Mul<f64> for Vec3 {
    type Output = Self;
    fn mul(self, b: f64) -> Self {
        Self(self.0 * b, self.1 * b, self.2 * b)
    }
}
impl From<[f32; 3]> for Vec3 {
    fn from([x, y, z]: [f32; 3]) -> Self {
        Self(x.into(), y.into(), z.into())
    }
}
