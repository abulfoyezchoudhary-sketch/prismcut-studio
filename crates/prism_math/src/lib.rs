//! 2D/3D vector and matrix math, Quaternions, layer transforms, keyframe & spatial path interpolation, and sandboxed expressions.

pub mod expr;
pub mod keyframe;
pub mod vec;

pub use expr::{eval_expression, value_noise_2d, ExprContext, ExprError, ExprValue};
pub use keyframe::{
    eval_cubic_bezier_time, eval_spatial_bezier, BezierHandle, InterpType, Interpolatable,
    Keyframe, LoopMode, PropertyTrack,
};
pub use vec::{LayerTransform3D, Mat4, Quat, Vec2, Vec3, Vec4};

