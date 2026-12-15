//! 動画内の人の顔を自動検出してぼかしを入れ、H.264 の MP4 として書き出す。

pub mod blur;
pub mod detector;
pub mod follow;
pub mod interval;
pub mod mediapipe;
pub mod pipeline;
pub mod regions;
pub mod review;
pub mod sift;
pub mod template;
pub mod video_io;
#[cfg(target_os = "macos")]
pub mod vision;
