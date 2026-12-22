use std::collections::HashMap;

use half::f16;

use crate::render::context::RenderContext;
use crate::render::device::GpuDevice;
use crate::render::frame_state::FrameState;
use crate::render::graph::{RenderGraphCompiler, RenderNode};
use crate::render::resource::{ResourceBuilder, ResourceId};
use crate::render::text_renderer::rasterize_text;
use crate::timeline::store::ClipKind;

fn round_up_256(n: u32) -> u32 {
    (n + 255) & !255
}

#[derive(Clone)]
pub struct CachedText {
    pub width: u32,
    pub height: u32,
    pub bytes_per_row: u32,
    pub staging: std::sync::Arc<wgpu::Buffer>,
}

/// Cache key covers every parameter that affects the rasterized output.
///
/// It doubles as the export graph's notion of a text clip's identity:
/// `ClipSignature` stores one so that editing the words, the colour or the
/// stroke of a clip that keeps the same pixel size still forces a recompile.
#[derive(Debug, Hash, Eq, PartialEq, Clone)]
pub struct TextKey {
    pub text: String,
    pub font_size_bits: u32,
    pub color_bits: [u32; 4],
    // Stroke
    pub has_stroke: bool,
    pub stroke_color_bits: [u32; 4],
    pub stroke_width_bits: u32,
    // Background
    pub has_bg: bool,
    pub bg_color_bits: [u32; 4],
    pub bg_padding_bits: u32,
}

impl TextKey {
    pub fn new(
        text: &str,
        font_size: f32,
        color: [f32; 4],
        stroke_color: Option<[f32; 4]>,
        stroke_width: f32,
        background_color: Option<[f32; 4]>,
        bg_padding: f32,
    ) -> Self {
        Self {
            text: text.to_string(),
            font_size_bits: font_size.to_bits(),
            color_bits: [
                color[0].to_bits(),
                color[1].to_bits(),
                color[2].to_bits(),
                color[3].to_bits(),
            ],
            has_stroke: stroke_color.is_some(),
            stroke_color_bits: stroke_color.unwrap_or([0.0; 4]).map(f32::to_bits),
            stroke_width_bits: stroke_width.to_bits(),
            has_bg: background_color.is_some(),
            bg_color_bits: background_color.unwrap_or([0.0; 4]).map(f32::to_bits),
            bg_padding_bits: bg_padding.to_bits(),
        }
    }

    /// The key for a clip's kind, or `None` when the clip is not text.
    ///
    /// Goes through [`TextKey::new`] with the same destructuring
    /// [`add_text_source_node`] uses, so a cache hit and a signature match can
    /// never disagree about which text parameters matter.
    pub fn from_kind(kind: &ClipKind) -> Option<Self> {
        let ClipKind::Text {
            text,
            font_size,
            color,
            stroke_color,
            stroke_width,
            background_color,
            bg_padding,
        } = kind
        else {
            return None;
        };
        Some(Self::new(
            text,
            *font_size,
            *color,
            *stroke_color,
            *stroke_width,
            *background_color,
            *bg_padding,
        ))
    }
}

/// Loads and caches rasterized text on the GPU.
#[derive(Default)]
pub struct TextCache {
    cache: HashMap<TextKey, CachedText>,
}

impl TextCache {
    pub fn get_or_create(
        &mut self,
        device: &GpuDevice,
        text: &str,
        font_size: f32,
        color: [f32; 4],
        stroke_color: Option<[f32; 4]>,
        stroke_width: f32,
        background_color: Option<[f32; 4]>,
        bg_padding: f32,
    ) -> CachedText {
        let key = TextKey::new(
            text,
            font_size,
            color,
            stroke_color,
            stroke_width,
            background_color,
            bg_padding,
        );
        if let Some(cached) = self.cache.get(&key) {
            return cached.clone();
        }

        let (width, height, rgba_data) = rasterize_text(
            text,
            font_size,
            color,
            stroke_color,
            stroke_width,
            background_color,
            bg_padding,
        );

        // Pack pixels as Rgba16Float with 256-byte row alignment.
        let bytes_per_pixel = 8u32; // 4 channels × 2 bytes (f16)
        let row_bytes = width * bytes_per_pixel;
        let bytes_per_row = round_up_256(row_bytes);
        let mut upload = vec![0u8; (bytes_per_row * height) as usize];

        for y in 0..height {
            let src_row = (y * width * 4) as usize;
            let dst_row = (y * bytes_per_row) as usize;
            for x in 0..width {
                let src = src_row + (x * 4) as usize;
                let dst = dst_row + (x * bytes_per_pixel) as usize;

                let sr = rgba_data[src] as f32 / 255.0;
                let sg = rgba_data[src + 1] as f32 / 255.0;
                let sb = rgba_data[src + 2] as f32 / 255.0;
                let sa = rgba_data[src + 3] as f32 / 255.0;

                let comps = [sr, sg, sb, sa];
                for c in 0..4 {
                    let value = f16::from_f32(comps[c]).to_le_bytes();
                    upload[dst + c * 2] = value[0];
                    upload[dst + c * 2 + 1] = value[1];
                }
            }
        }

        let staging = device.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("text_rgba16_staging"),
            size: upload.len() as u64,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        device.queue.write_buffer(&staging, 0, &upload);

        let cached = CachedText {
            width,
            height,
            bytes_per_row,
            staging: std::sync::Arc::new(staging),
        };
        self.cache.insert(key, cached.clone());
        cached
    }

    pub fn clear(&mut self) {
        self.cache.clear();
    }
}

/// Add the nodes that put a text clip's raster into `out_rgba`, returning its
/// pixel size, or `None` for any clip that is not text.
///
/// This is the ONE text upload path. The preview (`ui/src/app.rs`) and the
/// export renderer (`src/export/renderer.rs`) both call it, so the raster that
/// reaches the encoder is produced by the same code the user is looking at:
/// same key, same cache lookup, same [`TextUploadNode`], same size reported
/// back to the caller's colour transform and effect chain.
///
/// Before v0.1.4 only the preview had a text branch, and an exported text clip
/// fell through to the YUV video path in `ensure_graph`: it uploaded the
/// zero-filled slot the scheduler leaves in `texture_slot` for clips that are
/// never decoded, and the YUV→RGB pass turned those zeros into a solid green
/// rectangle where the glyphs should have been.
///
/// `out_rgba` is allocated by the caller so this stays a drop-in for whatever
/// resource numbering the caller uses. The returned size is the raster's own,
/// which is what the composite and every following pass must use for this clip.
pub fn add_text_source_node(
    cache: &mut TextCache,
    device: &GpuDevice,
    compiler: &mut RenderGraphCompiler,
    kind: &ClipKind,
    out_rgba: ResourceId,
) -> Option<(u32, u32)> {
    let ClipKind::Text {
        text,
        font_size,
        color,
        stroke_color,
        stroke_width,
        background_color,
        bg_padding,
    } = kind
    else {
        return None;
    };

    let cached = cache.get_or_create(
        device,
        text,
        *font_size,
        *color,
        *stroke_color,
        *stroke_width,
        *background_color,
        *bg_padding,
    );
    let size = (cached.width, cached.height);
    compiler.add_node(Box::new(TextUploadNode::new(cached, out_rgba)));
    Some(size)
}

pub struct TextUploadNode {
    text: CachedText,
    out_rgba: ResourceId,
}

impl TextUploadNode {
    pub fn new(text: CachedText, out_rgba: ResourceId) -> Self {
        Self { text, out_rgba }
    }
}

impl RenderNode for TextUploadNode {
    fn name(&self) -> &str {
        "TextUpload"
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        use crate::render::resource::{ResolutionSource, ResourceDescriptor, TextureAccess};
        builder.creates.push((
            self.out_rgba,
            ResourceDescriptor {
                label: Some(format!("Text_{}", self.out_rgba.0)),
                size: ResolutionSource::Fixed(self.text.width, self.text.height),
                format: wgpu::TextureFormat::Rgba16Float,
            },
        ));
        builder.write(self.out_rgba, TextureAccess::CopyDst);
    }

    fn record(&self, encoder: &mut wgpu::CommandEncoder, ctx: &RenderContext, _frame: &FrameState) {
        let rgba = ctx.get(self.out_rgba);
        encoder.copy_buffer_to_texture(
            wgpu::ImageCopyBuffer {
                buffer: &self.text.staging,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(self.text.bytes_per_row),
                    rows_per_image: Some(self.text.height),
                },
            },
            wgpu::ImageCopyTexture {
                texture: rgba.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.text.width,
                height: self.text.height,
                depth_or_array_layers: 1,
            },
        );
    }
}
