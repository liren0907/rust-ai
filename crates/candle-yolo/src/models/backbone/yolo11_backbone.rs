use candle_core::{Result, Tensor};
use candle_nn::{Module, VarBuilder};
use tracing;

use super::csp_darknet::{C2PSA, C3k2, ConvBlock, Sppf};

/// YOLOv11 Backbone Network
pub struct YOLOv11Backbone {
    b1_0: ConvBlock, // model.0: Conv 3→ch0
    b1_1: ConvBlock, // model.1: Conv ch0→ch1
    b2_0: C3k2,      // model.2: C3k2 ch1→ch2, c3k=false, e=0.25
    b2_1: ConvBlock,  // model.3: Conv ch2→ch2, stride=2
    b2_2: C3k2,      // model.4: C3k2 ch2→ch3, c3k=false, e=0.25
    b3_0: ConvBlock,  // model.5: Conv ch3→ch3, stride=2
    b3_1: C3k2,      // model.6: C3k2 ch3→ch3, c3k=true, e=0.5
    b4_0: ConvBlock,  // model.7: Conv ch3→ch4, stride=2
    b4_1: C3k2,      // model.8: C3k2 ch4→ch4, c3k=true, e=0.5
    b5: Sppf,        // model.9: SPPF ch4→ch4
    b6: C2PSA,       // model.10: C2PSA ch4→ch4
    span: tracing::Span,
}

impl YOLOv11Backbone {
    pub fn load(vb: VarBuilder, config: &crate::config::ModelConfig) -> Result<Self> {
        Self::load_with_naming(vb, config, false)
    }

    pub fn load_with_naming(
        vb: VarBuilder,
        config: &crate::config::ModelConfig,
        use_onnx_naming: bool,
    ) -> Result<Self> {
        let ch = &config.channels;
        let w = ch.width;
        let layers = config.get_backbone_layers();

        // Width-scaled channel dimensions
        let ch0 = (64. * w) as usize;   // 32 for S
        let ch1 = (128. * w) as usize;  // 64 for S
        let ch2 = (256. * w) as usize;  // 128 for S
        let ch3 = (512. * w) as usize;  // 256 for S
        let ch4 = (1024. * w) as usize; // 512 for S

        let path = |name: &str| {
            if use_onnx_naming {
                name.to_string()
            } else {
                match name {
                    "b1.0" => "0",
                    "b1.1" => "1",
                    "b2.0" => "2",
                    "b2.1" => "3",
                    "b2.2" => "4",
                    "b3.0" => "5",
                    "b3.1" => "6",
                    "b4.0" => "7",
                    "b4.1" => "8",
                    "b5" => "9",
                    "b6" => "10",
                    _ => name,
                }
                .to_string()
            }
        };

        let b1_0 = ConvBlock::load(vb.pp(&path("b1.0")), 3, ch0, 3, 2, Some(1))?;
        let b1_1 = ConvBlock::load(vb.pp(&path("b1.1")), ch0, ch1, 3, 2, Some(1))?;
        let b2_0 = C3k2::load(
            vb.pp(&path("b2.0")),
            ch1, ch2, layers[0], true, false, 0.25,
        )?;
        let b2_1 = ConvBlock::load(vb.pp(&path("b2.1")), ch2, ch2, 3, 2, Some(1))?;
        let b2_2 = C3k2::load(
            vb.pp(&path("b2.2")),
            ch2, ch3, layers[1], true, false, 0.25,
        )?;
        let b3_0 = ConvBlock::load(vb.pp(&path("b3.0")), ch3, ch3, 3, 2, Some(1))?;
        let b3_1 = C3k2::load(
            vb.pp(&path("b3.1")),
            ch3, ch3, layers[2], true, true, 0.5,
        )?;
        let b4_0 = ConvBlock::load(vb.pp(&path("b4.0")), ch3, ch4, 3, 2, Some(1))?;
        let b4_1 = C3k2::load(
            vb.pp(&path("b4.1")),
            ch4, ch4, layers[3], true, true, 0.5,
        )?;
        let b5 = Sppf::load(vb.pp(&path("b5")), ch4, ch4, 5)?;
        let b6 = C2PSA::load(vb.pp(&path("b6")), ch4, ch4, 1)?;

        Ok(Self {
            b1_0,
            b1_1,
            b2_0,
            b2_1,
            b2_2,
            b3_0,
            b3_1,
            b4_0,
            b4_1,
            b5,
            b6,
            span: tracing::span!(tracing::Level::TRACE, "yolo11-backbone"),
        })
    }

    /// Returns (P3, P4, unused, P5) feature maps
    /// P3 = model.4 output (ch3 channels at 1/8 scale)
    /// P4 = model.6 output (ch3 channels at 1/16 scale)
    /// P5 = model.10 output (ch4 channels at 1/32 scale, after SPPF+C2PSA)
    pub fn forward(&self, xs: &Tensor) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let _enter = self.span.enter();
        let x1 = self.b1_0.forward(xs)?;       // 3 → ch0
        let x2 = self.b1_1.forward(&x1)?;      // ch0 → ch1
        let x3 = self.b2_0.forward(&x2)?;      // ch1 → ch2
        let x4 = self.b2_1.forward(&x3)?;      // ch2 → ch2 (stride 2)
        let x5 = self.b2_2.forward(&x4)?;      // ch2 → ch3 (P3: 1/8)
        let x6 = self.b3_0.forward(&x5)?;      // ch3 → ch3 (stride 2)
        let x7 = self.b3_1.forward(&x6)?;      // ch3 → ch3 (P4: 1/16)
        let x8 = self.b4_0.forward(&x7)?;      // ch3 → ch4 (stride 2)
        let x9 = self.b4_1.forward(&x8)?;      // ch4 → ch4
        let x10 = self.b5.forward(&x9)?;       // ch4 → ch4 (SPPF)
        let x11 = self.b6.forward(&x10)?;      // ch4 → ch4 (C2PSA, P5: 1/32)

        Ok((x5, x7, x9, x11))
    }
}
