use candle_core::{Result, Tensor, D};
use candle_nn::{Conv2d, Conv2dConfig, Module, VarBuilder};
use tracing;

// ===== PSA-style Attention for YOLOv11 =====

/// PSA-style Attention module for YOLOv11
#[derive(Debug, Clone)]
pub struct Attention {
    qkv: Conv2d,
    proj: Conv2d,
    pe: Conv2d,
    num_heads: usize,
    head_dim: usize,
    key_dim: usize,
    scale: f64,
    span: tracing::Span,
}

impl Attention {
    pub fn load(vb: VarBuilder, dim: usize, num_heads: usize, attn_ratio: f64) -> Result<Self> {
        let head_dim = dim / num_heads;
        let key_dim = (head_dim as f64 * attn_ratio) as usize;
        let scale = (key_dim as f64).powf(-0.5);
        let nh_kd = key_dim * num_heads;
        let h = dim + nh_kd * 2;

        let qkv =
            super::csp_darknet::load_conv_with_bn(vb.pp("qkv"), dim, h, 1, Default::default())?;
        let proj =
            super::csp_darknet::load_conv_with_bn(vb.pp("proj"), dim, dim, 1, Default::default())?;

        let pe_cfg = Conv2dConfig {
            padding: 1,
            stride: 1,
            groups: dim,
            dilation: 1,
            cudnn_fwd_algo: None,
        };
        let pe = super::csp_darknet::load_conv_with_bn(vb.pp("pe"), dim, dim, 3, pe_cfg)?;

        Ok(Self {
            qkv,
            proj,
            pe,
            num_heads,
            head_dim,
            key_dim,
            scale,
            span: tracing::span!(tracing::Level::TRACE, "psa-attention"),
        })
    }
}

impl Module for Attention {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let (b, c, h, w) = xs.dims4()?;
        let n = h * w;

        let qkv = self.qkv.forward(xs)?; // [B, h_total, H, W]
        let qkv = qkv.reshape((b, self.num_heads, self.key_dim * 2 + self.head_dim, n))?;

        let q = qkv.narrow(2, 0, self.key_dim)?.contiguous()?;
        let k = qkv
            .narrow(2, self.key_dim, self.key_dim)?
            .contiguous()?;
        let v = qkv
            .narrow(2, self.key_dim * 2, self.head_dim)?
            .contiguous()?;

        // q^T @ k: [B, nh, N, kd] @ [B, nh, kd, N] = [B, nh, N, N]
        let attn = q.transpose(2, 3)?.matmul(&k)?;
        let attn = (attn * self.scale)?;
        let attn = candle_nn::ops::softmax(&attn, D::Minus1)?;

        // v @ attn^T: [B, nh, hd, N] @ [B, nh, N, N] = [B, nh, hd, N]
        let out = v.matmul(&attn.transpose(2, 3)?)?;
        let out = out.reshape((b, c, h, w))?;

        // Position encoding on v
        let v_reshaped = v.reshape((b, c, h, w))?;
        let pe_out = self.pe.forward(&v_reshaped)?;
        let out = (out + pe_out)?;

        self.proj.forward(&out)
    }
}

/// PSA Block combining attention and feed-forward network
#[derive(Debug, Clone)]
pub struct PSABlock {
    attn: Attention,
    ffn_cv1: super::csp_darknet::ConvBlock, // Conv(c, 2c, 1) with SiLU
    ffn_cv2: Conv2d,                        // Conv(2c, c, 1, act=False)
    span: tracing::Span,
}

impl PSABlock {
    pub fn load(vb: VarBuilder, c: usize, num_heads: usize, attn_ratio: f64) -> Result<Self> {
        let attn = Attention::load(vb.pp("attn"), c, num_heads, attn_ratio)?;
        let ffn_cv1 =
            super::csp_darknet::ConvBlock::load(vb.pp("ffn").pp("0"), c, c * 2, 1, 1, None)?;
        let ffn_cv2 = super::csp_darknet::load_conv_with_bn(
            vb.pp("ffn").pp("1"),
            c * 2,
            c,
            1,
            Default::default(),
        )?;

        Ok(Self {
            attn,
            ffn_cv1,
            ffn_cv2,
            span: tracing::span!(tracing::Level::TRACE, "psa-block"),
        })
    }
}

impl Module for PSABlock {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let x = (xs + self.attn.forward(xs)?)?;
        let ffn_out = self.ffn_cv1.forward(&x)?;
        let ffn_out = self.ffn_cv2.forward(&ffn_out)?;
        &x + ffn_out
    }
}

// ===== Legacy attention types (kept for AttentionC2f backward compatibility) =====

/// Multi-Head Self-Attention (MHSA) block (legacy, used by AttentionC2f)
#[derive(Debug, Clone)]
pub struct MHSA {
    qkv: Conv2d,
    proj: Conv2d,
    num_heads: usize,
    scale: f64,
    span: tracing::Span,
}

impl MHSA {
    pub fn load(vb: VarBuilder, dim: usize, num_heads: usize, _qkv_bias: bool) -> Result<Self> {
        let qkv = candle_nn::conv2d(dim, dim * 3, 1, Default::default(), vb.pp("qkv"))?;
        let proj = candle_nn::conv2d(dim, dim, 1, Default::default(), vb.pp("proj"))?;
        let scale = (dim / num_heads) as f64;

        Ok(Self {
            qkv,
            proj,
            num_heads,
            scale: scale.sqrt(),
            span: tracing::span!(tracing::Level::TRACE, "mhsa"),
        })
    }

    fn rearrange(&self, x: &Tensor, h: usize, w: usize) -> Result<Tensor> {
        x.permute((0, 2, 3, 1))?
            .reshape((x.dim(0)?, h * w, x.dim(1)?))
    }

    fn reverse_rearrange(&self, x: &Tensor, h: usize, w: usize) -> Result<Tensor> {
        x.reshape((x.dim(0)?, h, w, x.dim(2)?))?
            .permute((0, 3, 1, 2))
    }
}

impl Module for MHSA {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let (b, _, h, w) = xs.dims4()?;

        let qkv = self.qkv.forward(xs)?;
        let qkv = self.rearrange(&qkv, h, w)?;
        let qkv = qkv.chunk(3, 2)?;

        let mut q = qkv[0].clone();
        let mut k = qkv[1].clone();
        let mut v = qkv[2].clone();

        let head_dim = q.dim(2)? / self.num_heads;
        q = q
            .reshape((b, h * w, self.num_heads, head_dim))?
            .transpose(1, 2)?;
        k = k
            .reshape((b, h * w, self.num_heads, head_dim))?
            .transpose(1, 2)?;
        v = v
            .reshape((b, h * w, self.num_heads, head_dim))?
            .transpose(1, 2)?;

        let attn = q.matmul(&k.transpose(2, 3)?)?;
        let attn = (attn / self.scale)?;
        let attn = candle_nn::ops::softmax(&attn, 3)?;
        let attn = attn.matmul(&v)?;

        let attn = attn
            .transpose(1, 2)?
            .reshape((b, h * w, q.dim(2)? * head_dim))?;

        let out = self.reverse_rearrange(&attn, h, w)?;
        self.proj.forward(&out)
    }
}

/// Feed Forward Network block (legacy)
#[derive(Debug, Clone)]
pub struct FeedForward {
    fc1: Conv2d,
    fc2: Conv2d,
    span: tracing::Span,
}

impl FeedForward {
    pub fn load(vb: VarBuilder, dim: usize, hidden_dim: usize) -> Result<Self> {
        let fc1 = candle_nn::conv2d(dim, hidden_dim, 1, Default::default(), vb.pp("fc1"))?;
        let fc2 = candle_nn::conv2d(hidden_dim, dim, 1, Default::default(), vb.pp("fc2"))?;
        Ok(Self {
            fc1,
            fc2,
            span: tracing::span!(tracing::Level::TRACE, "feed_forward"),
        })
    }
}

impl Module for FeedForward {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let xs = self.fc1.forward(xs)?;
        let xs = candle_nn::ops::silu(&xs)?;
        self.fc2.forward(&xs)
    }
}

/// Complete attention block (legacy, used by AttentionC2f)
#[derive(Debug, Clone)]
pub struct AttentionBlock {
    norm1: super::csp_darknet::ConvBlock,
    attn: MHSA,
    norm2: super::csp_darknet::ConvBlock,
    ffn: FeedForward,
    span: tracing::Span,
}

impl AttentionBlock {
    pub fn load(
        vb: VarBuilder,
        dim: usize,
        num_heads: usize,
        _h: usize,
        _w: usize,
    ) -> Result<Self> {
        let norm1 =
            super::csp_darknet::ConvBlock::load(vb.pp("norm1"), dim, dim, 1, 1, None)?;
        let attn = MHSA::load(vb.pp("attn"), dim, num_heads, true)?;
        let norm2 =
            super::csp_darknet::ConvBlock::load(vb.pp("norm2"), dim, dim, 1, 1, None)?;
        let ffn = FeedForward::load(vb.pp("ffn"), dim, dim * 4)?;
        Ok(Self {
            norm1,
            attn,
            norm2,
            ffn,
            span: tracing::span!(tracing::Level::TRACE, "attention_block"),
        })
    }
}

impl Module for AttentionBlock {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let attn_out = self.attn.forward(&self.norm1.forward(xs)?)?;
        let xs = (xs + &attn_out)?;
        let ffn_out = self.ffn.forward(&self.norm2.forward(&xs)?)?;
        xs + ffn_out
    }
}
