use apxinf_core::{DType, Error, Result, Shape, Tensor};

use super::super::{
    backend::{ops, Context, GemmArgs},
    weights::device::DeviceWeights,
};
use ops::{
    attention::{self, AttentionArgs, AttentionVisibility},
    norm::{self, LayerNormArgs, RmsNormArgs},
    pointwise::arithmetic::{binary, unary, Binary, Unary},
    shape_ops,
};

pub(in super::super) struct Math<'a> {
    pub ctx: &'a Context,
    pub weights: &'a DeviceWeights,
}

impl Math<'_> {
    pub fn output(&self, dims: impl Into<Shape>, dtype: DType) -> Result<Tensor> {
        self.ctx.allocate_output(dims.into(), dtype)
    }

    pub fn unary(&self, op: Unary, x: &Tensor) -> Result<Tensor> {
        let mut out = self.output(x.shape().clone(), x.dtype())?;
        unary(self.ctx, op, x, &mut out)?;
        Ok(out)
    }

    pub fn binary(&self, op: Binary, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        let mut out = self.output(a.shape().clone(), a.dtype())?;
        binary(self.ctx, op, a, b, &mut out)?;
        Ok(out)
    }

    pub fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.binary(Binary::Add, a, b)
    }

    pub fn mul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.binary(Binary::Multiply, a, b)
    }

    pub fn sub(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.binary(Binary::Subtract, a, b)
    }

    pub fn cast(&self, x: &Tensor, dtype: DType) -> Result<Tensor> {
        if x.dtype() == dtype {
            return Ok(x.clone());
        }
        let mut out = self.output(x.shape().clone(), dtype)?;
        shape_ops::cast(self.ctx, x, dtype, &mut out)?;
        Ok(out)
    }

    pub fn slice(&self, x: &Tensor, axis: usize, start: usize, count: usize) -> Result<Tensor> {
        let mut shape = x.shape().dims().to_vec();
        let width = shape
            .get_mut(axis)
            .ok_or(Error::Contract("invalid Nano slice axis"))?;
        if start == 0 && count == *width {
            return Ok(x.clone());
        }
        *width = count;
        let mut out = self.output(shape, x.dtype())?;
        shape_ops::slice(self.ctx, x, axis, start, &mut out)?;
        Ok(out)
    }

    pub fn cat(&self, xs: &[&Tensor], axis: usize) -> Result<Tensor> {
        let first = xs
            .first()
            .ok_or(Error::Contract("missing Nano concatenate operands"))?;
        if xs.len() == 1 {
            return Ok((*first).clone());
        }
        let mut shape = first.shape().dims().to_vec();
        let length = shape
            .get_mut(axis)
            .ok_or(Error::Contract("invalid Nano concatenate axis"))?;
        *length = xs.iter().map(|x| x.shape().dims()[axis]).sum();
        let mut out = self.output(shape, first.dtype())?;
        shape_ops::cat(self.ctx, xs, axis as i64, &mut out)?;
        Ok(out)
    }

    pub fn matmul(&self, x: &Tensor, weight: &Tensor) -> Result<Tensor> {
        let &[rows, cols] = x.shape().dims() else {
            return Err(Error::Contract("Nano matmul input must be a matrix"));
        };
        let &[inner, width] = weight.shape().dims() else {
            return Err(Error::Contract("Nano matmul weight must be a matrix"));
        };
        if cols != inner || x.dtype() != weight.dtype() {
            return Err(Error::Contract("incompatible Nano matmul bindings"));
        }
        let mut out = self.output((rows, width), x.dtype())?;
        ops::gemm::gemm(self.ctx, GemmArgs::new(x, weight, &mut out))?;
        Ok(out)
    }

    pub fn linear(&self, x: &Tensor, name: &str) -> Result<Tensor> {
        let weight = self.weights.get(&format!("{name}.weight"))?;
        let dtype = weight.dtype();
        let x = self.cast(x, dtype)?;
        if let Some(bias) = self.weights.optional(&format!("{name}.bias")) {
            if dtype == DType::BF16 {
                let mut out =
                    self.output((x.shape().dims()[0], weight.shape().dims()[1]), dtype)?;
                ops::gemm::gemm_bias_before_rounding(
                    self.ctx,
                    ops::gemm::GemmBiasArgs {
                        gemm: GemmArgs::new(&x, weight, &mut out),
                        bias,
                    },
                )?;
                return Ok(out);
            }
            return self.add(&self.matmul(&x, weight)?, bias);
        }
        self.matmul(&x, weight)
    }

    pub fn rms(&self, x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
        let xf = self.cast(x, DType::F32)?;
        let w = self.cast(weight, DType::F32)?;
        let mut out = self.output(x.shape().clone(), DType::F32)?;
        norm::rms_norm(self.ctx, RmsNormArgs::new(&xf, &w, &mut out, eps))?;
        Ok(out)
    }

    pub fn layer_norm(&self, x: &Tensor, name: &str) -> Result<Tensor> {
        let xf = self.cast(x, DType::F32)?;
        let w = self.cast(self.weights.get(&format!("{name}.weight"))?, DType::F32)?;
        let b = self.cast(self.weights.get(&format!("{name}.bias"))?, DType::F32)?;
        let mut out = self.output(x.shape().clone(), DType::F32)?;
        norm::layer_norm(self.ctx, LayerNormArgs::new(&xf, &w, &b, &mut out, 1e-6))?;
        self.cast(&out, DType::BF16)
    }

    pub fn rotate(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let width = cos.shape().dims()[2];
        let dim = x.shape().dims()[2];
        let part = self.cast(&self.slice(x, 2, 0, width)?, DType::F32)?;
        let first = self.slice(&part, 2, 0, width / 2)?;
        let second = self.slice(&part, 2, width / 2, width / 2)?;
        let opposite = self.unary(Unary::MultiplyScalar(-1.0), &second)?;
        let rotation = self.cat(&[&opposite, &first], 2)?;
        let result = self.add(&self.mul(&part, cos)?, &self.mul(&rotation, sin)?)?;
        let result = self.cast(&result, x.dtype())?;
        if width == dim {
            Ok(result)
        } else {
            self.cat(&[&result, &self.slice(x, 2, width, dim - width)?], 2)
        }
    }

    pub fn attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: &AttentionVisibility,
    ) -> Result<Tensor> {
        let dims = q.shape().dims();
        let [queries, heads, depth]: [usize; 3] = dims
            .try_into()
            .map_err(|_| Error::Contract("Nano attention query must be TND"))?;
        let keys = k.shape().dims()[0];
        let groups = k.shape().dims()[1];
        let q = q.reshape((1, queries, heads, depth))?;
        let k = k.reshape((1, keys, groups, depth))?;
        let v = v.reshape((1, keys, groups, depth))?;
        let mut out = self.output(q.shape().clone(), DType::BF16)?;
        attention::masked_attention(self.ctx, AttentionArgs::new(&q, &k, &v, &mut out), mask)?;
        out.reshape((queries, heads * depth))
    }

    pub fn mlp(&self, x: &Tensor, prefix: &str, width: usize) -> Result<Tensor> {
        let packed = self.linear(x, &format!("{prefix}.gate_up_proj"))?;
        let gate = self.unary(Unary::Silu, &self.slice(&packed, 1, 0, width)?)?;
        let up = self.slice(&packed, 1, width, width)?;
        self.linear(&self.mul(&gate, &up)?, &format!("{prefix}.down_proj"))
    }
}
