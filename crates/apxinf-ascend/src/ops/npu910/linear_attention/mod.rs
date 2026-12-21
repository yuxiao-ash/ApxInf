//! Device-composed reference Gated Delta rule for Ascend 910.

mod native;

use apxinf_core::{DType, Device, Error, Result, Shape, Storage, Tensor};

use crate::runtime::{
    acl_tensor::AclTensor,
    execution::{transfers::to_npu, AscendNewContext},
};

use native::StreamOps;

/// Single-sequence, contiguous TND operands. Query and key have already been
/// L2-normalized. Beta is BF16; log decay is F32. Both gates are TN.
pub struct GatedDeltaRuleArgs<'a> {
    pub query: &'a Tensor,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub beta: &'a Tensor,
    pub log_decay: &'a Tensor,
    pub output: &'a mut Tensor,
}

const HEADS: usize = 16;
const WIDTH: usize = 128;

/// An FP32 recurrent baseline composed from CANN operators. The profile owns
/// its initial state and scratch and starts each invocation from zero state.
pub struct GatedDeltaRule<'ctx> {
    ctx: &'ctx AscendNewContext,
    tokens: usize,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    beta: Tensor,
    decay: Tensor,
    result: Tensor,
    initial: Tensor,
    state: Tensor,
    decayed_state: Tensor,
    update: Tensor,
    prediction: Tensor,
    innovation: Tensor,
    weighted_innovation: Tensor,
    scaled_query: Tensor,
}

impl<'ctx> GatedDeltaRule<'ctx> {
    pub fn prepare(
        ctx: &'ctx AscendNewContext,
        tokens: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> Result<Self> {
        if tokens == 0 || tokens > i32::MAX as usize || key_heads != HEADS || value_heads != HEADS {
            return Err(Error::Contract(
                "910 gated delta rule requires one nonempty sequence and 16 heads",
            ));
        }
        super::super::validate_device(ctx)?;
        ctx.ensure_context();
        let activation = Shape::from((tokens, HEADS, WIDTH));
        let gate = Shape::from((tokens, HEADS));
        let state = Shape::from((HEADS, WIDTH, WIDTH));
        let row = Shape::from((HEADS, 1, WIDTH));
        let initial = ctx.retain_output(&to_npu(
            &Tensor::zeros(state.clone(), DType::F32),
            ctx.device_id(),
        )?)?;
        let alloc = |shape: &Shape| ctx.allocate_output(shape.clone(), DType::F32);
        Ok(Self {
            ctx,
            tokens,
            query: alloc(&activation)?,
            key: alloc(&activation)?,
            value: alloc(&activation)?,
            beta: alloc(&gate)?,
            decay: alloc(&gate)?,
            result: alloc(&activation)?,
            initial,
            state: alloc(&state)?,
            decayed_state: alloc(&state)?,
            update: alloc(&state)?,
            prediction: alloc(&row)?,
            innovation: alloc(&row)?,
            weighted_innovation: alloc(&row)?,
            scaled_query: alloc(&row)?,
        })
    }

    /// Submit on the bound stream. Run under an execution session for capture.
    /// The session, operands and plan must remain alive through completion.
    pub fn enqueue(&mut self, args: GatedDeltaRuleArgs<'_>) -> Result<()> {
        let act = [self.tokens, HEADS, WIDTH];
        let gate = [self.tokens, HEADS];
        let output = self.address(args.output, &act, DType::BF16)?;
        let operands = [
            (args.query, act.as_slice(), DType::BF16),
            (args.key, act.as_slice(), DType::BF16),
            (args.value, act.as_slice(), DType::BF16),
            (args.beta, gate.as_slice(), DType::BF16),
            (args.log_decay, gate.as_slice(), DType::F32),
        ];
        let stream = StreamOps::new(self.ctx.raw_stream());
        let mut inputs = Vec::with_capacity(operands.len());
        for (tensor, shape, dtype) in operands {
            let range = self.address(tensor, shape, dtype)?;
            if range.start < output.end && output.start < range.end {
                return Err(Error::Contract(
                    "gated delta rule output overlaps an operand",
                ));
            }
            inputs.push(describe(range.start, tensor.shape(), dtype)?);
        }
        for (input, scratch) in inputs
            .iter()
            .zip([&self.query, &self.key, &self.value, &self.beta])
        {
            stream.cast(input, &self.descriptor(scratch)?, DType::F32)?;
        }
        stream.exp(&inputs[4], &self.descriptor(&self.decay)?)?;
        let state = self.descriptor(&self.state)?;
        let initial = self.descriptor(&self.initial)?;
        let decayed = self.descriptor(&self.decayed_state)?;
        let update = self.descriptor(&self.update)?;
        let prediction = self.descriptor(&self.prediction)?;
        let innovation = self.descriptor(&self.innovation)?;
        let weighted = self.descriptor(&self.weighted_innovation)?;
        let query = self.descriptor(&self.scaled_query)?;
        for token in 0..self.tokens {
            let q = self.row(&self.query, token, (HEADS, 1, WIDTH))?;
            let k_row = self.row(&self.key, token, (HEADS, 1, WIDTH))?;
            let k_column = self.row(&self.key, token, (HEADS, WIDTH, 1))?;
            let v = self.row(&self.value, token, (HEADS, 1, WIDTH))?;
            let beta = self.row(&self.beta, token, (HEADS, 1, 1))?;
            let decay = self.row(&self.decay, token, (HEADS, 1, 1))?;
            let y = self.row(&self.result, token, (HEADS, 1, WIDTH))?;
            let previous = if token == 0 { &initial } else { &state };
            stream.multiply(previous, &decay, &decayed)?;
            stream.matmul(&k_row, &decayed, &prediction)?;
            stream.subtract(&v, &prediction, &innovation)?;
            stream.multiply(&innovation, &beta, &weighted)?;
            stream.matmul(&k_column, &weighted, &update)?;
            stream.add(&decayed, &update, &state)?;
            stream.scale(&q, 1.0 / (WIDTH as f32).sqrt(), &query)?;
            stream.matmul(&query, &state, &y)?;
        }
        stream.cast(
            &self.descriptor(&self.result)?,
            &describe(output.start, args.output.shape(), DType::BF16)?,
            DType::BF16,
        )
    }

    fn row(
        &self,
        buffer: &Tensor,
        token: usize,
        shape: (usize, usize, usize),
    ) -> Result<AclTensor> {
        let extent = self.address(buffer, buffer.shape().dims(), DType::F32)?;
        let shape = Shape::from(shape);
        let row_bytes = shape.numel() * DType::F32.size_in_bytes();
        let offset = token * row_bytes;
        if offset + row_bytes > extent.len() {
            return Err(Error::Contract("invalid gated delta row extent"));
        }
        describe(extent.start + offset, &shape, DType::F32)
    }

    fn descriptor(&self, tensor: &Tensor) -> Result<AclTensor> {
        let address = self.address(tensor, tensor.shape().dims(), tensor.dtype())?;
        describe(address.start, tensor.shape(), tensor.dtype())
    }

    fn address(
        &self,
        tensor: &Tensor,
        shape: &[usize],
        dtype: DType,
    ) -> Result<std::ops::Range<usize>> {
        let expected = Device::Npu(self.ctx.device_id());
        let Storage::Gpu { handle, device } = tensor.storage() else {
            return Err(Error::Contract("gated delta rule requires device storage"));
        };
        if tensor.device() != expected
            || *device != expected
            || tensor.dtype() != dtype
            || tensor.shape().dims() != shape
            || handle.ptr() == 0
        {
            return Err(Error::Contract("incompatible gated delta rule operand"));
        }
        let bytes = tensor.size_in_bytes();
        let end = handle
            .ptr()
            .checked_add(bytes)
            .filter(|_| handle.len() >= bytes)
            .ok_or(Error::Contract("invalid gated delta rule storage extent"))?;
        Ok(handle.ptr()..end)
    }
}

fn describe(address: usize, shape: &Shape, dtype: DType) -> Result<AclTensor> {
    let value = AclTensor::from_device(address, shape, dtype);
    if value.raw().is_null() {
        return Err(Error::Contract(
            "could not describe gated delta rule operand",
        ));
    }
    Ok(value)
}
