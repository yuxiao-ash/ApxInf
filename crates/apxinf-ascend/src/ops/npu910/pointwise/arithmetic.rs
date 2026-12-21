//! Dense floating-point arithmetic for unfused device compositions.

use apxinf_core::{DType, Device, Error, Result, Storage, Tensor};

use crate::runtime::{
    acl_tensor::{run_op, AclScalar, AclTensor},
    execution::AscendNewContext,
    ffi::aclnn,
};

#[derive(Clone, Copy)]
pub enum Unary {
    Silu,
    Sigmoid,
    Exp,
    Log,
    Abs,
    Rsqrt,
    GeluExact,
    GeluTanh,
    AddScalar(f32),
    MultiplyScalar(f32),
}

#[derive(Clone, Copy)]
pub enum Binary {
    Add,
    Subtract,
    Multiply,
}

pub fn unary(ctx: &AscendNewContext, op: Unary, input: &Tensor, out: &mut Tensor) -> Result<()> {
    if input.dtype() != out.dtype() || input.shape() != out.shape() {
        return Err(Error::Contract("incompatible unary operands"));
    }
    let stream = ctx.raw_stream();
    let x = describe(ctx, input)?;
    let y = describe(ctx, out)?;
    macro_rules! call {
        ($prepare:ident, $enqueue:ident $(, $arg:expr)*) => {
            run_op(
                |ws, exec| unsafe { aclnn::$prepare(x.raw(), $($arg,)* y.raw(), ws, exec) },
                |ws, bytes, exec, stream| unsafe { aclnn::$enqueue(ws, bytes, exec, stream) },
                stream,
                stringify!($enqueue),
            ).map_err(Error::Other)
        };
    }
    match op {
        Unary::Silu => call!(aclnnSiluGetWorkspaceSize, aclnnSilu),
        Unary::Sigmoid => call!(aclnnSigmoidGetWorkspaceSize, aclnnSigmoid),
        Unary::Exp => call!(aclnnExpGetWorkspaceSize, aclnnExp),
        Unary::Log => call!(aclnnLogGetWorkspaceSize, aclnnLog),
        Unary::Abs => call!(aclnnAbsGetWorkspaceSize, aclnnAbs),
        Unary::Rsqrt => call!(aclnnRsqrtGetWorkspaceSize, aclnnRsqrt),
        Unary::GeluExact => call!(aclnnGeluGetWorkspaceSize, aclnnGelu),
        Unary::GeluTanh => call!(aclnnGeluV2GetWorkspaceSize, aclnnGeluV2, 1),
        Unary::AddScalar(value) => {
            let value = AclScalar::f32(value);
            let one = AclScalar::f32(1.0);
            call!(aclnnAddsGetWorkspaceSize, aclnnAdds, value.raw(), one.raw())
        }
        Unary::MultiplyScalar(value) => {
            let value = AclScalar::f32(value);
            call!(aclnnMulsGetWorkspaceSize, aclnnMuls, value.raw())
        }
    }
}

pub fn binary(
    ctx: &AscendNewContext,
    op: Binary,
    lhs: &Tensor,
    rhs: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    if lhs.dtype() != rhs.dtype() || lhs.dtype() != out.dtype() || lhs.shape() != out.shape() {
        return Err(Error::Contract("incompatible binary operands"));
    }
    let left = lhs.shape().dims();
    let right = rhs.shape().dims();
    if right.len() > left.len()
        || left
            .iter()
            .rev()
            .zip(right.iter().rev())
            .any(|(&a, &b)| b != 1 && a != b)
    {
        return Err(Error::Contract("invalid binary broadcast"));
    }
    let stream = ctx.raw_stream();
    let left = describe(ctx, lhs)?;
    let right = describe(ctx, rhs)?;
    let out = describe(ctx, out)?;
    let one = AclScalar::f32(1.0);
    macro_rules! call {
        ($prepare:ident, $enqueue:ident $(, $arg:expr)*) => {
            run_op(
                |ws, exec| unsafe { aclnn::$prepare(left.raw(), right.raw(), $($arg,)* out.raw(), ws, exec) },
                |ws, bytes, exec, stream| unsafe { aclnn::$enqueue(ws, bytes, exec, stream) },
                stream,
                stringify!($enqueue),
            ).map_err(Error::Other)
        };
    }
    match op {
        Binary::Add => call!(aclnnAddGetWorkspaceSize, aclnnAdd, one.raw()),
        Binary::Subtract => call!(aclnnSubGetWorkspaceSize, aclnnSub, one.raw()),
        Binary::Multiply => call!(aclnnMulGetWorkspaceSize, aclnnMul),
    }
}

fn describe(ctx: &AscendNewContext, tensor: &Tensor) -> Result<AclTensor> {
    let expected = Device::Npu(ctx.device_id());
    let Storage::Gpu { handle, device } = tensor.storage() else {
        return Err(Error::Contract("arithmetic needs NPU storage"));
    };
    if !matches!(tensor.dtype(), DType::BF16 | DType::F32)
        || tensor.device() != expected
        || *device != expected
        || handle.ptr() == 0
        || handle.len() < tensor.size_in_bytes()
    {
        return Err(Error::Contract("invalid arithmetic tensor"));
    }
    let d = AclTensor::from_device(handle.ptr(), tensor.shape(), tensor.dtype());
    if d.raw().is_null() {
        return Err(Error::Contract("invalid arithmetic tensor descriptor"));
    }
    Ok(d)
}
