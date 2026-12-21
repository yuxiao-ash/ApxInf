use apxinf_core::{Device, Error, Result, Storage, Tensor};

use crate::runtime::{
    acl_tensor::{run_op, AclTensor},
    execution::AscendNewContext,
    ffi::aclnn,
};

/// Copy a contiguous interval along one dimension into a dense result.
pub fn slice(
    ctx: &AscendNewContext,
    input: &Tensor,
    axis: usize,
    start: usize,
    out: &mut Tensor,
) -> Result<()> {
    let source = input.shape().dims();
    let result = out.shape().dims();
    let end = result
        .get(axis)
        .and_then(|&size| start.checked_add(size))
        .ok_or(Error::Contract("invalid slice axis or end"))?;
    if input.dtype() != out.dtype()
        || source.len() != result.len()
        || source.get(axis).is_none_or(|&size| end > size)
        || source
            .iter()
            .zip(result)
            .enumerate()
            .any(|(dim, (a, b))| dim != axis && a != b)
        || end == start
    {
        return Err(Error::Contract("invalid slice bindings"));
    }
    let stream = ctx.raw_stream();
    let describe = |tensor: &Tensor| {
        let Storage::Gpu { handle, device } = tensor.storage() else {
            return Err(Error::Contract("slice needs device storage"));
        };
        let expected = Device::Npu(ctx.device_id());
        if *device != expected
            || tensor.device() != expected
            || handle.ptr() == 0
            || handle.len() < tensor.size_in_bytes()
        {
            return Err(Error::Contract("invalid slice storage"));
        }
        Ok(AclTensor::from_device(
            handle.ptr(),
            tensor.shape(),
            tensor.dtype(),
        ))
    };
    let x = describe(input)?;
    let y = describe(out)?;
    run_op(
        |ws, exec| unsafe {
            aclnn::aclnnSliceGetWorkspaceSize(
                x.raw(),
                axis as i64,
                start as i64,
                end as i64,
                1,
                y.raw(),
                ws,
                exec,
            )
        },
        |ws, bytes, exec, stream| unsafe { aclnn::aclnnSlice(ws, bytes, exec, stream) },
        stream,
        "aclnnSlice",
    )
    .map_err(Error::Other)
}
