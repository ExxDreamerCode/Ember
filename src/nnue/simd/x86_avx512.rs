#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2,fma,lzcnt,popcnt")]
#[inline]
pub(crate) unsafe fn simd_add_row_x86_avx512(acc: &mut [i16], row: &[i16]) {
    crate::nnue::simd::simd512::simd512_add_row(acc, row)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2,fma,lzcnt,popcnt")]
#[inline]
pub(crate) unsafe fn simd_sub_row_x86_avx512(acc: &mut [i16], row: &[i16]) {
    crate::nnue::simd::simd512::simd512_sub_row(acc, row)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2,fma,lzcnt,popcnt")]
#[inline]
pub(crate) unsafe fn simd_copy_update_x86_avx512(
    dst: &mut [i16],
    src: &[i16],
    remove0: &[i16],
    remove1: &[i16],
    add: &[i16],
) {
    crate::nnue::simd::simd512_copy_update(dst, src, remove0, remove1, add)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2,fma,lzcnt,popcnt")]
#[inline]
pub(crate) unsafe fn simd_forward_base_crelu_x86_avx512(
    stm: &[i16],
    ntm: &[i16],
    out_w: &[i16],
    h: usize,
    use_screlu: bool,
    screlu_i32_output_safe: bool,
    _screlu_i32_accumulator_safe: bool,
) -> i64 {
    crate::nnue::simd::simd512::simd512_forward_base_crelu(
        stm,
        ntm,
        out_w,
        h,
        use_screlu,
        screlu_i32_output_safe,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2,fma,lzcnt,popcnt")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn simd_l1_matmul_x86_avx512(
    sp: &[u8],
    np: &[u8],
    l1_total: usize,
    l1: usize,
    l1_off: usize,
    pw: usize,
    pw_scale: i32,
    l1_weights: &[i16],
    l1_biases: &[i16],
    out: &mut [std::mem::MaybeUninit<i32>],
) {
    crate::nnue::simd::simd512::simd512_l1_matmul(
        sp, np, l1_total, l1, l1_off, pw, pw_scale, l1_weights, l1_biases, out,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2,fma,lzcnt,popcnt")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn simd_forward_l2_x86_avx512(
    l1_out: &[f32],
    l2_weights: &[f32],
    l2_biases: &[f32],
    l2: usize,
    l2_total: usize,
    l2_off: usize,
    out_weights: &[f32],
    out_bias: f32,
    crelu: bool,
    scratch: &mut [std::mem::MaybeUninit<f32>],
) -> f32 {
    crate::nnue::simd::simd512::simd512_forward_l2(
        l1_out,
        l2_weights,
        l2_biases,
        l2,
        l2_total,
        l2_off,
        out_weights,
        out_bias,
        crelu,
        scratch,
    )
}
