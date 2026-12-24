use std::mem::MaybeUninit;
use std::ptr;

#[inline(always)]
pub(crate) fn scalar_add_row(acc: &mut [i16], row: &[i16]) {
    debug_assert_eq!(acc.len(), row.len());
    for (acc_value, row_value) in acc.iter_mut().zip(row) {
        *acc_value += *row_value;
    }
}

#[inline(always)]
pub(crate) fn scalar_sub_row(acc: &mut [i16], row: &[i16]) {
    debug_assert_eq!(acc.len(), row.len());
    for (acc_value, row_value) in acc.iter_mut().zip(row) {
        *acc_value -= *row_value;
    }
}

#[inline(always)]
pub(crate) fn scalar_copy_update(
    dst: &mut [i16],
    src: &[i16],
    remove0: &[i16],
    remove1: &[i16],
    add: &[i16],
) {
    debug_assert_eq!(dst.len(), src.len());
    debug_assert_eq!(dst.len(), remove0.len());
    debug_assert_eq!(dst.len(), remove1.len());
    debug_assert_eq!(dst.len(), add.len());

    for index in 0..dst.len() {
        dst[index] = src[index]
            .wrapping_sub(remove0[index])
            .wrapping_sub(remove1[index])
            .wrapping_add(add[index]);
    }
}

#[inline(always)]
pub(crate) fn scalar_add_i8_row(acc: &mut [i16], row: &[i8]) {
    debug_assert_eq!(acc.len(), row.len());
    for (acc_value, row_value) in acc.iter_mut().zip(row) {
        *acc_value += i16::from(*row_value);
    }
}

#[inline(always)]
pub(crate) fn scalar_sub_i8_row(acc: &mut [i16], row: &[i8]) {
    debug_assert_eq!(acc.len(), row.len());
    for (acc_value, row_value) in acc.iter_mut().zip(row) {
        *acc_value -= i16::from(*row_value);
    }
}

#[inline(always)]
pub(crate) fn scalar_forward_base_crelu(
    stm: &[i16],
    ntm: &[i16],
    out_w: &[i16],
    h: usize,
    use_screlu: bool,
) -> i64 {
    let mut sum = 0i64;

    if use_screlu {
        for j in 0..h {
            let v = stm[j].clamp(0, crate::nnue::simd::QA as i16) as i64;
            sum += v * v * out_w[j] as i64;
        }
        for j in 0..h {
            let v = ntm[j].clamp(0, crate::nnue::simd::QA as i16) as i64;
            sum += v * v * out_w[h + j] as i64;
        }
        return sum;
    }

    for j in 0..h {
        let v = (stm[j] as i32).clamp(0, crate::nnue::simd::QA) as i64;
        sum += v * out_w[j] as i64;
    }
    for j in 0..h {
        let v = (ntm[j] as i32).clamp(0, crate::nnue::simd::QA) as i64;
        sum += v * out_w[h + j] as i64;
    }

    sum
}

#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub(crate) fn scalar_l1_matmul(
    sp: &[u8],
    np: &[u8],
    l1_total: usize,
    l1: usize,
    l1_off: usize,
    pw: usize,
    pw_scale: i32,
    l1_weights: &[i16],
    l1_biases: &[i16],
    out: &mut [MaybeUninit<i32>],
) {
    for i in 0..l1 {
        let gi = l1_off + i;
        let mut sum = l1_biases[gi] as i32 * pw_scale;
        for j in 0..pw {
            sum += sp[j] as i32 * l1_weights[j * l1_total + gi] as i32;
            sum += np[j] as i32 * l1_weights[(pw + j) * l1_total + gi] as i32;
        }
        out[i].write(sum);
    }
}

#[inline(always)]
pub(crate) fn scalar_screlu_activation(
    hidden: &[i32],
    pw_scale: i32,
    qa_l1: i32,
    out: &mut [MaybeUninit<f32>],
) {
    let qf = qa_l1 as f32;
    let qsq = qf * qf;
    for (hidden_value, out_value) in hidden.iter().zip(out.iter_mut()) {
        let v = (*hidden_value / pw_scale).clamp(0, qa_l1);
        out_value.write((v * v) as f32 / qsq);
    }
}

#[inline(always)]
pub(crate) fn scalar_pairwise_pack(input: &[i16], pw: usize, out: &mut [MaybeUninit<u8>]) {
    debug_assert!(pw <= out.len());
    for i in 0..pw {
        let a = (input[i] as i32).clamp(0, crate::nnue::simd::QA);
        let b = (input[i + pw] as i32).clamp(0, crate::nnue::simd::QA);
        out[i].write(((a * b) >> crate::nnue::simd::FT_SHIFT) as u8);
    }
}

#[inline(always)]
pub(crate) fn scalar_pairwise_pack_with_threats(
    input: &[i16],
    threats: &[i16],
    pw: usize,
    out: &mut [MaybeUninit<u8>],
) {
    debug_assert!(pw <= out.len());
    for i in 0..pw {
        let a = (input[i] as i32 + threats[i] as i32).clamp(0, crate::nnue::simd::QA);
        let b = (input[i + pw] as i32 + threats[i + pw] as i32).clamp(0, crate::nnue::simd::QA);
        out[i].write(((a * b) >> crate::nnue::simd::FT_SHIFT) as u8);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn scalar_forward_l2(
    l1_out: &[f32],
    l2_weights: &[f32],
    l2_biases: &[f32],
    l2: usize,
    l2_total: usize,
    l2_off: usize,
    out_weights: &[f32],
    out_bias: f32,
    crelu: bool,
    scratch: &mut [MaybeUninit<f32>],
) -> f32 {
    debug_assert!(l2 <= scratch.len());
    for (slot, bias) in scratch[..l2]
        .iter_mut()
        .zip(&l2_biases[l2_off..l2_off + l2])
    {
        slot.write(*bias);
    }
    let h2 = unsafe { assume_init_mut_slice(&mut scratch[..l2]) };

    for (i, &l1_value) in l1_out.iter().enumerate() {
        if l1_value == 0.0 {
            continue;
        }
        let w_base = i * l2_total + l2_off;
        let w_row = &l2_weights[w_base..w_base + l2];
        for (h_value, w_value) in h2.iter_mut().zip(w_row) {
            *h_value += l1_value * *w_value;
        }
    }

    let mut result = out_bias;
    for (h_value, w_value) in h2.iter().zip(out_weights) {
        let v = h_value.clamp(0.0, 1.0);
        result += (if crelu { v } else { v * v }) * *w_value;
    }
    result
}

#[inline(always)]
unsafe fn assume_init_mut_slice<T>(values: &mut [MaybeUninit<T>]) -> &mut [T] {
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr() as *mut T, values.len()) }
}

#[inline(always)]
pub(crate) fn write_f32_array<const LANES: usize>(
    out: &mut [MaybeUninit<f32>; LANES],
    values: [f32; LANES],
) {
    unsafe {
        ptr::write(out.as_mut_ptr() as *mut [f32; LANES], values);
    }
}

#[inline(always)]
pub(crate) fn write_u8_array<const LANES: usize>(
    out: &mut [MaybeUninit<u8>; LANES],
    values: [u8; LANES],
) {
    unsafe {
        ptr::write(out.as_mut_ptr() as *mut [u8; LANES], values);
    }
}
