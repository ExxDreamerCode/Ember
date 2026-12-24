use crate::nnue::simd::{F32_LANES_512, I16_LANES_512, I32_LANES, I32_LANES_512, QA};
use std::mem::MaybeUninit;
use std::simd::prelude::{SimdFloat, SimdInt, SimdOrd};
use std::simd::{simd_swizzle, Simd};

type I16x512 = Simd<i16, I16_LANES_512>;
type I16x8 = Simd<i16, I32_LANES>;
type I16x16 = Simd<i16, I32_LANES_512>;
type I32x512 = Simd<i32, I32_LANES_512>;
type F32x512 = Simd<f32, I32_LANES_512>;

#[inline(always)]
pub(crate) fn simd512_add_row(acc: &mut [i16], row: &[i16]) {
    debug_assert_eq!(acc.len(), row.len());

    let (acc_chunks, acc_tail) = acc.as_chunks_mut::<I16_LANES_512>();
    let (row_chunks, row_tail) = row.as_chunks::<I16_LANES_512>();
    for (acc_chunk, row_chunk) in acc_chunks.iter_mut().zip(row_chunks) {
        let sum = I16x512::from_array(*acc_chunk) + I16x512::from_array(*row_chunk);
        *acc_chunk = sum.to_array();
    }
    for (acc_value, row_value) in acc_tail.iter_mut().zip(row_tail) {
        *acc_value += *row_value;
    }
}

#[inline(always)]
pub(crate) fn simd512_sub_row(acc: &mut [i16], row: &[i16]) {
    debug_assert_eq!(acc.len(), row.len());

    let (acc_chunks, acc_tail) = acc.as_chunks_mut::<I16_LANES_512>();
    let (row_chunks, row_tail) = row.as_chunks::<I16_LANES_512>();
    for (acc_chunk, row_chunk) in acc_chunks.iter_mut().zip(row_chunks) {
        let sum = I16x512::from_array(*acc_chunk) - I16x512::from_array(*row_chunk);
        *acc_chunk = sum.to_array();
    }
    for (acc_value, row_value) in acc_tail.iter_mut().zip(row_tail) {
        *acc_value -= *row_value;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn simd512_forward_base_crelu(
    stm: &[i16],
    ntm: &[i16],
    out_w: &[i16],
    h: usize,
    use_screlu: bool,
    screlu_i32_output_safe: bool,
) -> i64 {
    let mut sum = 0i64;

    let (stm_chunks, stm_tail) = stm[..h].as_chunks::<I16_LANES_512>();
    let (ntm_chunks, ntm_tail) = ntm[..h].as_chunks::<I16_LANES_512>();
    let (sw_chunks, sw_tail) = out_w[..h].as_chunks::<I16_LANES_512>();
    let (nw_chunks, nw_tail) = out_w[h..h + h].as_chunks::<I16_LANES_512>();

    if use_screlu {
        for (((stm_chunk, ntm_chunk), sw_chunk), nw_chunk) in stm_chunks
            .iter()
            .zip(ntm_chunks)
            .zip(sw_chunks)
            .zip(nw_chunks)
        {
            if screlu_i32_output_safe {
                sum += dot_screlu_i16_512_i32(
                    I16x512::from_array(*stm_chunk),
                    I16x512::from_array(*sw_chunk),
                );
                sum += dot_screlu_i16_512_i32(
                    I16x512::from_array(*ntm_chunk),
                    I16x512::from_array(*nw_chunk),
                );
            } else {
                sum += dot_screlu_i16_512(
                    I16x512::from_array(*stm_chunk),
                    I16x512::from_array(*sw_chunk),
                );
                sum += dot_screlu_i16_512(
                    I16x512::from_array(*ntm_chunk),
                    I16x512::from_array(*nw_chunk),
                );
            }
        }

        for (((stm_value, ntm_value), sw_value), nw_value) in
            stm_tail.iter().zip(ntm_tail).zip(sw_tail).zip(nw_tail)
        {
            let v = (*stm_value as i32).clamp(0, QA) as i64;
            sum += v * v * *sw_value as i64;
            let v = (*ntm_value as i32).clamp(0, QA) as i64;
            sum += v * v * *nw_value as i64;
        }

        return sum;
    }

    for (((stm_chunk, ntm_chunk), sw_chunk), nw_chunk) in stm_chunks
        .iter()
        .zip(ntm_chunks)
        .zip(sw_chunks)
        .zip(nw_chunks)
    {
        let sc = clamp_crelu_i16_512(I16x512::from_array(*stm_chunk));
        let nc = clamp_crelu_i16_512(I16x512::from_array(*ntm_chunk));
        let sw = I16x512::from_array(*sw_chunk);
        let nw = I16x512::from_array(*nw_chunk);
        sum += dot_i16_512(sc, sw);
        sum += dot_i16_512(nc, nw);
    }

    for (((stm_value, ntm_value), sw_value), nw_value) in
        stm_tail.iter().zip(ntm_tail).zip(sw_tail).zip(nw_tail)
    {
        let v = (*stm_value as i32).clamp(0, QA) as i64;
        sum += v * *sw_value as i64;
        let v = (*ntm_value as i32).clamp(0, QA) as i64;
        sum += v * *nw_value as i64;
    }

    sum
}

#[inline(always)]
#[allow(clippy::too_many_arguments, unused_unsafe)]
pub(crate) fn simd512_l1_matmul(
    sp: &[u8],
    np: &[u8],
    l1_total: usize,
    _l1: usize,
    l1_off: usize,
    pw: usize,
    pw_scale: i32,
    l1_weights: &[i16],
    l1_biases: &[i16],
    out: &mut [MaybeUninit<i32>],
) {
    let (out_chunks, out_tail) = out.as_chunks_mut::<I32_LANES_512>();
    for (chunk_idx, out_chunk) in out_chunks.iter_mut().enumerate() {
        let i = chunk_idx * I32_LANES_512;
        let bias = unsafe { load_i16_i32_512(l1_biases, l1_off + i) } * I32x512::splat(pw_scale);
        let mut s_acc = I32x512::splat(0);
        let mut n_acc = I32x512::splat(0);

        for j in 0..pw {
            let sw = unsafe { load_i16_i32_512(l1_weights, j * l1_total + l1_off + i) };
            let nw = unsafe { load_i16_i32_512(l1_weights, (pw + j) * l1_total + l1_off + i) };

            s_acc += I32x512::splat(sp[j] as i32) * sw;
            n_acc += I32x512::splat(np[j] as i32) * nw;
        }

        write_i32_array(out_chunk, (bias + s_acc + n_acc).to_array());
    }

    for (i, out_value) in (out_chunks.len() * I32_LANES_512..).zip(out_tail.iter_mut()) {
        let gi = l1_off + i;
        let mut s_sum = 0i32;
        let mut n_sum = 0i32;
        for j in 0..pw {
            s_sum += sp[j] as i32 * l1_weights[j * l1_total + gi] as i32;
            n_sum += np[j] as i32 * l1_weights[(pw + j) * l1_total + gi] as i32;
        }
        out_value.write(l1_biases[gi] as i32 * pw_scale + s_sum + n_sum);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments, unused_unsafe)]
pub(crate) fn simd512_forward_l2(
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
        let l1v = F32x512::splat(l1_value);
        let w_base = i * l2_total + l2_off;
        let w_row = &l2_weights[w_base..w_base + l2];
        let (h_chunks, h_tail) = h2.as_chunks_mut::<F32_LANES_512>();
        let (w_chunks, w_tail) = w_row.as_chunks::<F32_LANES_512>();
        for (h_chunk, w_chunk) in h_chunks.iter_mut().zip(w_chunks) {
            let h = F32x512::from_array(*h_chunk);
            let w = F32x512::from_array(*w_chunk);
            *h_chunk = (l1v * w + h).to_array();
        }
        for (h_value, w_value) in h_tail.iter_mut().zip(w_tail) {
            *h_value += l1_value * *w_value;
        }
    }

    let zero = F32x512::splat(0.0);
    let one = F32x512::splat(1.0);
    let (h_chunks, h_tail) = h2.as_chunks_mut::<F32_LANES_512>();
    for h_chunk in h_chunks {
        let h = F32x512::from_array(*h_chunk).simd_clamp(zero, one);
        *h_chunk = if crelu {
            h.to_array()
        } else {
            (h * h).to_array()
        };
    }
    for h_value in h_tail {
        let v = h_value.clamp(0.0, 1.0);
        *h_value = if crelu { v } else { v * v };
    }

    let mut of = F32x512::splat(0.0);
    let (h_chunks, h_tail) = h2.as_chunks::<F32_LANES_512>();
    let (w_chunks, w_tail) = out_weights[..l2].as_chunks::<F32_LANES_512>();
    for (h_chunk, w_chunk) in h_chunks.iter().zip(w_chunks) {
        let h = F32x512::from_array(*h_chunk);
        let w = F32x512::from_array(*w_chunk);
        of += h * w;
    }
    let mut result = out_bias + of.reduce_sum();
    for (h_value, w_value) in h_tail.iter().zip(w_tail) {
        result += *h_value * *w_value;
    }

    result
}

#[inline(always)]
unsafe fn load_i16_i32_512(slice: &[i16], offset: usize) -> I32x512 {
    debug_assert!(offset + I32_LANES_512 <= slice.len());
    let ptr = unsafe { slice.as_ptr().add(offset) as *const [i16; I32_LANES_512] };
    Simd::<i16, I32_LANES_512>::from_array(unsafe { std::ptr::read_unaligned(ptr) }).cast()
}

#[inline(always)]
fn write_i32_array<const LANES: usize>(out: &mut [MaybeUninit<i32>; LANES], values: [i32; LANES]) {
    unsafe {
        std::ptr::write(out.as_mut_ptr() as *mut [i32; LANES], values);
    }
}

#[inline(always)]
#[allow(unused_unsafe)]
fn assume_init_mut_slice<T>(values: &mut [MaybeUninit<T>]) -> &mut [T] {
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr() as *mut T, values.len()) }
}

#[inline(always)]
fn dot_i16_512(a: I16x512, b: I16x512) -> i64 {
    let a_lo: I16x16 = simd_swizzle!(a, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
    let a_hi: I16x16 = simd_swizzle!(
        a,
        [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
    );
    let b_lo: I16x16 = simd_swizzle!(b, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
    let b_hi: I16x16 = simd_swizzle!(
        b,
        [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
    );
    let products =
        a_lo.cast::<i32>() * b_lo.cast::<i32>() + a_hi.cast::<i32>() * b_hi.cast::<i32>();
    products.reduce_sum() as i64
}

#[inline(always)]
fn dot_screlu_i16x8(values: I16x8, weights: I16x8) -> i64 {
    let values = values
        .cast::<i32>()
        .simd_clamp(Simd::<i32, 8>::splat(0), Simd::<i32, 8>::splat(QA));
    let products = values * values * weights.cast::<i32>();
    products.reduce_sum() as i64
}

#[inline(always)]
fn dot_screlu_i16x8_i32(values: I16x8, weights: I16x8) -> i64 {
    let values = values
        .cast::<i32>()
        .simd_clamp(Simd::<i32, 8>::splat(0), Simd::<i32, 8>::splat(QA));
    let products = values * values * weights.cast::<i32>();
    products.reduce_sum() as i64
}

#[inline(always)]
fn dot_screlu_i16_512(values: I16x512, weights: I16x512) -> i64 {
    let values_0: I16x8 = simd_swizzle!(values, [0, 1, 2, 3, 4, 5, 6, 7]);
    let values_1: I16x8 = simd_swizzle!(values, [8, 9, 10, 11, 12, 13, 14, 15]);
    let values_2: I16x8 = simd_swizzle!(values, [16, 17, 18, 19, 20, 21, 22, 23]);
    let values_3: I16x8 = simd_swizzle!(values, [24, 25, 26, 27, 28, 29, 30, 31]);
    let weights_0: I16x8 = simd_swizzle!(weights, [0, 1, 2, 3, 4, 5, 6, 7]);
    let weights_1: I16x8 = simd_swizzle!(weights, [8, 9, 10, 11, 12, 13, 14, 15]);
    let weights_2: I16x8 = simd_swizzle!(weights, [16, 17, 18, 19, 20, 21, 22, 23]);
    let weights_3: I16x8 = simd_swizzle!(weights, [24, 25, 26, 27, 28, 29, 30, 31]);
    dot_screlu_i16x8(values_0, weights_0)
        + dot_screlu_i16x8(values_1, weights_1)
        + dot_screlu_i16x8(values_2, weights_2)
        + dot_screlu_i16x8(values_3, weights_3)
}

#[inline(always)]
fn dot_screlu_i16_512_i32(values: I16x512, weights: I16x512) -> i64 {
    let values_0: I16x8 = simd_swizzle!(values, [0, 1, 2, 3, 4, 5, 6, 7]);
    let values_1: I16x8 = simd_swizzle!(values, [8, 9, 10, 11, 12, 13, 14, 15]);
    let values_2: I16x8 = simd_swizzle!(values, [16, 17, 18, 19, 20, 21, 22, 23]);
    let values_3: I16x8 = simd_swizzle!(values, [24, 25, 26, 27, 28, 29, 30, 31]);
    let weights_0: I16x8 = simd_swizzle!(weights, [0, 1, 2, 3, 4, 5, 6, 7]);
    let weights_1: I16x8 = simd_swizzle!(weights, [8, 9, 10, 11, 12, 13, 14, 15]);
    let weights_2: I16x8 = simd_swizzle!(weights, [16, 17, 18, 19, 20, 21, 22, 23]);
    let weights_3: I16x8 = simd_swizzle!(weights, [24, 25, 26, 27, 28, 29, 30, 31]);
    dot_screlu_i16x8_i32(values_0, weights_0)
        + dot_screlu_i16x8_i32(values_1, weights_1)
        + dot_screlu_i16x8_i32(values_2, weights_2)
        + dot_screlu_i16x8_i32(values_3, weights_3)
}

#[inline(always)]
fn clamp_crelu_i16_512(value: I16x512) -> I16x512 {
    value.simd_clamp(I16x512::splat(0), I16x512::splat(QA as i16))
}
