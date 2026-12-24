#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
macro_rules! add_i32x8_to_i64x4_sum_x86_v3 {
    ($sum:expr, $products:expr) => {{
        let products_lo = _mm256_castsi256_si128($products);
        let products_hi = _mm256_extracti128_si256::<1>($products);
        let sum = _mm256_add_epi64($sum, _mm256_cvtepi32_epi64(products_lo));
        _mm256_add_epi64(sum, _mm256_cvtepi32_epi64(products_hi))
    }};
}

#[cfg(target_arch = "x86_64")]
macro_rules! add_screlu_i16x16_to_i64x4_sum_x86_v3 {
    ($sum:expr, $values:expr, $weights:expr) => {{
        let values = _mm256_loadu_si256($values.cast());
        let weights = _mm256_loadu_si256($weights.cast());
        let values = _mm256_min_epi16(
            _mm256_max_epi16(values, _mm256_setzero_si256()),
            _mm256_set1_epi16(crate::nnue::simd::QA as i16),
        );

        let values_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(values));
        let values_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(values));
        let weights_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(weights));
        let weights_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(weights));

        let products_lo = _mm256_mullo_epi32(_mm256_mullo_epi32(values_lo, values_lo), weights_lo);
        let products_hi = _mm256_mullo_epi32(_mm256_mullo_epi32(values_hi, values_hi), weights_hi);
        let sum = add_i32x8_to_i64x4_sum_x86_v3!($sum, products_lo);
        add_i32x8_to_i64x4_sum_x86_v3!(sum, products_hi)
    }};
}

#[cfg(target_arch = "x86_64")]
macro_rules! add_screlu_i16x16_to_i32x8_sum_x86_v3 {
    ($sum:expr, $values:expr, $weights:expr) => {{
        let values = _mm256_loadu_si256($values.cast());
        let weights = _mm256_loadu_si256($weights.cast());
        let values = _mm256_min_epi16(
            _mm256_max_epi16(values, _mm256_setzero_si256()),
            _mm256_set1_epi16(crate::nnue::simd::QA as i16),
        );

        let values_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(values));
        let values_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(values));
        let weights_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(weights));
        let weights_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(weights));

        let products_lo = _mm256_mullo_epi32(_mm256_mullo_epi32(values_lo, values_lo), weights_lo);
        let products_hi = _mm256_mullo_epi32(_mm256_mullo_epi32(values_hi, values_hi), weights_hi);
        _mm256_add_epi32($sum, _mm256_add_epi32(products_lo, products_hi))
    }};
}

#[cfg(target_arch = "x86_64")]
macro_rules! dot_screlu_i32_safe_i16x16_x86_v3 {
    ($values:expr, $weights:expr) => {{
        let values = _mm256_loadu_si256($values.cast());
        let weights = _mm256_loadu_si256($weights.cast());
        let values = _mm256_min_epi16(
            _mm256_max_epi16(values, _mm256_setzero_si256()),
            _mm256_set1_epi16(crate::nnue::simd::QA as i16),
        );

        let values_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(values));
        let values_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(values));
        let weights_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(weights));
        let weights_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(weights));

        let products_lo = _mm256_mullo_epi32(_mm256_mullo_epi32(values_lo, values_lo), weights_lo);
        let products_hi = _mm256_mullo_epi32(_mm256_mullo_epi32(values_hi, values_hi), weights_hi);
        let products = _mm256_add_epi32(products_lo, products_hi);
        let sums = _mm256_hadd_epi32(products, products);
        let sums = _mm256_hadd_epi32(sums, sums);
        let lo = _mm256_castsi256_si128(sums);
        let hi = _mm256_extracti128_si256::<1>(sums);
        let total = _mm_add_epi32(lo, hi);
        _mm_cvtsi128_si32(total) as i64
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,bmi1,bmi2,fma,lzcnt,popcnt")]
#[inline]
pub(crate) unsafe fn simd_add_row_x86_v3(acc: &mut [i16], row: &[i16]) {
    crate::nnue::simd::simd256::simd_add_row(acc, row)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,bmi1,bmi2,fma,lzcnt,popcnt")]
#[inline]
pub(crate) unsafe fn simd_sub_row_x86_v3(acc: &mut [i16], row: &[i16]) {
    crate::nnue::simd::simd256::simd_sub_row(acc, row)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,bmi1,bmi2,fma,lzcnt,popcnt")]
#[inline]
pub(crate) unsafe fn simd_copy_update_x86_v3(
    dst: &mut [i16],
    src: &[i16],
    remove0: &[i16],
    remove1: &[i16],
    add: &[i16],
) {
    crate::nnue::simd::simd_copy_update(dst, src, remove0, remove1, add)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,bmi1,bmi2,fma,lzcnt,popcnt")]
#[inline]
pub(crate) unsafe fn simd_forward_base_crelu_x86_v3(
    stm: &[i16],
    ntm: &[i16],
    out_w: &[i16],
    h: usize,
    use_screlu: bool,
    screlu_i32_output_safe: bool,
    screlu_i32_accumulator_safe: bool,
) -> i64 {
    if use_screlu {
        if screlu_i32_accumulator_safe {
            let chunked_len = h / crate::nnue::simd::I16_LANES * crate::nnue::simd::I16_LANES;
            let mut sum = _mm256_setzero_si256();

            for offset in (0..chunked_len).step_by(crate::nnue::simd::I16_LANES) {
                sum = add_screlu_i16x16_to_i32x8_sum_x86_v3!(
                    sum,
                    stm.as_ptr().add(offset),
                    out_w.as_ptr().add(offset)
                );
                sum = add_screlu_i16x16_to_i32x8_sum_x86_v3!(
                    sum,
                    ntm.as_ptr().add(offset),
                    out_w.as_ptr().add(h + offset)
                );
            }

            let sum64 = add_i32x8_to_i64x4_sum_x86_v3!(_mm256_setzero_si256(), sum);
            let mut lanes = [0i64; 4];
            _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum64);
            let mut total: i64 = lanes.iter().sum();
            for j in chunked_len..h {
                let v = (stm[j] as i32).clamp(0, crate::nnue::simd::QA) as i64;
                total += v * v * out_w[j] as i64;
                let v = (ntm[j] as i32).clamp(0, crate::nnue::simd::QA) as i64;
                total += v * v * out_w[h + j] as i64;
            }

            return total;
        }

        if screlu_i32_output_safe {
            let chunked_len = h / crate::nnue::simd::I16_LANES * crate::nnue::simd::I16_LANES;
            let mut total = 0i64;

            for offset in (0..chunked_len).step_by(crate::nnue::simd::I16_LANES) {
                total += dot_screlu_i32_safe_i16x16_x86_v3!(
                    stm.as_ptr().add(offset),
                    out_w.as_ptr().add(offset)
                );
                total += dot_screlu_i32_safe_i16x16_x86_v3!(
                    ntm.as_ptr().add(offset),
                    out_w.as_ptr().add(h + offset)
                );
            }

            for j in chunked_len..h {
                let v = (stm[j] as i32).clamp(0, crate::nnue::simd::QA) as i64;
                total += v * v * out_w[j] as i64;
                let v = (ntm[j] as i32).clamp(0, crate::nnue::simd::QA) as i64;
                total += v * v * out_w[h + j] as i64;
            }

            return total;
        }

        let chunked_len = h / crate::nnue::simd::I16_LANES * crate::nnue::simd::I16_LANES;
        let mut sum = _mm256_setzero_si256();

        for offset in (0..chunked_len).step_by(crate::nnue::simd::I16_LANES) {
            sum = add_screlu_i16x16_to_i64x4_sum_x86_v3!(
                sum,
                stm.as_ptr().add(offset),
                out_w.as_ptr().add(offset)
            );
            sum = add_screlu_i16x16_to_i64x4_sum_x86_v3!(
                sum,
                ntm.as_ptr().add(offset),
                out_w.as_ptr().add(h + offset)
            );
        }

        let mut lanes = [0i64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum);
        let mut total: i64 = lanes.iter().sum();
        for j in chunked_len..h {
            let v = (stm[j] as i32).clamp(0, crate::nnue::simd::QA) as i64;
            total += v * v * out_w[j] as i64;
            let v = (ntm[j] as i32).clamp(0, crate::nnue::simd::QA) as i64;
            total += v * v * out_w[h + j] as i64;
        }

        return total;
    }
    crate::nnue::simd::simd256::simd_forward_base_crelu(
        stm,
        ntm,
        out_w,
        h,
        use_screlu,
        screlu_i32_output_safe,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,bmi1,bmi2,fma,lzcnt,popcnt")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn simd_l1_matmul_x86_v3(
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
    crate::nnue::simd::simd256::simd_l1_matmul(
        sp, np, l1_total, l1, l1_off, pw, pw_scale, l1_weights, l1_biases, out,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,bmi1,bmi2,fma,lzcnt,popcnt")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn simd_forward_l2_x86_v3(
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
    crate::nnue::simd::simd256::simd_forward_l2(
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,bmi1,bmi2,fma,lzcnt,popcnt")]
#[inline]
pub(crate) unsafe fn apply_row_ops_x86_v3(
    accumulator: &mut [i16; super::V2_HIDDEN_SIZE],
    psq_ops: &[u32],
    threat_ops: &[u32],
    net: &crate::nnue::ember_v2_net::EmberV2Data,
) {
    const LANES: usize = 16;
    const VECTORS: usize = 4;
    const BLOCK: usize = LANES * VECTORS;

    let psq_rows = net.psq_weights.as_ptr();
    let threat_rows = net.threat_weights.as_ptr();
    let accumulator_ptr = accumulator.as_mut_ptr();

    let mut block = 0usize;
    while block < super::V2_HIDDEN_SIZE {
        let mut lanes = [
            _mm256_loadu_si256(accumulator_ptr.add(block).cast::<__m256i>()),
            _mm256_loadu_si256(accumulator_ptr.add(block + 16).cast::<__m256i>()),
            _mm256_loadu_si256(accumulator_ptr.add(block + 32).cast::<__m256i>()),
            _mm256_loadu_si256(accumulator_ptr.add(block + 48).cast::<__m256i>()),
        ];

        for &op in psq_ops {
            let row = psq_rows
                .add(((op & !super::V2_PSQ_REMOVE_BIT) as usize) * super::V2_HIDDEN_SIZE + block);
            if op & super::V2_PSQ_REMOVE_BIT != 0 {
                for (slot, lane) in lanes.iter_mut().enumerate() {
                    let value = _mm256_loadu_si256(row.add(slot * LANES).cast::<__m256i>());
                    *lane = _mm256_sub_epi16(*lane, value);
                }
            } else {
                for (slot, lane) in lanes.iter_mut().enumerate() {
                    let value = _mm256_loadu_si256(row.add(slot * LANES).cast::<__m256i>());
                    *lane = _mm256_add_epi16(*lane, value);
                }
            }
        }

        for &op in threat_ops {
            let row = threat_rows.add(
                ((op & !super::V2_THREAT_REMOVE_BIT) as usize) * super::V2_HIDDEN_SIZE + block,
            );
            let low = _mm256_loadu_si256(row.cast::<__m256i>());
            let high = _mm256_loadu_si256(row.add(32).cast::<__m256i>());
            let widened = [
                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(low)),
                _mm256_cvtepi8_epi16(_mm256_extracti128_si256(low, 1)),
                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(high)),
                _mm256_cvtepi8_epi16(_mm256_extracti128_si256(high, 1)),
            ];
            if op & super::V2_THREAT_REMOVE_BIT != 0 {
                for (slot, lane) in lanes.iter_mut().enumerate() {
                    *lane = _mm256_sub_epi16(*lane, widened[slot]);
                }
            } else {
                for (slot, lane) in lanes.iter_mut().enumerate() {
                    *lane = _mm256_add_epi16(*lane, widened[slot]);
                }
            }
        }

        for (slot, lane) in lanes.iter().enumerate() {
            _mm256_storeu_si256(
                accumulator_ptr.add(block + slot * LANES).cast::<__m256i>(),
                *lane,
            );
        }
        block += BLOCK;
    }
}
