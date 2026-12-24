#[cfg(target_arch = "x86_64")]
pub(crate) mod x86_avx512;
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86_v3;

pub(crate) mod scalar;
pub(crate) mod simd128;
pub(crate) mod simd256;
pub(crate) mod simd512;

pub(crate) use scalar::{
    scalar_add_i8_row, scalar_add_row, scalar_copy_update, scalar_forward_base_crelu,
    scalar_forward_l2, scalar_l1_matmul, scalar_pairwise_pack, scalar_pairwise_pack_with_threats,
    scalar_screlu_activation, scalar_sub_i8_row, scalar_sub_row,
};
#[allow(unused_imports)]
pub(crate) use simd128::{
    simd128_add_row, simd128_forward_base_crelu, simd128_forward_l2, simd128_l1_matmul,
    simd128_sub_row,
};
#[allow(unused_imports)]
pub(crate) use simd256::{
    simd_add_row, simd_forward_base_crelu, simd_forward_l2, simd_l1_matmul, simd_sub_row,
};
#[allow(unused_imports)]
pub(crate) use simd512::{
    simd512_add_row, simd512_forward_base_crelu, simd512_forward_l2, simd512_l1_matmul,
    simd512_sub_row,
};

#[cfg(target_arch = "x86_64")]
pub(crate) use x86_avx512::{
    simd_add_row_x86_avx512, simd_copy_update_x86_avx512, simd_forward_base_crelu_x86_avx512,
    simd_forward_l2_x86_avx512, simd_l1_matmul_x86_avx512, simd_sub_row_x86_avx512,
};
#[cfg(target_arch = "x86_64")]
pub(crate) use x86_v3::{
    apply_row_ops_x86_v3, simd_add_row_x86_v3, simd_copy_update_x86_v3,
    simd_forward_base_crelu_x86_v3, simd_forward_l2_x86_v3, simd_l1_matmul_x86_v3,
    simd_sub_row_x86_v3,
};

pub(crate) const QA: i32 = 255;
pub(crate) const FT_SHIFT: i32 = 9;

// Ember V2 network constants shared with SIMD kernels (x86_64 only).
#[cfg(target_arch = "x86_64")]
pub(crate) const V2_HIDDEN_SIZE: usize = 1024;
#[cfg(target_arch = "x86_64")]
pub(crate) const V2_PSQ_REMOVE_BIT: u32 = 1 << 31;
#[cfg(target_arch = "x86_64")]
pub(crate) const V2_THREAT_REMOVE_BIT: u32 = 1 << 31;

pub(crate) const I16_LANES_128: usize = 8;
pub(crate) const I32_LANES_128: usize = 4;
pub(crate) const F32_LANES_128: usize = 4;
pub(crate) const I16_LANES: usize = 16;
pub(crate) const I32_LANES: usize = 8;
pub(crate) const F32_LANES: usize = 8;
pub(crate) const I16_LANES_512: usize = 32;
pub(crate) const I32_LANES_512: usize = 16;
pub(crate) const F32_LANES_512: usize = 16;

use std::simd::prelude::{SimdInt, SimdOrd};
use std::simd::Simd;

type I16x128 = Simd<i16, I16_LANES_128>;
type I32x128 = Simd<i32, I32_LANES_128>;
type F32x128 = Simd<f32, F32_LANES_128>;
type I16x = Simd<i16, I16_LANES>;
type I8x = Simd<i8, I16_LANES>;
type I32x = Simd<i32, I32_LANES>;
type F32x = Simd<f32, F32_LANES>;
type I16x512 = Simd<i16, I16_LANES_512>;
type I32x512 = Simd<i32, I32_LANES_512>;
type F32x512 = Simd<f32, F32_LANES_512>;

macro_rules! define_simd_i8_row_update {
    ($add_name:ident, $sub_name:ident, $acc_vector:ty, $row_vector:ty, $lanes:expr) => {
        #[inline(always)]
        pub(crate) fn $add_name(acc: &mut [i16], row: &[i8]) {
            debug_assert_eq!(acc.len(), row.len());
            let (acc_chunks, acc_tail) = acc.as_chunks_mut::<$lanes>();
            let (row_chunks, row_tail) = row.as_chunks::<$lanes>();
            for (acc_chunk, row_chunk) in acc_chunks.iter_mut().zip(row_chunks) {
                let acc_values = <$acc_vector>::from_array(*acc_chunk);
                let row_values = <$row_vector>::from_array(*row_chunk).cast::<i16>();
                *acc_chunk = (acc_values + row_values).to_array();
            }
            scalar_add_i8_row(acc_tail, row_tail);
        }

        #[inline(always)]
        pub(crate) fn $sub_name(acc: &mut [i16], row: &[i8]) {
            debug_assert_eq!(acc.len(), row.len());
            let (acc_chunks, acc_tail) = acc.as_chunks_mut::<$lanes>();
            let (row_chunks, row_tail) = row.as_chunks::<$lanes>();
            for (acc_chunk, row_chunk) in acc_chunks.iter_mut().zip(row_chunks) {
                let acc_values = <$acc_vector>::from_array(*acc_chunk);
                let row_values = <$row_vector>::from_array(*row_chunk).cast::<i16>();
                *acc_chunk = (acc_values - row_values).to_array();
            }
            scalar_sub_i8_row(acc_tail, row_tail);
        }
    };
}

macro_rules! define_simd_screlu_activation {
    ($name:ident, $vector:ty, $float_vector:ty, $lanes:expr) => {
        #[inline(always)]
        pub(crate) fn $name(
            hidden: &[i32],
            pw_scale: i32,
            qa_l1: i32,
            out: &mut [std::mem::MaybeUninit<f32>],
        ) {
            debug_assert_eq!(hidden.len(), out.len());
            let (hidden_chunks, hidden_tail) = hidden.as_chunks::<$lanes>();
            let (out_chunks, out_tail) = out.as_chunks_mut::<$lanes>();
            let pw_scale_value = pw_scale;
            let pw_scale = <$vector>::splat(pw_scale_value);
            let zero = <$vector>::splat(0);
            let qa = <$vector>::splat(qa_l1);
            let q = qa_l1 as f32;
            let inv_qsq = <$float_vector>::splat(1.0 / (q * q));

            for (hidden_chunk, out_chunk) in hidden_chunks.iter().zip(out_chunks) {
                let values = (<$vector>::from_array(*hidden_chunk) / pw_scale)
                    .simd_clamp(zero, qa)
                    .cast::<f32>();
                crate::nnue::simd::scalar::write_f32_array(
                    out_chunk,
                    (values * values * inv_qsq).to_array(),
                );
            }

            scalar_screlu_activation(hidden_tail, pw_scale_value, qa_l1, out_tail);
        }
    };
}

macro_rules! define_simd_pairwise_pack {
    ($name:ident, $lanes:expr) => {
        #[inline(always)]
        pub(crate) fn $name(input: &[i16], pw: usize, out: &mut [std::mem::MaybeUninit<u8>]) {
            debug_assert!(pw <= out.len());
            let first = &input[..pw];
            let second = &input[pw..pw + pw];
            let (first_chunks, first_tail) = first.as_chunks::<$lanes>();
            let (second_chunks, second_tail) = second.as_chunks::<$lanes>();
            let (out_chunks, out_tail) = out[..pw].as_chunks_mut::<$lanes>();
            let qa = std::simd::Simd::<i32, $lanes>::splat(QA);
            let zero = std::simd::Simd::<i32, $lanes>::splat(0);
            for ((first_chunk, second_chunk), out_chunk) in first_chunks
                .iter()
                .zip(second_chunks)
                .zip(out_chunks.iter_mut())
            {
                let a = std::simd::Simd::<i16, $lanes>::from_array(*first_chunk)
                    .cast::<i32>()
                    .simd_clamp(zero, qa);
                let b = std::simd::Simd::<i16, $lanes>::from_array(*second_chunk)
                    .cast::<i32>()
                    .simd_clamp(zero, qa);
                let packed =
                    ((a * b) >> std::simd::Simd::<i32, $lanes>::splat(FT_SHIFT)).to_array();
                let mut values = [0u8; $lanes];
                for (dst, src) in values.iter_mut().zip(packed) {
                    *dst = src as u8;
                }
                crate::nnue::simd::scalar::write_u8_array(out_chunk, values);
            }
            for ((first_value, second_value), out_value) in
                first_tail.iter().zip(second_tail).zip(out_tail)
            {
                let a = (*first_value as i32).clamp(0, QA);
                let b = (*second_value as i32).clamp(0, QA);
                out_value.write(((a * b) >> FT_SHIFT) as u8);
            }
        }
    };
}

macro_rules! define_simd_pairwise_pack_with_threats {
    ($name:ident, $lanes:expr) => {
        #[inline(always)]
        pub(crate) fn $name(
            input: &[i16],
            threats: &[i16],
            pw: usize,
            out: &mut [std::mem::MaybeUninit<u8>],
        ) {
            debug_assert!(pw <= out.len());
            let first = &input[..pw];
            let second = &input[pw..pw + pw];
            let first_threats = &threats[..pw];
            let second_threats = &threats[pw..pw + pw];
            let (first_chunks, first_tail) = first.as_chunks::<$lanes>();
            let (second_chunks, second_tail) = second.as_chunks::<$lanes>();
            let (first_threat_chunks, first_threat_tail) = first_threats.as_chunks::<$lanes>();
            let (second_threat_chunks, second_threat_tail) = second_threats.as_chunks::<$lanes>();
            let (out_chunks, out_tail) = out[..pw].as_chunks_mut::<$lanes>();
            let qa = std::simd::Simd::<i32, $lanes>::splat(QA);
            let zero = std::simd::Simd::<i32, $lanes>::splat(0);
            for (
                (((first_chunk, second_chunk), first_threat_chunk), second_threat_chunk),
                out_chunk,
            ) in first_chunks
                .iter()
                .zip(second_chunks)
                .zip(first_threat_chunks)
                .zip(second_threat_chunks)
                .zip(out_chunks.iter_mut())
            {
                let a = (std::simd::Simd::<i16, $lanes>::from_array(*first_chunk).cast::<i32>()
                    + std::simd::Simd::<i16, $lanes>::from_array(*first_threat_chunk)
                        .cast::<i32>())
                .simd_clamp(zero, qa);
                let b = (std::simd::Simd::<i16, $lanes>::from_array(*second_chunk).cast::<i32>()
                    + std::simd::Simd::<i16, $lanes>::from_array(*second_threat_chunk)
                        .cast::<i32>())
                .simd_clamp(zero, qa);
                let packed =
                    ((a * b) >> std::simd::Simd::<i32, $lanes>::splat(FT_SHIFT)).to_array();
                let mut values = [0u8; $lanes];
                for (dst, src) in values.iter_mut().zip(packed) {
                    *dst = src as u8;
                }
                crate::nnue::simd::scalar::write_u8_array(out_chunk, values);
            }
            for ((((first_value, second_value), first_threat), second_threat), out_value) in
                first_tail
                    .iter()
                    .zip(second_tail)
                    .zip(first_threat_tail)
                    .zip(second_threat_tail)
                    .zip(out_tail)
            {
                let a = (*first_value as i32 + *first_threat as i32).clamp(0, QA);
                let b = (*second_value as i32 + *second_threat as i32).clamp(0, QA);
                out_value.write(((a * b) >> FT_SHIFT) as u8);
            }
        }
    };
}

macro_rules! define_simd_copy_update {
    ($name:ident, $vector:ty, $lanes:expr) => {
        #[inline(always)]
        pub(crate) fn $name(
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

            let (dst_chunks, dst_tail) = dst.as_chunks_mut::<$lanes>();
            let (src_chunks, src_tail) = src.as_chunks::<$lanes>();
            let (remove0_chunks, remove0_tail) = remove0.as_chunks::<$lanes>();
            let (remove1_chunks, remove1_tail) = remove1.as_chunks::<$lanes>();
            let (add_chunks, add_tail) = add.as_chunks::<$lanes>();

            for index in 0..dst_chunks.len() {
                let result = <$vector>::from_array(src_chunks[index])
                    - <$vector>::from_array(remove0_chunks[index])
                    - <$vector>::from_array(remove1_chunks[index])
                    + <$vector>::from_array(add_chunks[index]);
                dst_chunks[index] = result.to_array();
            }

            for index in 0..dst_tail.len() {
                dst_tail[index] = src_tail[index]
                    .wrapping_sub(remove0_tail[index])
                    .wrapping_sub(remove1_tail[index])
                    .wrapping_add(add_tail[index]);
            }
        }
    };
}

define_simd_i8_row_update!(simd_add_i8_row, simd_sub_i8_row, I16x, I8x, I16_LANES);

define_simd_screlu_activation!(simd128_screlu_activation, I32x128, F32x128, I32_LANES_128);
define_simd_screlu_activation!(simd_screlu_activation, I32x, F32x, I32_LANES);
define_simd_screlu_activation!(simd512_screlu_activation, I32x512, F32x512, I32_LANES_512);

define_simd_pairwise_pack!(simd128_pairwise_pack, I16_LANES_128);
define_simd_pairwise_pack!(simd_pairwise_pack, I16_LANES);
define_simd_pairwise_pack!(simd512_pairwise_pack, I16_LANES_512);
define_simd_pairwise_pack_with_threats!(simd128_pairwise_pack_with_threats, I16_LANES_128);
define_simd_pairwise_pack_with_threats!(simd_pairwise_pack_with_threats, I16_LANES);
define_simd_pairwise_pack_with_threats!(simd512_pairwise_pack_with_threats, I16_LANES_512);

define_simd_copy_update!(simd128_copy_update, I16x128, I16_LANES_128);
define_simd_copy_update!(simd_copy_update, I16x, I16_LANES);
define_simd_copy_update!(simd512_copy_update, I16x512, I16_LANES_512);

#[cfg(test)]
mod tests;
