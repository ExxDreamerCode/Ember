use std::mem::MaybeUninit;

use super::*;

fn initialized_values<T: Copy>(values: &[MaybeUninit<T>]) -> Vec<T> {
    values
        .iter()
        .map(|value| {
            // Safety: the tested function must initialize every output
            // element before returning; the assertions below verify that.
            unsafe { value.assume_init() }
        })
        .collect()
}

#[test]
fn add_and_sub_rows_128_match_scalar_reference() {
    let mut actual: Vec<i16> = (0..67).map(|i| (i * 3 - 91) as i16).collect();
    let original = actual.clone();
    let row: Vec<i16> = (0..67).map(|i| (i * 5 - 83) as i16).collect();

    simd128_add_row(&mut actual, &row);
    let expected: Vec<i16> = original
        .iter()
        .zip(&row)
        .map(|(left, right)| left + right)
        .collect();
    assert_eq!(actual, expected);

    simd128_sub_row(&mut actual, &row);
    assert_eq!(actual, original);
}

#[test]
fn add_and_sub_rows_match_scalar_reference() {
    let mut actual: Vec<i16> = (0..67).map(|i| (i * 3 - 91) as i16).collect();
    let original = actual.clone();
    let row: Vec<i16> = (0..67).map(|i| (i * 5 - 83) as i16).collect();

    simd_add_row(&mut actual, &row);
    let expected: Vec<i16> = original
        .iter()
        .zip(&row)
        .map(|(left, right)| left + right)
        .collect();
    assert_eq!(actual, expected);

    simd_sub_row(&mut actual, &row);
    assert_eq!(actual, original);
}

#[test]
fn add_and_sub_i8_rows_match_scalar_reference() {
    let mut actual: Vec<i16> = (0..67).map(|i| (i * 3 - 91) as i16).collect();
    let mut expected = actual.clone();
    let row: Vec<i8> = (0..67).map(|i| ((i * 5 % 127) - 63) as i8).collect();

    simd_add_i8_row(&mut actual, &row);
    scalar_add_i8_row(&mut expected, &row);
    assert_eq!(actual, expected);

    simd_sub_i8_row(&mut actual, &row);
    scalar_sub_i8_row(&mut expected, &row);
    assert_eq!(actual, expected);
}

#[test]
fn add_and_sub_rows_512_match_scalar_reference() {
    let mut actual: Vec<i16> = (0..99).map(|i| (i * 3 - 91) as i16).collect();
    let original = actual.clone();
    let row: Vec<i16> = (0..99).map(|i| (i * 5 - 83) as i16).collect();

    simd512_add_row(&mut actual, &row);
    let expected: Vec<i16> = original
        .iter()
        .zip(&row)
        .map(|(left, right)| left + right)
        .collect();
    assert_eq!(actual, expected);

    simd512_sub_row(&mut actual, &row);
    assert_eq!(actual, original);
}

#[test]
fn fused_copy_updates_match_scalar_reference() {
    for len in [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 67, 99] {
        let src: Vec<i16> = (0..len).map(|i| (i as i32 * 29 - 700) as i16).collect();
        let remove0: Vec<i16> = (0..len).map(|i| (i as i32 * 11 - 300) as i16).collect();
        let remove1: Vec<i16> = (0..len).map(|i| (i as i32 * 7 - 150) as i16).collect();
        let add: Vec<i16> = (0..len).map(|i| (i as i32 * 17 - 500) as i16).collect();
        let mut expected = vec![0; len];
        scalar_copy_update(&mut expected, &src, &remove0, &remove1, &add);

        for copy_update in [
            simd128_copy_update as fn(&mut [i16], &[i16], &[i16], &[i16], &[i16]),
            simd_copy_update,
            simd512_copy_update,
        ] {
            let mut actual = vec![0; len];
            copy_update(&mut actual, &src, &remove0, &remove1, &add);
            assert_eq!(actual, expected, "fused copy mismatch at length {len}");
        }
    }
}

#[test]
fn forward_base_crelu_matches_scalar_reference() {
    let h = 35usize;
    let stm: Vec<i16> = (0..h).map(|i| ((i * 17) as i16) - 160).collect();
    let ntm: Vec<i16> = (0..h).map(|i| 280 - (i * 13) as i16).collect();
    let out_w: Vec<i16> = (0..2 * h).map(|i| ((i * 19 % 101) as i16) - 50).collect();

    for use_screlu in [false, true] {
        let actual = simd_forward_base_crelu(&stm, &ntm, &out_w, h, use_screlu, use_screlu);
        let mut expected = 0i64;
        for i in 0..h {
            let v = stm[i].clamp(0, QA as i16) as i64;
            expected += if use_screlu { v * v } else { v } * out_w[i] as i64;
        }
        for i in 0..h {
            let v = ntm[i].clamp(0, QA as i16) as i64;
            expected += if use_screlu { v * v } else { v } * out_w[h + i] as i64;
        }

        assert_eq!(actual, expected);
    }
}

#[test]
fn forward_base_crelu_128_matches_scalar_reference() {
    let h = 35usize;
    let stm: Vec<i16> = (0..h).map(|i| ((i * 17) as i16) - 160).collect();
    let ntm: Vec<i16> = (0..h).map(|i| 280 - (i * 13) as i16).collect();
    let out_w: Vec<i16> = (0..2 * h).map(|i| ((i * 19 % 101) as i16) - 50).collect();

    for use_screlu in [false, true] {
        let actual = simd128_forward_base_crelu(&stm, &ntm, &out_w, h, use_screlu, use_screlu);
        let expected = scalar_forward_base_crelu(&stm, &ntm, &out_w, h, use_screlu);
        assert_eq!(actual, expected);
    }
}

#[test]
fn forward_base_crelu_512_matches_scalar_reference() {
    let h = 70usize;
    let stm: Vec<i16> = (0..h).map(|i| ((i * 17) as i16) - 160).collect();
    let ntm: Vec<i16> = (0..h).map(|i| 280 - (i * 13) as i16).collect();
    let out_w: Vec<i16> = (0..2 * h).map(|i| ((i * 19 % 101) as i16) - 50).collect();

    for use_screlu in [false, true] {
        let actual = simd512_forward_base_crelu(&stm, &ntm, &out_w, h, use_screlu, use_screlu);
        let expected = scalar_forward_base_crelu(&stm, &ntm, &out_w, h, use_screlu);
        assert_eq!(actual, expected);
    }
}

#[test]
fn forward_base_screlu_extreme_values_match_scalar_reference() {
    let h = 103usize;
    let values = [i16::MIN, -300, -1, 0, 1, 127, 254, 255, 256, 600, i16::MAX];
    let weights = [i16::MIN, -30_000, -1024, -1, 0, 1, 1024, 30_000, i16::MAX];
    let stm: Vec<i16> = (0..h).map(|i| values[i % values.len()]).collect();
    let ntm: Vec<i16> = (0..h).map(|i| values[(i * 5 + 3) % values.len()]).collect();
    let out_w: Vec<i16> = (0..2 * h)
        .map(|i| weights[(i * 7 + 4) % weights.len()])
        .collect();
    let expected = scalar_forward_base_crelu(&stm, &ntm, &out_w, h, true);

    assert_eq!(
        simd128_forward_base_crelu(&stm, &ntm, &out_w, h, true, false),
        expected
    );
    assert_eq!(
        simd_forward_base_crelu(&stm, &ntm, &out_w, h, true, false),
        expected
    );
    assert_eq!(
        simd512_forward_base_crelu(&stm, &ntm, &out_w, h, true, false),
        expected
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn forward_base_screlu_x86_v3_paths_match_scalar_reference() {
    if !(std::arch::is_x86_feature_detected!("avx")
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("lzcnt")
        && std::arch::is_x86_feature_detected!("popcnt"))
    {
        return;
    }

    let h = 103usize;
    let values = [i16::MIN, -300, -1, 0, 1, 127, 254, 255, 256, 600, i16::MAX];
    let safe_weights = [-127, -19, -1, 0, 1, 23, 127];
    let stm: Vec<i16> = (0..h).map(|i| values[i % values.len()]).collect();
    let ntm: Vec<i16> = (0..h).map(|i| values[(i * 5 + 3) % values.len()]).collect();
    let out_w: Vec<i16> = (0..2 * h)
        .map(|i| safe_weights[(i * 7 + 4) % safe_weights.len()])
        .collect();
    let expected = scalar_forward_base_crelu(&stm, &ntm, &out_w, h, true);

    assert_eq!(
        unsafe { simd_forward_base_crelu_x86_v3(&stm, &ntm, &out_w, h, true, true, true) },
        expected
    );
    assert_eq!(
        unsafe { simd_forward_base_crelu_x86_v3(&stm, &ntm, &out_w, h, true, true, false) },
        expected
    );
    assert_eq!(
        unsafe { simd_forward_base_crelu_x86_v3(&stm, &ntm, &out_w, h, true, false, false) },
        expected
    );
}

#[test]
fn l1_matmul_128_matches_scalar_reference() {
    let pw = 7usize;
    let l1_total = 32usize;
    let l1_off = 5usize;
    let l1 = 19usize;
    let pw_scale = (QA * QA) >> 9;

    let sp: Vec<u8> = (0..pw).map(|i| (3 + i * 17) as u8).collect();
    let np: Vec<u8> = (0..pw).map(|i| (5 + i * 19) as u8).collect();
    let weights: Vec<i16> = (0..2 * pw * l1_total)
        .map(|i| ((i as i32 * 37 % 257) - 128) as i16)
        .collect();
    let biases: Vec<i16> = (0..l1_off + l1)
        .map(|i| ((i as i32 * 11 % 53) - 26) as i16)
        .collect();

    let mut actual = vec![MaybeUninit::<i32>::uninit(); l1];
    simd128_l1_matmul(
        &sp,
        &np,
        l1_total,
        l1,
        l1_off,
        pw,
        pw_scale,
        &weights,
        &biases,
        &mut actual,
    );

    let mut expected = vec![0i32; l1];
    for (i, value) in expected.iter_mut().enumerate().take(l1) {
        let gi = l1_off + i;
        *value = biases[gi] as i32 * pw_scale;
        for j in 0..pw {
            *value += sp[j] as i32 * weights[j * l1_total + gi] as i32;
            *value += np[j] as i32 * weights[(pw + j) * l1_total + gi] as i32;
        }
    }

    assert_eq!(initialized_values(&actual), expected);
}

#[test]
fn l1_matmul_matches_scalar_reference() {
    for (l1_total, l1_off, l1) in [
        (32usize, 5usize, 19usize),
        // Covers the contiguous 16-output fast path used by the native
        // threat network (FT=1024, L1=16).
        (16usize, 0usize, 16usize),
    ] {
        let pw = 7usize;
        let pw_scale = (QA * QA) >> 9;

        let sp: Vec<u8> = (0..pw).map(|i| (3 + i * 17) as u8).collect();
        let np: Vec<u8> = (0..pw).map(|i| (5 + i * 19) as u8).collect();
        let weights: Vec<i16> = (0..2 * pw * l1_total)
            .map(|i| ((i as i32 * 37 % 257) - 128) as i16)
            .collect();
        let biases: Vec<i16> = (0..l1_off + l1)
            .map(|i| ((i as i32 * 11 % 53) - 26) as i16)
            .collect();

        let mut actual = vec![MaybeUninit::<i32>::uninit(); l1];
        simd_l1_matmul(
            &sp,
            &np,
            l1_total,
            l1,
            l1_off,
            pw,
            pw_scale,
            &weights,
            &biases,
            &mut actual,
        );

        let mut expected = vec![0i32; l1];
        for (i, value) in expected.iter_mut().enumerate().take(l1) {
            let gi = l1_off + i;
            *value = biases[gi] as i32 * pw_scale;
            for j in 0..pw {
                *value += sp[j] as i32 * weights[j * l1_total + gi] as i32;
                *value += np[j] as i32 * weights[(pw + j) * l1_total + gi] as i32;
            }
        }

        assert_eq!(
            initialized_values(&actual),
            expected,
            "mismatch for l1_total={l1_total} l1_off={l1_off} l1={l1}"
        );
    }
}

#[test]
fn l1_matmul_512_matches_scalar_reference() {
    let pw = 7usize;
    let l1_total = 48usize;
    let l1_off = 5usize;
    let l1 = 35usize;
    let pw_scale = (QA * QA) >> 9;

    let sp: Vec<u8> = (0..pw).map(|i| (3 + i * 17) as u8).collect();
    let np: Vec<u8> = (0..pw).map(|i| (5 + i * 19) as u8).collect();
    let weights: Vec<i16> = (0..2 * pw * l1_total)
        .map(|i| ((i as i32 * 37 % 257) - 128) as i16)
        .collect();
    let biases: Vec<i16> = (0..l1_off + l1)
        .map(|i| ((i as i32 * 11 % 53) - 26) as i16)
        .collect();

    let mut actual = vec![MaybeUninit::<i32>::uninit(); l1];
    simd512_l1_matmul(
        &sp,
        &np,
        l1_total,
        l1,
        l1_off,
        pw,
        pw_scale,
        &weights,
        &biases,
        &mut actual,
    );

    let mut expected = vec![0i32; l1];
    for (i, value) in expected.iter_mut().enumerate().take(l1) {
        let gi = l1_off + i;
        *value = biases[gi] as i32 * pw_scale;
        for j in 0..pw {
            *value += sp[j] as i32 * weights[j * l1_total + gi] as i32;
            *value += np[j] as i32 * weights[(pw + j) * l1_total + gi] as i32;
        }
    }

    assert_eq!(initialized_values(&actual), expected);
}

#[test]
fn scalar_screlu_activation_matches_integer_reference() {
    let pw_scale = (QA * QA) >> 9;
    let qa_l1 = 255;
    let hidden = vec![
        -500,
        -1,
        0,
        1,
        pw_scale - 1,
        pw_scale,
        pw_scale + 1,
        2 * pw_scale - 1,
        2 * pw_scale,
        2 * pw_scale + 1,
        qa_l1 * pw_scale - 1,
        qa_l1 * pw_scale,
        qa_l1 * pw_scale + 1,
        (qa_l1 + 3) * pw_scale,
        12345,
        23456,
        34567,
    ];

    let mut actual = vec![MaybeUninit::<f32>::uninit(); hidden.len()];
    scalar_screlu_activation(&hidden, pw_scale, qa_l1, &mut actual);

    let qsq = (qa_l1 as f32) * (qa_l1 as f32);
    let expected: Vec<f32> = hidden
        .iter()
        .map(|value| {
            let v = (*value / pw_scale).clamp(0, qa_l1);
            (v * v) as f32 / qsq
        })
        .collect();

    assert_eq!(initialized_values(&actual), expected);
}

#[test]
fn simd_screlu_activation_matches_scalar_reference() {
    let pw_scale = (QA * QA) >> 9;
    let qa_l1 = 255;
    let hidden: Vec<i32> = (0..67).map(|i| (i * 173 % 100_000) - 20_000).collect();
    let mut expected = vec![MaybeUninit::<f32>::uninit(); hidden.len()];
    scalar_screlu_activation(&hidden, pw_scale, qa_l1, &mut expected);
    let expected = initialized_values(&expected);

    for activate in [
        simd128_screlu_activation,
        simd_screlu_activation,
        simd512_screlu_activation,
    ] {
        let mut actual = vec![MaybeUninit::<f32>::uninit(); hidden.len()];
        activate(&hidden, pw_scale, qa_l1, &mut actual);
        assert_eq!(initialized_values(&actual), expected);
    }
}

#[test]
fn simd_pairwise_pack_matches_scalar_reference() {
    let pw = 67usize;
    let input: Vec<i16> = (0..2 * pw)
        .map(|i| ((i * 113 % 700) as i16) - 200)
        .collect();
    let mut expected = vec![MaybeUninit::<u8>::uninit(); pw];
    scalar_pairwise_pack(&input, pw, &mut expected);
    let expected = initialized_values(&expected);

    for pack in [
        simd128_pairwise_pack,
        simd_pairwise_pack,
        simd512_pairwise_pack,
    ] {
        let mut actual = vec![MaybeUninit::<u8>::uninit(); pw];
        pack(&input, pw, &mut actual);
        assert_eq!(initialized_values(&actual), expected);
    }
}

#[test]
fn simd_pairwise_pack_with_threats_matches_scalar_reference() {
    let pw = 67usize;
    let input: Vec<i16> = (0..2 * pw)
        .map(|i| ((i * 113 % 700) as i16) - 200)
        .collect();
    let threats: Vec<i16> = (0..2 * pw).map(|i| ((i * 71 % 255) as i16) - 127).collect();
    let mut expected = vec![MaybeUninit::<u8>::uninit(); pw];
    scalar_pairwise_pack_with_threats(&input, &threats, pw, &mut expected);
    let expected = initialized_values(&expected);

    for pack in [
        simd128_pairwise_pack_with_threats,
        simd_pairwise_pack_with_threats,
        simd512_pairwise_pack_with_threats,
    ] {
        let mut actual = vec![MaybeUninit::<u8>::uninit(); pw];
        pack(&input, &threats, pw, &mut actual);
        assert_eq!(initialized_values(&actual), expected);
    }
}

#[test]
fn forward_l2_matches_scalar_reference() {
    let l1 = 13usize;
    let l2 = 19usize;
    let l2_total = 32usize;
    let l2_off = 7usize;
    let l1_out: Vec<f32> = (0..l1)
        .map(|i| {
            if i % 4 == 0 {
                0.0
            } else {
                (i as f32 - 5.0) / 17.0
            }
        })
        .collect();
    let l2_weights: Vec<f32> = (0..l1 * l2_total)
        .map(|i| ((i * 17 % 43) as f32 - 21.0) / 31.0)
        .collect();
    let l2_biases: Vec<f32> = (0..l2_off + l2)
        .map(|i| ((i * 11 % 29) as f32 - 14.0) / 23.0)
        .collect();
    let out_weights: Vec<f32> = (0..l2)
        .map(|i| ((i * 7 % 31) as f32 - 15.0) / 19.0)
        .collect();
    let out_bias = 0.125f32;

    for crelu in [false, true] {
        let mut h2 = vec![0.0f32; l2];
        h2[..l2].copy_from_slice(&l2_biases[l2_off..l2_off + l2]);
        for (i, &l1_value) in l1_out.iter().enumerate() {
            let w_base = i * l2_total + l2_off;
            for k in 0..l2 {
                h2[k] += l1_value * l2_weights[w_base + k];
            }
        }
        let mut expected = out_bias;
        for k in 0..l2 {
            h2[k] = h2[k].clamp(0.0, 1.0);
            if !crelu {
                h2[k] *= h2[k];
            }
            expected += h2[k] * out_weights[k];
        }

        let mut scalar_scratch = vec![MaybeUninit::<f32>::uninit(); l2];
        let scalar_actual = scalar_forward_l2(
            &l1_out,
            &l2_weights,
            &l2_biases,
            l2,
            l2_total,
            l2_off,
            &out_weights,
            out_bias,
            crelu,
            &mut scalar_scratch,
        );
        assert!(
            (scalar_actual - expected).abs() < 0.000001,
            "scalar_forward_l2 mismatch (crelu={crelu})"
        );

        let mut simd128_scratch = vec![MaybeUninit::<f32>::uninit(); l2];
        let simd128_actual = simd128_forward_l2(
            &l1_out,
            &l2_weights,
            &l2_biases,
            l2,
            l2_total,
            l2_off,
            &out_weights,
            out_bias,
            crelu,
            &mut simd128_scratch,
        );
        assert!(
            (simd128_actual - expected).abs() < 0.000001,
            "simd128_forward_l2 mismatch (crelu={crelu})"
        );

        let mut simd_scratch = vec![MaybeUninit::<f32>::uninit(); l2];
        let simd_actual = simd_forward_l2(
            &l1_out,
            &l2_weights,
            &l2_biases,
            l2,
            l2_total,
            l2_off,
            &out_weights,
            out_bias,
            crelu,
            &mut simd_scratch,
        );
        assert!(
            (simd_actual - expected).abs() < 0.000001,
            "simd_forward_l2 mismatch (crelu={crelu})"
        );

        let mut simd512_scratch = vec![MaybeUninit::<f32>::uninit(); l2];
        let simd512_actual = simd512_forward_l2(
            &l1_out,
            &l2_weights,
            &l2_biases,
            l2,
            l2_total,
            l2_off,
            &out_weights,
            out_bias,
            crelu,
            &mut simd512_scratch,
        );
        assert!(
            (simd512_actual - expected).abs() < 0.000001,
            "simd512_forward_l2 mismatch (crelu={crelu})"
        );
    }
}
