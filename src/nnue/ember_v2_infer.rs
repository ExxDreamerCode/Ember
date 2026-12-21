#[cfg(target_arch = "x86_64")]
use super::backend::Avx512NnueBackend;
use super::backend::{
    NnueBackend, ScalarNnueBackend, Simd128NnueBackend, Simd512NnueBackend, SimdNnueBackend,
};
use super::ember_v2_net::{EmberV2Data, EmberV2Stack};
use crate::board::{BoardState, EMPTY_SQ, KING_ATTACKS, KNIGHT_ATTACKS};
use std::simd::cmp::SimdOrd;
use std::simd::num::{SimdInt, SimdUint};
use std::simd::Simd;
use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m256i, _mm256_add_epi32, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
    _mm256_max_epi16, _mm256_min_epi16, _mm256_mullo_epi16, _mm256_packus_epi16,
    _mm256_permute2x128_si256, _mm256_set1_epi16, _mm256_setzero_si256, _mm256_srli_epi16,
    _mm256_storeu_si256,
};

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::{
    int32x4_t, vaddvq_s32, vdotq_s32, vdupq_n_s32, vget_high_s8, vget_low_s8, vld1q_s8, vld1q_u8,
    vmull_s8, vpadalq_s16, vreinterpretq_s8_u8,
};

const PSQ_DIMS: usize = 22_528;
const THREAT_DIMS: usize = 60_720;
const HIDDEN_SIZE: usize = 1024;
const PSQT_BUCKETS: usize = 8;

const OUTPUT_SCALE: i32 = 16;
const WEIGHT_SCALE_BITS: i32 = 6;
const FT_MAX_VAL: i32 = 255;
const HIDDEN_ONE_VAL: i32 = 128;

type I8x128 = Simd<i8, 8>;
type U8x128 = Simd<u8, 8>;
type I16x128 = Simd<i16, 8>;
type I32x128 = Simd<i32, 8>;
type I8x256 = Simd<i8, 16>;
#[allow(dead_code)]
type U8x256 = Simd<u8, 16>;
type I16x256 = Simd<i16, 16>;
#[allow(dead_code)]
type I32x256 = Simd<i32, 16>;
type I8x512 = Simd<i8, 32>;
type U8x512 = Simd<u8, 32>;
type I16x512 = Simd<i16, 32>;
type I32x512 = Simd<i32, 32>;

const NUM_VALID_TARGETS: [u32; 12] = [6, 10, 8, 8, 10, 0, 6, 10, 8, 8, 10, 0];

const THREAT_MAP: [[i32; 6]; 6] = [
    [0, 1, -1, 2, -1, -1],
    [0, 1, 2, 3, 4, -1],
    [0, 1, 2, 3, -1, -1],
    [0, 1, 2, 3, -1, -1],
    [0, 1, 2, 3, 4, -1],
    [-1, -1, -1, -1, -1, -1],
];

#[inline(always)]
fn to_v2_square(square: u32) -> u32 {
    square ^ 56
}

#[inline(always)]
fn halfka_orientation(king_square: u32) -> u32 {
    if king_square & 4 == 0 {
        7
    } else {
        0
    }
}

#[inline(always)]
fn threat_orientation(king_square: u32) -> u32 {
    if king_square & 4 == 0 {
        0
    } else {
        7
    }
}

#[inline(always)]
fn swap_piece_color(piece: u32) -> u32 {
    if piece < 6 {
        piece + 6
    } else {
        piece - 6
    }
}

fn halfka_piece_base(perspective: u32, piece: u32) -> u32 {
    let piece = if perspective == 0 {
        piece
    } else {
        swap_piece_color(piece)
    };
    match piece {
        0 => 0,
        1 => 128,
        2 => 256,
        3 => 384,
        4 => 512,
        5 => 640,
        6 => 64,
        7 => 192,
        8 => 320,
        9 => 448,
        10 => 576,
        11 => 640,
        _ => unreachable!("invalid Ember piece index"),
    }
}

fn halfka_index(perspective: u32, square: u32, piece: u32, king_square: u32) -> usize {
    let square = to_v2_square(square);
    let king_square = to_v2_square(king_square);
    let flip = 56 * perspective;
    let oriented_king = king_square ^ flip;
    let king_rank = oriented_king / 8;
    let king_file = oriented_king % 8;
    let king_bucket = (7 - king_rank) * 4 + core::cmp::min(king_file, 7 - king_file);

    ((square ^ halfka_orientation(king_square) ^ flip)
        + halfka_piece_base(perspective, piece)
        + king_bucket * 11 * 64) as usize
}

fn pawn_attacks_bb(color: u32, square: u32) -> u64 {
    let bb = 1u64 << square;
    const A_FILE: u64 = 0x0101_0101_0101_0101;
    const H_FILE: u64 = 0x8080_8080_8080_8080;
    if color == 0 {
        ((bb & !H_FILE) >> 7) | ((bb & !A_FILE) >> 9)
    } else {
        ((bb & !H_FILE) << 9) | ((bb & !A_FILE) << 7)
    }
}

fn pawn_forward_square(color: u32, square: u32) -> Option<u32> {
    match color {
        0 if square >= 8 => Some(square - 8),
        1 if square < 56 => Some(square + 8),
        _ => None,
    }
}

fn attacks_bb(piece_type: u32, from: u32, occupancy: u64) -> u64 {
    match piece_type {
        1 => KNIGHT_ATTACKS[from as usize],
        2 => crate::magic::bishop_attacks(from as usize, occupancy),
        3 => crate::magic::rook_attacks(from as usize, occupancy),
        4 => {
            crate::magic::bishop_attacks(from as usize, occupancy)
                | crate::magic::rook_attacks(from as usize, occupancy)
        }
        5 => KING_ATTACKS[from as usize],
        _ => 0,
    }
}

fn pseudo_attacks(piece: u32, from: u32) -> u64 {
    let piece_type = piece % 6;
    if piece_type == 0 {
        let bb = 1u64 << from;
        const A_FILE: u64 = 0x0101_0101_0101_0101;
        const H_FILE: u64 = 0x8080_8080_8080_8080;
        if piece / 6 == 0 {
            (bb << 8) | ((bb & !H_FILE) << 9) | ((bb & !A_FILE) << 7)
        } else {
            (bb >> 8) | ((bb & !H_FILE) >> 7) | ((bb & !A_FILE) >> 9)
        }
    } else {
        let ember_from = to_v2_square(from);
        attacks_bb(piece_type, ember_from, 0).swap_bytes()
    }
}

fn piece_at(state: &BoardState, square: u32) -> u32 {
    debug_assert_ne!(
        state.mailbox[square as usize], EMPTY_SQ,
        "threat target must be occupied"
    );
    state.mailbox[square as usize] as u32
}

struct ThreatLut {
    index_lut1: Box<[u32]>,
    offsets: Box<[u32]>,
    index_lut2: Box<[u16]>,
}

impl ThreatLut {
    fn build() -> Self {
        let mut index_lut2 = vec![0u16; 12 * 64 * 64];
        for piece in 0..12u32 {
            for from in 0..64u32 {
                let attacks = if piece % 6 == 0 && !(1..=6).contains(&(from / 8)) {
                    0
                } else {
                    pseudo_attacks(piece, from)
                };
                for to in 0..64u32 {
                    let before = (1u64 << to).wrapping_sub(1);
                    index_lut2[((piece * 64 + from) * 64 + to) as usize] =
                        (before & attacks).count_ones() as u16;
                }
            }
        }

        let mut helper = [(0usize, 0usize); 12];
        let mut offsets = vec![0u32; 12 * 64];
        let mut cumulative = 0usize;
        for piece in 0..12u32 {
            let mut cumulative_piece = 0usize;
            for from in 0..64u32 {
                offsets[(piece * 64 + from) as usize] = cumulative_piece as u32;
                let count = if piece % 6 == 0 && !(1..=6).contains(&(from / 8)) {
                    0
                } else {
                    pseudo_attacks(piece, from).count_ones() as usize
                };
                cumulative_piece += count;
            }
            helper[piece as usize] = (cumulative_piece, cumulative);
            cumulative += NUM_VALID_TARGETS[piece as usize] as usize * cumulative_piece;
        }
        assert_eq!(cumulative, THREAT_DIMS);

        let mut index_lut1 = vec![THREAT_DIMS as u32; 12 * 12 * 2];
        for attacker in 0..12u32 {
            for attacked in 0..12u32 {
                let attacker_type = attacker % 6;
                let attacked_type = attacked % 6;
                let map = THREAT_MAP[attacker_type as usize][attacked_type as usize];
                let enemy = attacker / 6 != attacked / 6;
                let semi_excluded = attacker_type == attacked_type && (enemy || attacker_type != 0);
                if map < 0 {
                    continue;
                }

                let (piece_dimensions, piece_offset) = helper[attacker as usize];
                let feature = piece_offset
                    + (attacked / 6 * (NUM_VALID_TARGETS[attacker as usize] / 2) + map as u32)
                        as usize
                        * piece_dimensions;
                let base = (attacker as usize * 12 + attacked as usize) * 2;
                index_lut1[base] = feature as u32;
                if !semi_excluded {
                    index_lut1[base + 1] = feature as u32;
                }
            }
        }

        Self {
            index_lut1: index_lut1.into_boxed_slice(),
            offsets: offsets.into_boxed_slice(),
            index_lut2: index_lut2.into_boxed_slice(),
        }
    }

    fn make_index(
        &self,
        perspective: u32,
        attacker: u32,
        from: u32,
        to: u32,
        attacked: u32,
        king_square: u32,
    ) -> usize {
        let from = to_v2_square(from);
        let to = to_v2_square(to);
        let king_square = to_v2_square(king_square);
        let orientation = threat_orientation(king_square) ^ (56 * perspective);
        let from = from ^ orientation;
        let to = to ^ orientation;
        let attacker = if perspective == 0 {
            attacker
        } else {
            swap_piece_color(attacker)
        };
        let attacked = if perspective == 0 {
            attacked
        } else {
            swap_piece_color(attacked)
        };

        let lut1 = self.index_lut1
            [(attacker as usize * 12 + attacked as usize) * 2 + usize::from(from < to)]
            as usize;
        if lut1 >= THREAT_DIMS {
            return THREAT_DIMS;
        }
        lut1 + self.offsets[(attacker * 64 + from) as usize] as usize
            + self.index_lut2[((attacker * 64 + from) * 64 + to) as usize] as usize
    }
}

fn threat_lut() -> &'static ThreatLut {
    static LUT: OnceLock<ThreatLut> = OnceLock::new();
    LUT.get_or_init(ThreatLut::build)
}

#[cfg(test)]
pub(crate) fn collect_active_threat_indices(
    state: &BoardState,
    perspective: u32,
    out: &mut Vec<u16>,
) {
    let mut other = Vec::new();
    let (mine, rest) = if perspective == 0 {
        (&mut *out, &mut other)
    } else {
        (&mut other, &mut *out)
    };
    collect_active_threat_indices_both(state, [mine, rest]);
}

pub(crate) fn collect_active_threat_indices_both(state: &BoardState, outs: [&mut Vec<u16>; 2]) {
    #[cfg(feature = "search-perf")]
    let __perf_t0 = crate::search::perf::rdtsc();
    let [out_white, out_black] = outs;
    let lut = threat_lut();
    let king_squares = [find_king(state, 0), find_king(state, 1)];
    let occupancy = state.bb.iter().copied().fold(0u64, |all, bb| all | bb);
    let all_pawns = state.bb[0] | state.bb[6];
    out_white.clear();
    out_black.clear();

    macro_rules! push_threat {
        ($out:expr, $perspective:expr, $piece:expr, $from:expr, $to:expr, $attacked:expr, $king:expr) => {
            let index = lut.make_index($perspective, $piece, $from, $to, $attacked, $king);
            if index < THREAT_DIMS {
                $out.push(index as u16);
            }
        };
    }

    for color in 0..2u32 {
        let pawns = state.bb[(color * 6) as usize];
        let mut pieces = pawns;
        while pieces != 0 {
            let from = pieces.trailing_zeros();
            pieces &= pieces - 1;

            let mut attacks = pawn_attacks_bb(color, from) & occupancy;
            while attacks != 0 {
                let to = attacks.trailing_zeros();
                attacks &= attacks - 1;
                let attacked = piece_at(state, to);
                push_threat!(out_white, 0, color * 6, from, to, attacked, king_squares[0]);
                push_threat!(out_black, 1, color * 6, from, to, attacked, king_squares[1]);
            }

            if let Some(to) = pawn_forward_square(color, from) {
                if all_pawns & (1u64 << to) != 0 {
                    let attacked = piece_at(state, to);
                    push_threat!(out_white, 0, color * 6, from, to, attacked, king_squares[0]);
                    push_threat!(out_black, 1, color * 6, from, to, attacked, king_squares[1]);
                }
            }
        }

        for piece_type in 1..5u32 {
            let piece = color * 6 + piece_type;
            let mut pieces = state.bb[piece as usize];
            while pieces != 0 {
                let from = pieces.trailing_zeros();
                pieces &= pieces - 1;
                let mut attacks = attacks_bb(piece_type, from, occupancy) & occupancy;
                while attacks != 0 {
                    let to = attacks.trailing_zeros();
                    attacks &= attacks - 1;
                    let attacked = piece_at(state, to);
                    push_threat!(out_white, 0, piece, from, to, attacked, king_squares[0]);
                    push_threat!(out_black, 1, piece, from, to, attacked, king_squares[1]);
                }
            }
        }
    }
    #[cfg(feature = "search-perf")]
    {
        let __perf_dt = crate::search::perf::rdtsc().wrapping_sub(__perf_t0);
        crate::search::perf::THREAT_SCAN_CYCLES
            .fetch_add(__perf_dt, std::sync::atomic::Ordering::Relaxed);
        crate::search::perf::THREAT_SCAN_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

fn find_king(state: &BoardState, perspective: u32) -> u32 {
    state.bb[if perspective == 0 { 5 } else { 11 }].trailing_zeros()
}

pub(crate) trait EmberV2Backend: NnueBackend {
    fn add_i8_row(accumulator: &mut [i16], row: &[i8]);
    fn sub_i8_row(accumulator: &mut [i16], row: &[i8]);
    fn transform(accumulator: &[i16; HIDDEN_SIZE], output: &mut [u8]);
    fn dot(input: &[u8], weights: &[i8]) -> i32;
    fn fc0(transformed: &[u8; HIDDEN_SIZE], weights: &[i8], biases: &[i32], output: &mut [i32; 32]);

    fn apply_row_ops(
        accumulator: &mut [i16; HIDDEN_SIZE],
        psq_ops: &[u32],
        threat_ops: &[u32],
        net: &EmberV2Data,
    ) {
        for &op in psq_ops.iter() {
            let index = (op & !PSQ_REMOVE_BIT) as usize;
            let row = &net.psq_weights[index * HIDDEN_SIZE..(index + 1) * HIDDEN_SIZE];
            if op & PSQ_REMOVE_BIT != 0 {
                Self::sub_row(accumulator, row);
            } else {
                Self::add_row(accumulator, row);
            }
        }
        for &op in threat_ops.iter() {
            let index = (op & !THREAT_REMOVE_BIT) as usize;
            let row = &net.threat_weights[index * HIDDEN_SIZE..(index + 1) * HIDDEN_SIZE];
            if op & THREAT_REMOVE_BIT != 0 {
                Self::sub_i8_row(accumulator, row);
            } else {
                Self::add_i8_row(accumulator, row);
            }
        }
    }
}

const THREAT_BITSET_WORDS: usize = THREAT_DIMS.div_ceil(64);
const THREAT_SLOT_MIN_OCCUPANCY: u32 = 16;

#[derive(Default)]
pub(crate) struct EmberV2ThreatDiffScratch {
    old_bits: Vec<u64>,
    new_bits: Vec<u64>,
    slot_rem: [Vec<u16>; 2],
    slot_add: [Vec<u16>; 2],
    slot_rem_bits: Vec<u64>,
    slot_add_bits: Vec<u64>,
    pending_psq: [Vec<u32>; 2],
    pending_threat: [Vec<u32>; 2],
}

impl EmberV2ThreatDiffScratch {
    pub(crate) fn new() -> Self {
        Self {
            old_bits: vec![0; THREAT_BITSET_WORDS * 2],
            new_bits: vec![0; THREAT_BITSET_WORDS * 2],
            slot_rem: [Vec::with_capacity(64), Vec::with_capacity(64)],
            slot_add: [Vec::with_capacity(64), Vec::with_capacity(64)],
            slot_rem_bits: vec![0; THREAT_BITSET_WORDS * 2],
            slot_add_bits: vec![0; THREAT_BITSET_WORDS * 2],
            pending_psq: [Vec::with_capacity(64), Vec::with_capacity(64)],
            pending_threat: [Vec::with_capacity(64), Vec::with_capacity(64)],
        }
    }
}

const PSQ_REMOVE_BIT: u32 = 1 << 31;
const THREAT_REMOVE_BIT: u32 = 1 << 31;

fn push_psq_row_op(
    psqt: &mut [i32; PSQT_BUCKETS],
    ops: &mut Vec<u32>,
    net: &EmberV2Data,
    index: usize,
    remove: bool,
) {
    let psqt_row = &net.psqt[index * PSQT_BUCKETS..(index + 1) * PSQT_BUCKETS];
    if remove {
        for (value, weight) in psqt.iter_mut().zip(psqt_row.iter()) {
            *value = value.wrapping_sub(*weight);
        }
        ops.push(index as u32 | PSQ_REMOVE_BIT);
    } else {
        for (value, weight) in psqt.iter_mut().zip(psqt_row.iter()) {
            *value = value.wrapping_add(*weight);
        }
        ops.push(index as u32);
    }
}

fn push_threat_row_op(
    psqt: &mut [i32; PSQT_BUCKETS],
    ops: &mut Vec<u32>,
    net: &EmberV2Data,
    index: usize,
    remove: bool,
) {
    let psqt_row = &net.threat_psqt[index * PSQT_BUCKETS..(index + 1) * PSQT_BUCKETS];
    if remove {
        for (value, weight) in psqt.iter_mut().zip(psqt_row.iter()) {
            *value = value.wrapping_sub(*weight);
        }
        ops.push(index as u32 | THREAT_REMOVE_BIT);
    } else {
        for (value, weight) in psqt.iter_mut().zip(psqt_row.iter()) {
            *value = value.wrapping_add(*weight);
        }
        ops.push(index as u32);
    }
}

fn flush_row_ops<B: EmberV2Backend>(
    accumulator: &mut [i16; HIDDEN_SIZE],
    psq_ops: &mut Vec<u32>,
    threat_ops: &mut Vec<u32>,
    net: &EmberV2Data,
) {
    B::apply_row_ops(accumulator, psq_ops, threat_ops, net);
    psq_ops.clear();
    threat_ops.clear();
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,bmi1,bmi2,fma,lzcnt,popcnt")]
unsafe fn apply_row_ops_x86_v3(
    accumulator: &mut [i16; HIDDEN_SIZE],
    psq_ops: &[u32],
    threat_ops: &[u32],
    net: &EmberV2Data,
) {
    use std::arch::x86_64::*;

    const LANES: usize = 16;
    const VECTORS: usize = 4;
    const BLOCK: usize = LANES * VECTORS;

    let psq_rows = net.psq_weights.as_ptr();
    let threat_rows = net.threat_weights.as_ptr();
    let accumulator_ptr = accumulator.as_mut_ptr();

    let mut block = 0usize;
    while block < HIDDEN_SIZE {
        let mut lanes = [
            _mm256_loadu_si256(accumulator_ptr.add(block).cast::<__m256i>()),
            _mm256_loadu_si256(accumulator_ptr.add(block + 16).cast::<__m256i>()),
            _mm256_loadu_si256(accumulator_ptr.add(block + 32).cast::<__m256i>()),
            _mm256_loadu_si256(accumulator_ptr.add(block + 48).cast::<__m256i>()),
        ];

        for &op in psq_ops {
            let row = psq_rows.add(((op & !PSQ_REMOVE_BIT) as usize) * HIDDEN_SIZE + block);
            if op & PSQ_REMOVE_BIT != 0 {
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
            let row = threat_rows.add(((op & !THREAT_REMOVE_BIT) as usize) * HIDDEN_SIZE + block);
            let low = _mm256_loadu_si256(row.cast::<__m256i>());
            let high = _mm256_loadu_si256(row.add(32).cast::<__m256i>());
            let widened = [
                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(low)),
                _mm256_cvtepi8_epi16(_mm256_extracti128_si256(low, 1)),
                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(high)),
                _mm256_cvtepi8_epi16(_mm256_extracti128_si256(high, 1)),
            ];
            if op & THREAT_REMOVE_BIT != 0 {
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

fn diff_threat_rows<B: EmberV2Backend>(
    accumulator: &mut EmberV2Accumulator,
    parent: &EmberV2Accumulator,
    net: &EmberV2Data,
    side: usize,
    new_list: &[u16],
    scratch: &mut EmberV2ThreatDiffScratch,
) -> usize {
    let old_list = &parent.threat_indices[side];
    let word_base = side * THREAT_BITSET_WORDS;
    let old_bits = &mut scratch.old_bits[word_base..word_base + THREAT_BITSET_WORDS];
    let new_bits = &mut scratch.new_bits[word_base..word_base + THREAT_BITSET_WORDS];

    for &index in old_list {
        old_bits[(index >> 6) as usize] |= 1u64 << (index & 63);
    }
    for &index in new_list {
        new_bits[(index >> 6) as usize] |= 1u64 << (index & 63);
    }

    let mut ops = 0usize;
    for &index in old_list {
        if new_bits[(index >> 6) as usize] & (1u64 << (index & 63)) == 0 {
            push_threat_row_op(
                &mut accumulator.psqt[side],
                &mut scratch.pending_threat[side],
                net,
                index as usize,
                true,
            );
            ops += 1;
        }
    }
    for &index in new_list {
        if old_bits[(index >> 6) as usize] & (1u64 << (index & 63)) == 0 {
            push_threat_row_op(
                &mut accumulator.psqt[side],
                &mut scratch.pending_threat[side],
                net,
                index as usize,
                false,
            );
            ops += 1;
        }
    }

    for &index in old_list {
        old_bits[(index >> 6) as usize] &= !(1u64 << (index & 63));
    }
    for &index in new_list {
        new_bits[(index >> 6) as usize] &= !(1u64 << (index & 63));
    }
    flush_row_ops::<B>(
        &mut accumulator.accumulation[side],
        &mut scratch.pending_psq[side],
        &mut scratch.pending_threat[side],
        net,
    );
    ops
}

#[inline(always)]
fn slider_matches_direction(piece: u32, straight: bool) -> bool {
    let piece_type = piece % 6;
    if straight {
        piece_type == 3 || piece_type == 4
    } else {
        piece_type == 2 || piece_type == 4
    }
}

fn threat_targets_of_slot(occupancy: u64, all_pawns: u64, piece: u32, from: u32) -> u64 {
    let piece_type = piece % 6;
    if piece_type == 0 {
        let color = piece / 6;
        let mut targets = pawn_attacks_bb(color, from) & occupancy;
        if let Some(forward) = pawn_forward_square(color, from) {
            if all_pawns & (1u64 << forward) != 0 {
                targets |= 1u64 << forward;
            }
        }
        targets
    } else {
        attacks_bb(piece_type, from, occupancy) & occupancy
    }
}

static RAY_MASK: [[u64; 8]; 64] = {
    let mut table = [[0u64; 8]; 64];
    let mut square = 0usize;
    while square < 64 {
        let rank = square / 8;
        let file = square % 8;
        let mut step = 1usize;
        while step <= 7 {
            if rank >= step {
                table[square][0] |= 1u64 << ((rank - step) * 8 + file);
            }
            if rank + step <= 7 {
                table[square][1] |= 1u64 << ((rank + step) * 8 + file);
            }
            if file >= step {
                table[square][2] |= 1u64 << (rank * 8 + (file - step));
            }
            if file + step <= 7 {
                table[square][3] |= 1u64 << (rank * 8 + (file + step));
            }
            if rank >= step && file >= step {
                table[square][4] |= 1u64 << ((rank - step) * 8 + (file - step));
            }
            if rank + step <= 7 && file + step <= 7 {
                table[square][5] |= 1u64 << ((rank + step) * 8 + (file + step));
            }
            if rank >= step && file + step <= 7 {
                table[square][6] |= 1u64 << ((rank - step) * 8 + (file + step));
            }
            if rank + step <= 7 && file >= step {
                table[square][7] |= 1u64 << ((rank + step) * 8 + (file - step));
            }
            step += 1;
        }
        square += 1;
    }
    table
};

#[allow(clippy::too_many_arguments)]
fn apply_incremental_threat_update<B: EmberV2Backend>(
    accumulator: &mut EmberV2Accumulator,
    parent: &EmberV2Accumulator,
    net: &EmberV2Data,
    before: &BoardState,
    after: &BoardState,
    king_squares: [u32; 2],
    mut new_lists: [&mut Vec<u16>; 2],
    scratch: &mut EmberV2ThreatDiffScratch,
) -> usize {
    let occupancy_before = before.bb.iter().copied().fold(0u64, |all, bb| all | bb);
    let occupancy_after = after.bb.iter().copied().fold(0u64, |all, bb| all | bb);
    let pawns_before = before.bb[0] | before.bb[6];
    let pawns_after = after.bb[0] | after.bb[6];

    let rem = &mut scratch.slot_rem;
    let add = &mut scratch.slot_add;
    rem[0].clear();
    rem[1].clear();
    add[0].clear();
    add[1].clear();

    macro_rules! push_pair {
        ($is_removal:expr, $piece:expr, $from:expr, $to:expr, $victim:expr) => {{
            let victim_index = $victim;
            for side in 0..2usize {
                let index = threat_lut().make_index(
                    side as u32,
                    $piece,
                    $from,
                    $to,
                    victim_index,
                    king_squares[side],
                );
                if index < THREAT_DIMS {
                    let bit = 1u64 << (index & 63);
                    let word = side * THREAT_BITSET_WORDS + (index >> 6) as usize;
                    let bits = if $is_removal {
                        &mut scratch.slot_rem_bits
                    } else {
                        &mut scratch.slot_add_bits
                    };
                    if bits[word] & bit == 0 {
                        bits[word] |= bit;
                        if $is_removal {
                            rem[side].push(index as u16);
                        } else {
                            add[side].push(index as u16);
                        }
                    }
                }
            }
        }};
    }

    let mut changed = 0u64;
    for (before_pieces, after_pieces) in before.bb.iter().zip(after.bb.iter()) {
        changed |= before_pieces ^ after_pieces;
    }
    while changed != 0 {
        let square = changed.trailing_zeros();
        changed &= changed - 1;
        let ray_masks = &RAY_MASK[square as usize];
        for (state, occupancy, _all_pawns, is_removal) in [
            (before, occupancy_before, pawns_before, true),
            (after, occupancy_after, pawns_after, false),
        ] {
            let square_bit = 1u64 << square;
            let x_occupied = occupancy & square_bit != 0;
            let victim_here = u32::from(state.mailbox[square as usize]);
            let blockers = attacks_bb(4, square, occupancy & !square_bit) & occupancy;
            for line in 0..4usize {
                let straight = line < 2;
                let ray_a = blockers & ray_masks[line * 2];
                let ray_b = blockers & ray_masks[line * 2 + 1];
                if x_occupied {
                    for ray in [ray_a, ray_b] {
                        if ray == 0 {
                            continue;
                        }
                        let from = ray.trailing_zeros();
                        let piece = u32::from(state.mailbox[from as usize]);
                        if slider_matches_direction(piece, straight) {
                            push_pair!(is_removal, piece, from, square, victim_here);
                        }
                    }
                } else if ray_a != 0 && ray_b != 0 {
                    let from_a = ray_a.trailing_zeros();
                    let from_b = ray_b.trailing_zeros();
                    let piece_a = u32::from(state.mailbox[from_a as usize]);
                    let piece_b = u32::from(state.mailbox[from_b as usize]);
                    if slider_matches_direction(piece_a, straight) {
                        push_pair!(is_removal, piece_a, from_a, from_b, piece_b);
                    }
                    if slider_matches_direction(piece_b, straight) {
                        push_pair!(is_removal, piece_b, from_b, from_a, piece_a);
                    }
                }
            }

            if !x_occupied {
                continue;
            }
            let knight_planes = state.bb[1] | state.bb[7];
            let mut knights = crate::board::KNIGHT_ATTACKS[square as usize] & knight_planes;
            while knights != 0 {
                let from = knights.trailing_zeros();
                knights &= knights - 1;
                push_pair!(
                    is_removal,
                    u32::from(state.mailbox[from as usize]),
                    from,
                    square,
                    victim_here
                );
            }
            let mut white_pawns = pawn_attacks_bb(1, square) & state.bb[0];
            while white_pawns != 0 {
                let from = white_pawns.trailing_zeros();
                white_pawns &= white_pawns - 1;
                push_pair!(is_removal, 0, from, square, victim_here);
            }
            let mut black_pawns = pawn_attacks_bb(0, square) & state.bb[6];
            while black_pawns != 0 {
                let from = black_pawns.trailing_zeros();
                black_pawns &= black_pawns - 1;
                push_pair!(is_removal, 6, from, square, victim_here);
            }
            if victim_here % 6 == 0 {
                if square < 56 && state.bb[0] & (1u64 << (square + 8)) != 0 {
                    push_pair!(is_removal, 0, square + 8, square, victim_here);
                }
                if square >= 8 && state.bb[6] & (1u64 << (square - 8)) != 0 {
                    push_pair!(is_removal, 6, square - 8, square, victim_here);
                }
            }
        }
    }

    for plane in 0..12usize {
        let moved = before.bb[plane] ^ after.bb[plane];
        if moved == 0 {
            continue;
        }
        let mut candidates = moved;
        while candidates != 0 {
            let from = candidates.trailing_zeros();
            candidates &= candidates - 1;
            let had = before.bb[plane] & (1u64 << from) != 0;
            let has = after.bb[plane] & (1u64 << from) != 0;
            let piece_before = u32::from(before.mailbox[from as usize]);
            let piece_after = u32::from(after.mailbox[from as usize]);
            let old_targets = if had {
                threat_targets_of_slot(occupancy_before, pawns_before, piece_before, from)
            } else {
                0
            };
            let new_targets = if has {
                threat_targets_of_slot(occupancy_after, pawns_after, piece_after, from)
            } else {
                0
            };
            let mut union = old_targets | new_targets;
            while union != 0 {
                let to = union.trailing_zeros();
                union &= union - 1;
                let mask = 1u64 << to;
                let in_old = old_targets & mask != 0;
                let in_new = new_targets & mask != 0;
                if in_old && in_new && piece_at(before, to) == piece_at(after, to) {
                    continue;
                }
                if in_old {
                    push_pair!(true, piece_before, from, to, piece_at(before, to));
                }
                if in_new {
                    push_pair!(false, piece_after, from, to, piece_at(after, to));
                }
            }
        }
    }

    let mut total_rows = 0usize;
    for side in 0..2usize {
        let word_base = side * THREAT_BITSET_WORDS;

        for &index in &rem[side] {
            push_threat_row_op(
                &mut accumulator.psqt[side],
                &mut scratch.pending_threat[side],
                net,
                index as usize,
                true,
            );
        }

        let list = &mut new_lists[side];
        list.clear();
        let mut removed_seen = 0usize;
        for &index in &parent.threat_indices[side] {
            let word = word_base + (index >> 6) as usize;
            let bit = 1u64 << (index & 63);
            if scratch.slot_rem_bits[word] & bit == 0 {
                list.push(index);
            } else {
                removed_seen += 1;
            }
        }
        debug_assert_eq!(removed_seen, rem[side].len(), "stale threat list state");
        debug_assert!(
            add[side]
                .iter()
                .all(|index| !parent.threat_indices[side].contains(index)),
            "incremental threat add already active in the parent list"
        );
        list.extend_from_slice(&add[side]);

        for &index in &add[side] {
            push_threat_row_op(
                &mut accumulator.psqt[side],
                &mut scratch.pending_threat[side],
                net,
                index as usize,
                false,
            );
        }

        for &index in &rem[side] {
            scratch.slot_rem_bits[word_base + (index >> 6) as usize] &= !(1u64 << (index & 63));
        }
        for &index in &add[side] {
            scratch.slot_add_bits[word_base + (index >> 6) as usize] &= !(1u64 << (index & 63));
        }
        flush_row_ops::<B>(
            &mut accumulator.accumulation[side],
            &mut scratch.pending_psq[side],
            &mut scratch.pending_threat[side],
            net,
        );
        total_rows += rem[side].len() + add[side].len();
    }
    total_rows
}

#[derive(Clone)]
pub(crate) struct EmberV2Accumulator {
    accumulation: [[i16; HIDDEN_SIZE]; 2],
    psqt: [[i32; PSQT_BUCKETS]; 2],
    threat_indices: [Vec<u16>; 2],
}

impl EmberV2Accumulator {
    pub(crate) fn new() -> Self {
        Self {
            accumulation: [[0; HIDDEN_SIZE]; 2],
            psqt: [[0; PSQT_BUCKETS]; 2],
            threat_indices: [Vec::new(), Vec::new()],
        }
    }

    pub(crate) fn refresh_with_backend<B: EmberV2Backend>(
        &mut self,
        net: &EmberV2Data,
        state: &BoardState,
    ) {
        #[cfg(feature = "search-perf")]
        let __perf_t0 = crate::search::perf::rdtsc();
        let mut threat_lists = [
            std::mem::take(&mut self.threat_indices[0]),
            std::mem::take(&mut self.threat_indices[1]),
        ];
        let [list_white, list_black] = &mut threat_lists;
        collect_active_threat_indices_both(state, [list_white, list_black]);
        let mut psq_ops = Vec::with_capacity(64);
        let mut threat_ops = Vec::with_capacity(64);
        for perspective in 0..2u32 {
            let side = perspective as usize;
            self.rebuild_perspective::<B>(
                net,
                state,
                perspective,
                &threat_lists[side],
                &mut psq_ops,
                &mut threat_ops,
            );
        }
        self.threat_indices = threat_lists;
        #[cfg(feature = "search-perf")]
        {
            let __perf_dt = crate::search::perf::rdtsc().wrapping_sub(__perf_t0);
            crate::search::perf::ACC_REFRESH_CYCLES
                .fetch_add(__perf_dt, std::sync::atomic::Ordering::Relaxed);
            crate::search::perf::ACC_REFRESH_CALLS
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn rebuild_perspective<B: EmberV2Backend>(
        &mut self,
        net: &EmberV2Data,
        state: &BoardState,
        perspective: u32,
        threat_list: &[u16],
        psq_ops: &mut Vec<u32>,
        threat_ops: &mut Vec<u32>,
    ) {
        let side = perspective as usize;
        for (value, bias) in self.accumulation[side].iter_mut().zip(net.ft_bias.iter()) {
            *value = *bias;
        }
        self.psqt[side].fill(0);

        let king_square = find_king(state, perspective);
        for piece in 0..12u32 {
            let mut pieces = state.bb[piece as usize];
            while pieces != 0 {
                let square = pieces.trailing_zeros();
                pieces &= pieces - 1;
                let index = halfka_index(perspective, square, piece, king_square);
                debug_assert!(index < PSQ_DIMS);
                push_psq_row_op(&mut self.psqt[side], psq_ops, net, index, false);
            }
        }

        for &index in threat_list {
            push_threat_row_op(&mut self.psqt[side], threat_ops, net, index as usize, false);
        }

        flush_row_ops::<B>(&mut self.accumulation[side], psq_ops, threat_ops, net);
    }

    pub(crate) fn update_from_parent_with_backend<B: EmberV2Backend>(
        &mut self,
        parent: &Self,
        net: &EmberV2Data,
        before: &BoardState,
        after: &BoardState,
        scratch: &mut EmberV2ThreatDiffScratch,
    ) {
        #[cfg(feature = "search-perf")]
        let __perf_t0 = crate::search::perf::rdtsc();
        self.accumulation = parent.accumulation;
        self.psqt = parent.psqt;
        #[cfg(feature = "search-perf")]
        {
            let __perf_dt = crate::search::perf::rdtsc().wrapping_sub(__perf_t0);
            crate::search::perf::ACC_COPY_CYCLES
                .fetch_add(__perf_dt, std::sync::atomic::Ordering::Relaxed);
        }

        let mut threat_lists = [
            std::mem::take(&mut self.threat_indices[0]),
            std::mem::take(&mut self.threat_indices[1]),
        ];
        let [list_white, list_black] = &mut threat_lists;

        let mut changed_squares = 0u64;
        for (before_pieces, after_pieces) in before.bb.iter().zip(after.bb.iter()) {
            changed_squares |= before_pieces ^ after_pieces;
        }

        #[cfg_attr(not(feature = "search-perf"), allow(unused_assignments))]
        let mut threat_row_ops = 0usize;
        let kings_before = [find_king(before, 0), find_king(before, 1)];
        let kings_after = [find_king(after, 0), find_king(after, 1)];
        let occupancy_before = before
            .bb
            .iter()
            .copied()
            .fold(0u64, |all, bb| all | bb)
            .count_ones();
        if kings_before == kings_after && occupancy_before >= THREAT_SLOT_MIN_OCCUPANCY {
            if parent.threat_indices[0].is_empty() && parent.threat_indices[1].is_empty() {
                self.refresh_with_backend::<B>(net, after);
                #[cfg(feature = "search-perf")]
                {
                    let __perf_dt = crate::search::perf::rdtsc().wrapping_sub(__perf_t0);
                    crate::search::perf::ACC_THREATDIFF_CYCLES
                        .fetch_add(__perf_dt, std::sync::atomic::Ordering::Relaxed);
                    crate::search::perf::ACC_REFRESH_UPDATE_CYCLES
                        .fetch_add(__perf_dt, std::sync::atomic::Ordering::Relaxed);
                    crate::search::perf::ACC_REFRESH_UPDATE_CALLS
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                #[cfg(not(feature = "search-perf"))]
                {
                    let _ = threat_row_ops;
                }
                return;
            }
            threat_row_ops += apply_incremental_threat_update::<B>(
                self,
                parent,
                net,
                before,
                after,
                kings_after,
                [list_white, list_black],
                scratch,
            );
            for perspective in 0..2u32 {
                #[cfg(feature = "search-perf")]
                let __perf_t_diff = crate::search::perf::rdtsc();
                let side = perspective as usize;
                let king_square = kings_after[side];
                let mut squares = changed_squares;
                while squares != 0 {
                    let square = squares.trailing_zeros();
                    squares &= squares - 1;
                    let before_piece = before.mailbox[square as usize];
                    let after_piece = after.mailbox[square as usize];
                    if before_piece == after_piece {
                        continue;
                    }
                    #[cfg(feature = "search-perf")]
                    crate::search::perf::ACC_PIECE_ROWS
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if before_piece != EMPTY_SQ {
                        let index =
                            halfka_index(perspective, square, u32::from(before_piece), king_square);
                        push_psq_row_op(
                            &mut self.psqt[side],
                            &mut scratch.pending_psq[side],
                            net,
                            index,
                            true,
                        );
                    }
                    if after_piece != EMPTY_SQ {
                        let index =
                            halfka_index(perspective, square, u32::from(after_piece), king_square);
                        push_psq_row_op(
                            &mut self.psqt[side],
                            &mut scratch.pending_psq[side],
                            net,
                            index,
                            false,
                        );
                    }
                }
                flush_row_ops::<B>(
                    &mut self.accumulation[side],
                    &mut scratch.pending_psq[side],
                    &mut scratch.pending_threat[side],
                    net,
                );
                #[cfg(feature = "search-perf")]
                {
                    let __perf_dt = crate::search::perf::rdtsc().wrapping_sub(__perf_t_diff);
                    crate::search::perf::ACC_DIFF_CYCLES
                        .fetch_add(__perf_dt, std::sync::atomic::Ordering::Relaxed);
                }
            }
            self.threat_indices = threat_lists;
            #[cfg(feature = "search-perf")]
            {
                crate::search::perf::ACC_THREAT_ROWS
                    .fetch_add(threat_row_ops as u64, std::sync::atomic::Ordering::Relaxed);
                let __perf_dt = crate::search::perf::rdtsc().wrapping_sub(__perf_t0);
                crate::search::perf::ACC_THREATDIFF_CYCLES
                    .fetch_add(__perf_dt, std::sync::atomic::Ordering::Relaxed);
                crate::search::perf::ACC_SLOT_UPDATE_CYCLES
                    .fetch_add(__perf_dt, std::sync::atomic::Ordering::Relaxed);
                crate::search::perf::ACC_SLOT_UPDATE_CALLS
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            #[cfg(not(feature = "search-perf"))]
            {
                let _ = threat_row_ops;
            }
            return;
        }

        collect_active_threat_indices_both(after, [list_white, list_black]);
        #[cfg(feature = "search-perf")]
        let __perf_t1 = crate::search::perf::rdtsc();

        for perspective in 0..2u32 {
            let side = perspective as usize;
            if kings_before[perspective as usize] != kings_after[perspective as usize] {
                #[cfg(feature = "search-perf")]
                let __perf_t_rebuild = crate::search::perf::rdtsc();
                self.rebuild_perspective::<B>(
                    net,
                    after,
                    perspective,
                    &threat_lists[side],
                    &mut scratch.pending_psq[side],
                    &mut scratch.pending_threat[side],
                );
                #[cfg(feature = "search-perf")]
                {
                    let __perf_dt = crate::search::perf::rdtsc().wrapping_sub(__perf_t_rebuild);
                    crate::search::perf::ACC_REBUILD_CYCLES
                        .fetch_add(__perf_dt, std::sync::atomic::Ordering::Relaxed);
                    crate::search::perf::ACC_REBUILD_CALLS
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                continue;
            }

            let king_square = kings_after[perspective as usize];
            #[cfg(feature = "search-perf")]
            let __perf_t_diff = crate::search::perf::rdtsc();
            let mut squares = changed_squares;
            while squares != 0 {
                let square = squares.trailing_zeros();
                squares &= squares - 1;
                let before_piece = before.mailbox[square as usize];
                let after_piece = after.mailbox[square as usize];
                if before_piece == after_piece {
                    continue;
                }
                #[cfg(feature = "search-perf")]
                crate::search::perf::ACC_PIECE_ROWS
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if before_piece != EMPTY_SQ {
                    let index =
                        halfka_index(perspective, square, u32::from(before_piece), king_square);
                    push_psq_row_op(
                        &mut self.psqt[side],
                        &mut scratch.pending_psq[side],
                        net,
                        index,
                        true,
                    );
                }
                if after_piece != EMPTY_SQ {
                    let index =
                        halfka_index(perspective, square, u32::from(after_piece), king_square);
                    push_psq_row_op(
                        &mut self.psqt[side],
                        &mut scratch.pending_psq[side],
                        net,
                        index,
                        false,
                    );
                }
            }
            #[cfg(feature = "search-perf")]
            {
                let __perf_dt = crate::search::perf::rdtsc().wrapping_sub(__perf_t_diff);
                crate::search::perf::ACC_DIFF_CYCLES
                    .fetch_add(__perf_dt, std::sync::atomic::Ordering::Relaxed);
            }

            #[cfg(feature = "search-perf")]
            let __perf_t_tdiff = crate::search::perf::rdtsc();
            #[cfg(feature = "search-perf")]
            {
                threat_row_ops +=
                    diff_threat_rows::<B>(self, parent, net, side, &threat_lists[side], scratch);
                let __perf_dt = crate::search::perf::rdtsc().wrapping_sub(__perf_t_tdiff);
                crate::search::perf::ACC_THREATSORT_CYCLES
                    .fetch_add(__perf_dt, std::sync::atomic::Ordering::Relaxed);
            }
            #[cfg(not(feature = "search-perf"))]
            {
                diff_threat_rows::<B>(self, parent, net, side, &threat_lists[side], scratch);
            }
        }
        self.threat_indices = threat_lists;
        #[cfg(feature = "search-perf")]
        {
            crate::search::perf::ACC_THREAT_ROWS
                .fetch_add(threat_row_ops as u64, std::sync::atomic::Ordering::Relaxed);
            let __perf_dt = crate::search::perf::rdtsc().wrapping_sub(__perf_t0);
            crate::search::perf::ACC_THREATDIFF_CYCLES
                .fetch_add(__perf_dt, std::sync::atomic::Ordering::Relaxed);
            crate::search::perf::ACC_SCAN_UPDATE_CYCLES
                .fetch_add(__perf_dt, std::sync::atomic::Ordering::Relaxed);
            crate::search::perf::ACC_SCAN_UPDATE_CALLS
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

fn transformed_feature(accumulator: &[i16; HIDDEN_SIZE], index: usize) -> u8 {
    let a = i32::from(accumulator[index]).clamp(0, FT_MAX_VAL);
    let b = i32::from(accumulator[HIDDEN_SIZE / 2 + index]).clamp(0, FT_MAX_VAL);
    (a * b / 512) as u8
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2")]
unsafe fn transformed_features_avx2(accumulator: &[i16; HIDDEN_SIZE], output: &mut [u8]) {
    debug_assert_eq!(output.len(), HIDDEN_SIZE / 2);
    let zero = _mm256_setzero_si256();
    let max255 = _mm256_set1_epi16(FT_MAX_VAL as i16);

    for offset in (0..HIDDEN_SIZE / 2).step_by(32) {
        let a_lo =
            unsafe { _mm256_loadu_si256(accumulator.as_ptr().add(offset).cast::<__m256i>()) };
        let a_hi =
            unsafe { _mm256_loadu_si256(accumulator.as_ptr().add(offset + 16).cast::<__m256i>()) };
        let b_lo = unsafe {
            _mm256_loadu_si256(
                accumulator
                    .as_ptr()
                    .add(HIDDEN_SIZE / 2 + offset)
                    .cast::<__m256i>(),
            )
        };
        let b_hi = unsafe {
            _mm256_loadu_si256(
                accumulator
                    .as_ptr()
                    .add(HIDDEN_SIZE / 2 + offset + 16)
                    .cast::<__m256i>(),
            )
        };

        let a_lo = _mm256_min_epi16(_mm256_max_epi16(a_lo, zero), max255);
        let a_hi = _mm256_min_epi16(_mm256_max_epi16(a_hi, zero), max255);
        let b_lo = _mm256_min_epi16(_mm256_max_epi16(b_lo, zero), max255);
        let b_hi = _mm256_min_epi16(_mm256_max_epi16(b_hi, zero), max255);

        let shifted_lo = _mm256_srli_epi16(_mm256_mullo_epi16(a_lo, b_lo), 9);
        let shifted_hi = _mm256_srli_epi16(_mm256_mullo_epi16(a_hi, b_hi), 9);

        let x = _mm256_permute2x128_si256(shifted_lo, shifted_hi, 0x20);
        let y = _mm256_permute2x128_si256(shifted_lo, shifted_hi, 0x31);
        let packed = _mm256_packus_epi16(x, y);
        unsafe {
            _mm256_storeu_si256(output.as_mut_ptr().add(offset).cast::<__m256i>(), packed);
        }
    }
}

fn transformed_features_scalar(accumulator: &[i16; HIDDEN_SIZE], output: &mut [u8]) {
    debug_assert_eq!(output.len(), HIDDEN_SIZE / 2);
    for (index, slot) in output.iter_mut().enumerate() {
        *slot = transformed_feature(accumulator, index);
    }
}

macro_rules! define_simd_v2_kernels {
    (
        $add_i8:ident,
        $sub_i8:ident,
        $transform:ident,
        $dot:ident,
        $fc0:ident,
        $i8_vector:ty,
        $u8_vector:ty,
        $i16_vector:ty,
        $i32_vector:ty,
        $lanes:expr
    ) => {
        #[inline(always)]
        fn $add_i8(accumulator: &mut [i16], row: &[i8]) {
            debug_assert_eq!(accumulator.len(), row.len());
            let (accumulator_chunks, accumulator_tail) = accumulator.as_chunks_mut::<$lanes>();
            let (row_chunks, row_tail) = row.as_chunks::<$lanes>();
            for (accumulator_chunk, row_chunk) in accumulator_chunks.iter_mut().zip(row_chunks) {
                let accumulator_values = <$i16_vector>::from_array(*accumulator_chunk);
                let row_values = <$i8_vector>::from_array(*row_chunk).cast::<i16>();
                *accumulator_chunk = (accumulator_values + row_values).to_array();
            }
            crate::simd::scalar_add_i8_row(accumulator_tail, row_tail);
        }

        #[inline(always)]
        fn $sub_i8(accumulator: &mut [i16], row: &[i8]) {
            debug_assert_eq!(accumulator.len(), row.len());
            let (accumulator_chunks, accumulator_tail) = accumulator.as_chunks_mut::<$lanes>();
            let (row_chunks, row_tail) = row.as_chunks::<$lanes>();
            for (accumulator_chunk, row_chunk) in accumulator_chunks.iter_mut().zip(row_chunks) {
                let accumulator_values = <$i16_vector>::from_array(*accumulator_chunk);
                let row_values = <$i8_vector>::from_array(*row_chunk).cast::<i16>();
                *accumulator_chunk = (accumulator_values - row_values).to_array();
            }
            crate::simd::scalar_sub_i8_row(accumulator_tail, row_tail);
        }

        #[allow(dead_code)]
        #[inline(always)]
        fn $transform(accumulator: &[i16; HIDDEN_SIZE], output: &mut [u8]) {
            debug_assert_eq!(output.len(), HIDDEN_SIZE / 2);
            let (first, second) = accumulator.split_at(HIDDEN_SIZE / 2);
            let (first_chunks, first_tail) = first.as_chunks::<$lanes>();
            let (second_chunks, second_tail) = second.as_chunks::<$lanes>();
            let (output_chunks, output_tail) = output.as_chunks_mut::<$lanes>();
            let zero = <$i32_vector>::splat(0);
            let maximum = <$i32_vector>::splat(FT_MAX_VAL);
            for ((first_chunk, second_chunk), output_chunk) in
                first_chunks.iter().zip(second_chunks).zip(output_chunks)
            {
                let first_values = <$i16_vector>::from_array(*first_chunk)
                    .cast::<i32>()
                    .simd_clamp(zero, maximum);
                let second_values = <$i16_vector>::from_array(*second_chunk)
                    .cast::<i32>()
                    .simd_clamp(zero, maximum);
                *output_chunk = ((first_values * second_values) / <$i32_vector>::splat(512))
                    .cast::<u8>()
                    .to_array();
            }
            debug_assert!(first_tail.is_empty());
            debug_assert!(second_tail.is_empty());
            debug_assert!(output_tail.is_empty());
        }

        #[allow(dead_code)]
        #[inline(always)]
        fn $dot(input: &[u8], weights: &[i8]) -> i32 {
            debug_assert_eq!(input.len(), weights.len());
            let (input_chunks, input_tail) = input.as_chunks::<$lanes>();
            let (weight_chunks, weight_tail) = weights.as_chunks::<$lanes>();
            let mut sum = 0i32;
            for (input_chunk, weight_chunk) in input_chunks.iter().zip(weight_chunks) {
                let input_values = <$u8_vector>::from_array(*input_chunk).cast::<i32>();
                let weight_values = <$i8_vector>::from_array(*weight_chunk).cast::<i32>();
                sum = sum.wrapping_add((input_values * weight_values).reduce_sum());
            }
            input_tail
                .iter()
                .zip(weight_tail)
                .fold(sum, |sum, (&input, &weight)| {
                    sum.wrapping_add(i32::from(input) * i32::from(weight))
                })
        }

        #[allow(dead_code)]
        #[inline(always)]
        fn $fc0(
            transformed: &[u8; HIDDEN_SIZE],
            weights: &[i8],
            biases: &[i32],
            output: &mut [i32; 32],
        ) {
            debug_assert_eq!(weights.len(), 32 * HIDDEN_SIZE);
            debug_assert_eq!(biases.len(), 32);
            for (index, value) in output.iter_mut().enumerate() {
                let row = &weights[index * HIDDEN_SIZE..(index + 1) * HIDDEN_SIZE];
                *value = biases[index].wrapping_add($dot(transformed, row));
            }
        }
    };
}

define_simd_v2_kernels!(
    add_i8_row_simd128,
    sub_i8_row_simd128,
    transformed_features_simd128,
    dot_product_simd128,
    fc0_forward_simd128,
    I8x128,
    U8x128,
    I16x128,
    I32x128,
    8
);
define_simd_v2_kernels!(
    add_i8_row_simd256,
    sub_i8_row_simd256,
    transformed_features_simd256,
    dot_product_simd256,
    fc0_forward_simd256,
    I8x256,
    U8x256,
    I16x256,
    I32x256,
    16
);
define_simd_v2_kernels!(
    add_i8_row_simd512,
    sub_i8_row_simd512,
    transformed_features_simd512,
    dot_product_simd512,
    fc0_forward_simd512,
    I8x512,
    U8x512,
    I16x512,
    I32x512,
    32
);

fn saturating_i16(value: i32) -> i16 {
    value.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

fn squared_clipped_relu(value: i32, weight_scale_bits: i32) -> u8 {
    let value = i64::from(saturating_i16(value));
    ((value * value) >> (2 * weight_scale_bits + 7)).min(127) as u8
}
fn clipped_relu(value: i32, weight_scale_bits: i32) -> u8 {
    (value >> weight_scale_bits).clamp(0, 127) as u8
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2")]
unsafe fn dot_product_avx2(input: &[u8], weights: &[i8]) -> i32 {
    debug_assert_eq!(input.len(), weights.len());
    debug_assert_eq!(input.len() % 32, 0);
    // SAFETY: inputs are clamped to [0,127] and weights fit in i8, so every
    // u8*i8 pair product and adjacent-pair sum fits in i16 (max 32258 < 32767);
    // `_mm256_maddubs_epi16` exactly reproduces the mullo+madd reference sum.
    let ones = _mm256_set1_epi16(1);
    let mut sums = _mm256_setzero_si256();
    for offset in (0..input.len()).step_by(32) {
        let input_bytes = _mm256_loadu_si256(input.as_ptr().add(offset).cast::<__m256i>());
        let weight_bytes = _mm256_loadu_si256(weights.as_ptr().add(offset).cast::<__m256i>());
        let pair_sums = _mm256_maddubs_epi16(input_bytes, weight_bytes);
        sums = _mm256_add_epi32(sums, _mm256_madd_epi16(pair_sums, ones));
    }

    let mut lanes = [0i32; 8];
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), sums) };
    lanes.into_iter().fold(0i32, i32::wrapping_add)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2")]
unsafe fn fc0_forward_avx2(
    transformed: &[u8; HIDDEN_SIZE],
    weights: &[i8],
    biases: &[i32],
    out: &mut [i32; 32],
) {
    debug_assert_eq!(weights.len(), 32 * HIDDEN_SIZE);
    debug_assert_eq!(biases.len(), 32);
    let ones = _mm256_set1_epi16(1);
    for group in 0..4 {
        let mut sums = [_mm256_setzero_si256(); 8];
        for offset in (0..HIDDEN_SIZE).step_by(32) {
            let input_bytes =
                unsafe { _mm256_loadu_si256(transformed.as_ptr().add(offset).cast::<__m256i>()) };
            for (lane, group_acc) in sums.iter_mut().enumerate() {
                let w_ptr = weights
                    .as_ptr()
                    .add((group * 8 + lane) * HIDDEN_SIZE + offset)
                    .cast::<__m256i>();
                let weight_bytes = unsafe { _mm256_loadu_si256(w_ptr) };
                let pair_sums = _mm256_maddubs_epi16(input_bytes, weight_bytes);
                *group_acc = _mm256_add_epi32(*group_acc, _mm256_madd_epi16(pair_sums, ones));
            }
        }
        for lane in 0..8 {
            let mut lanes = [0i32; 8];
            unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), sums[lane]) };
            out[group * 8 + lane] = biases[group * 8 + lane]
                .wrapping_add(lanes.into_iter().fold(0i32, i32::wrapping_add));
        }
    }
}

fn dot_product_scalar(input: &[u8], weights: &[i8]) -> i32 {
    debug_assert_eq!(input.len(), weights.len());
    input
        .iter()
        .zip(weights.iter())
        .fold(0i32, |sum, (&input, &weight)| {
            sum.wrapping_add(i32::from(input) * i32::from(weight))
        })
}

fn fc0_forward_scalar(
    transformed: &[u8; HIDDEN_SIZE],
    weights: &[i8],
    biases: &[i32],
    output: &mut [i32; 32],
) {
    debug_assert_eq!(weights.len(), 32 * HIDDEN_SIZE);
    debug_assert_eq!(biases.len(), 32);
    for (index, value) in output.iter_mut().enumerate() {
        let row = &weights[index * HIDDEN_SIZE..(index + 1) * HIDDEN_SIZE];
        *value = biases[index].wrapping_add(dot_product_scalar(transformed, row));
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn accumulate_dot_neon(
    sum: int32x4_t,
    input: std::arch::aarch64::int8x16_t,
    weights: std::arch::aarch64::int8x16_t,
) -> int32x4_t {
    let sum = vpadalq_s16(sum, vmull_s8(vget_low_s8(input), vget_low_s8(weights)));
    vpadalq_s16(sum, vmull_s8(vget_high_s8(input), vget_high_s8(weights)))
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_product_aarch64_neon(input: &[u8], weights: &[i8]) -> i32 {
    debug_assert_eq!(input.len(), weights.len());
    let vector_len = input.len() / 16 * 16;
    let mut sum = vdupq_n_s32(0);
    for offset in (0..vector_len).step_by(16) {
        let input_bytes = vreinterpretq_s8_u8(vld1q_u8(input.as_ptr().add(offset)));
        let weight_bytes = vld1q_s8(weights.as_ptr().add(offset));
        sum = accumulate_dot_neon(sum, input_bytes, weight_bytes);
    }
    input[vector_len..]
        .iter()
        .zip(&weights[vector_len..])
        .fold(vaddvq_s32(sum), |sum, (&input, &weight)| {
            sum.wrapping_add(i32::from(input) * i32::from(weight))
        })
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot_product_aarch64_dotprod(input: &[u8], weights: &[i8]) -> i32 {
    debug_assert_eq!(input.len(), weights.len());
    let vector_len = input.len() / 16 * 16;
    let mut sum = vdupq_n_s32(0);
    for offset in (0..vector_len).step_by(16) {
        let input_bytes = vreinterpretq_s8_u8(vld1q_u8(input.as_ptr().add(offset)));
        let weight_bytes = vld1q_s8(weights.as_ptr().add(offset));
        sum = vdotq_s32(sum, input_bytes, weight_bytes);
    }
    input[vector_len..]
        .iter()
        .zip(&weights[vector_len..])
        .fold(vaddvq_s32(sum), |sum, (&input, &weight)| {
            sum.wrapping_add(i32::from(input) * i32::from(weight))
        })
}

#[cfg(target_arch = "aarch64")]
unsafe fn fc0_forward_aarch64_neon(
    transformed: &[u8; HIDDEN_SIZE],
    weights: &[i8],
    biases: &[i32],
    output: &mut [i32; 32],
) {
    debug_assert_eq!(weights.len(), 32 * HIDDEN_SIZE);
    debug_assert_eq!(biases.len(), 32);
    for group in 0..4 {
        let mut sums = [vdupq_n_s32(0); 8];
        for offset in (0..HIDDEN_SIZE).step_by(16) {
            let input_bytes = vreinterpretq_s8_u8(vld1q_u8(transformed.as_ptr().add(offset)));
            for (lane, sum) in sums.iter_mut().enumerate() {
                let weight_bytes = vld1q_s8(
                    weights
                        .as_ptr()
                        .add((group * 8 + lane) * HIDDEN_SIZE + offset),
                );
                *sum = accumulate_dot_neon(*sum, input_bytes, weight_bytes);
            }
        }
        for (lane, sum) in sums.into_iter().enumerate() {
            let index = group * 8 + lane;
            output[index] = biases[index].wrapping_add(vaddvq_s32(sum));
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn fc0_forward_aarch64_dotprod(
    transformed: &[u8; HIDDEN_SIZE],
    weights: &[i8],
    biases: &[i32],
    output: &mut [i32; 32],
) {
    debug_assert_eq!(weights.len(), 32 * HIDDEN_SIZE);
    debug_assert_eq!(biases.len(), 32);
    for group in 0..4 {
        let mut sums = [vdupq_n_s32(0); 8];
        for offset in (0..HIDDEN_SIZE).step_by(16) {
            let input_bytes = vreinterpretq_s8_u8(vld1q_u8(transformed.as_ptr().add(offset)));
            for (lane, sum) in sums.iter_mut().enumerate() {
                let weight_bytes = vld1q_s8(
                    weights
                        .as_ptr()
                        .add((group * 8 + lane) * HIDDEN_SIZE + offset),
                );
                *sum = vdotq_s32(*sum, input_bytes, weight_bytes);
            }
        }
        for (lane, sum) in sums.into_iter().enumerate() {
            let index = group * 8 + lane;
            output[index] = biases[index].wrapping_add(vaddvq_s32(sum));
        }
    }
}

#[cfg(target_arch = "aarch64")]
type Aarch64DotKernel = unsafe fn(&[u8], &[i8]) -> i32;

#[cfg(target_arch = "aarch64")]
fn dot_product_aarch64(input: &[u8], weights: &[i8]) -> i32 {
    static KERNEL: OnceLock<Aarch64DotKernel> = OnceLock::new();
    let kernel = *KERNEL.get_or_init(|| {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            dot_product_aarch64_dotprod
        } else {
            dot_product_aarch64_neon
        }
    });
    // SAFETY: runtime detection guards the DOTPROD implementation, while the
    // baseline implementation uses ASIMD, which is mandatory on AArch64.
    unsafe { kernel(input, weights) }
}

#[cfg(target_arch = "aarch64")]
type Aarch64Fc0Kernel = unsafe fn(&[u8; HIDDEN_SIZE], &[i8], &[i32], &mut [i32; 32]);

#[cfg(target_arch = "aarch64")]
fn fc0_forward_aarch64(
    transformed: &[u8; HIDDEN_SIZE],
    weights: &[i8],
    biases: &[i32],
    output: &mut [i32; 32],
) {
    static KERNEL: OnceLock<Aarch64Fc0Kernel> = OnceLock::new();
    let kernel = *KERNEL.get_or_init(|| {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            fc0_forward_aarch64_dotprod
        } else {
            fc0_forward_aarch64_neon
        }
    });
    // SAFETY: runtime detection guards the DOTPROD implementation, while the
    // baseline implementation uses ASIMD, which is mandatory on AArch64.
    unsafe { kernel(transformed, weights, biases, output) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,bmi1,bmi2,fma,lzcnt,popcnt")]
unsafe fn add_i8_row_x86_v3(accumulator: &mut [i16], row: &[i8]) {
    add_i8_row_simd256(accumulator, row);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,bmi1,bmi2,fma,lzcnt,popcnt")]
unsafe fn sub_i8_row_x86_v3(accumulator: &mut [i16], row: &[i8]) {
    sub_i8_row_simd256(accumulator, row);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2,fma,lzcnt,popcnt")]
unsafe fn add_i8_row_x86_avx512(accumulator: &mut [i16], row: &[i8]) {
    add_i8_row_simd512(accumulator, row);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2,fma,lzcnt,popcnt")]
unsafe fn sub_i8_row_x86_avx512(accumulator: &mut [i16], row: &[i8]) {
    sub_i8_row_simd512(accumulator, row);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2,fma,lzcnt,popcnt")]
unsafe fn transformed_features_x86_avx512(accumulator: &[i16; HIDDEN_SIZE], output: &mut [u8]) {
    transformed_features_simd512(accumulator, output);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2,fma,lzcnt,popcnt")]
unsafe fn dot_product_x86_avx512(input: &[u8], weights: &[i8]) -> i32 {
    dot_product_simd512(input, weights)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,avx2,avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2,fma,lzcnt,popcnt")]
unsafe fn fc0_forward_x86_avx512(
    transformed: &[u8; HIDDEN_SIZE],
    weights: &[i8],
    biases: &[i32],
    output: &mut [i32; 32],
) {
    fc0_forward_simd512(transformed, weights, biases, output);
}

impl EmberV2Backend for ScalarNnueBackend {
    #[inline(always)]
    fn add_i8_row(accumulator: &mut [i16], row: &[i8]) {
        crate::simd::scalar_add_i8_row(accumulator, row);
    }

    #[inline(always)]
    fn sub_i8_row(accumulator: &mut [i16], row: &[i8]) {
        crate::simd::scalar_sub_i8_row(accumulator, row);
    }

    #[inline(always)]
    fn transform(accumulator: &[i16; HIDDEN_SIZE], output: &mut [u8]) {
        transformed_features_scalar(accumulator, output);
    }

    #[inline(always)]
    fn dot(input: &[u8], weights: &[i8]) -> i32 {
        dot_product_scalar(input, weights)
    }

    #[inline(always)]
    fn fc0(
        transformed: &[u8; HIDDEN_SIZE],
        weights: &[i8],
        biases: &[i32],
        output: &mut [i32; 32],
    ) {
        fc0_forward_scalar(transformed, weights, biases, output);
    }
}

macro_rules! impl_portable_ember_v2_backend {
    ($backend:ty, $add_i8:ident, $sub_i8:ident, $transform:ident, $dot:ident, $fc0:ident) => {
        impl EmberV2Backend for $backend {
            #[inline(always)]
            fn add_i8_row(accumulator: &mut [i16], row: &[i8]) {
                $add_i8(accumulator, row);
            }

            #[inline(always)]
            fn sub_i8_row(accumulator: &mut [i16], row: &[i8]) {
                $sub_i8(accumulator, row);
            }

            #[inline(always)]
            fn transform(accumulator: &[i16; HIDDEN_SIZE], output: &mut [u8]) {
                $transform(accumulator, output);
            }

            #[inline(always)]
            fn dot(input: &[u8], weights: &[i8]) -> i32 {
                $dot(input, weights)
            }

            #[inline(always)]
            fn fc0(
                transformed: &[u8; HIDDEN_SIZE],
                weights: &[i8],
                biases: &[i32],
                output: &mut [i32; 32],
            ) {
                $fc0(transformed, weights, biases, output);
            }
        }
    };
}

impl_portable_ember_v2_backend!(
    Simd128NnueBackend,
    add_i8_row_simd128,
    sub_i8_row_simd128,
    transformed_features_simd128,
    dot_product_simd128,
    fc0_forward_simd128
);

impl EmberV2Backend for SimdNnueBackend {
    #[inline(always)]
    fn add_i8_row(accumulator: &mut [i16], row: &[i8]) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            add_i8_row_x86_v3(accumulator, row);
        }
        #[cfg(not(target_arch = "x86_64"))]
        add_i8_row_simd256(accumulator, row);
    }

    #[inline(always)]
    fn sub_i8_row(accumulator: &mut [i16], row: &[i8]) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            sub_i8_row_x86_v3(accumulator, row);
        }
        #[cfg(not(target_arch = "x86_64"))]
        sub_i8_row_simd256(accumulator, row);
    }

    #[inline(always)]
    fn transform(accumulator: &[i16; HIDDEN_SIZE], output: &mut [u8]) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            transformed_features_avx2(accumulator, output);
        }
        #[cfg(target_arch = "aarch64")]
        transformed_features_scalar(accumulator, output);
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        transformed_features_simd256(accumulator, output);
    }

    #[inline(always)]
    fn dot(input: &[u8], weights: &[i8]) -> i32 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            dot_product_avx2(input, weights)
        }
        #[cfg(target_arch = "aarch64")]
        {
            dot_product_aarch64(input, weights)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        dot_product_simd256(input, weights)
    }

    #[inline(always)]
    fn fc0(
        transformed: &[u8; HIDDEN_SIZE],
        weights: &[i8],
        biases: &[i32],
        output: &mut [i32; 32],
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            fc0_forward_avx2(transformed, weights, biases, output);
        }
        #[cfg(target_arch = "aarch64")]
        {
            fc0_forward_aarch64(transformed, weights, biases, output);
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        fc0_forward_simd256(transformed, weights, biases, output);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn apply_row_ops(
        accumulator: &mut [i16; HIDDEN_SIZE],
        psq_ops: &[u32],
        threat_ops: &[u32],
        net: &EmberV2Data,
    ) {
        unsafe { apply_row_ops_x86_v3(accumulator, psq_ops, threat_ops, net) }
    }
}

impl_portable_ember_v2_backend!(
    Simd512NnueBackend,
    add_i8_row_simd512,
    sub_i8_row_simd512,
    transformed_features_simd512,
    dot_product_simd512,
    fc0_forward_simd512
);

#[cfg(target_arch = "x86_64")]
impl EmberV2Backend for Avx512NnueBackend {
    #[inline(always)]
    fn add_i8_row(accumulator: &mut [i16], row: &[i8]) {
        unsafe {
            add_i8_row_x86_avx512(accumulator, row);
        }
    }

    #[inline(always)]
    fn sub_i8_row(accumulator: &mut [i16], row: &[i8]) {
        unsafe {
            sub_i8_row_x86_avx512(accumulator, row);
        }
    }

    #[inline(always)]
    fn transform(accumulator: &[i16; HIDDEN_SIZE], output: &mut [u8]) {
        unsafe {
            transformed_features_x86_avx512(accumulator, output);
        }
    }

    #[inline(always)]
    fn dot(input: &[u8], weights: &[i8]) -> i32 {
        unsafe { dot_product_x86_avx512(input, weights) }
    }

    #[inline(always)]
    fn fc0(
        transformed: &[u8; HIDDEN_SIZE],
        weights: &[i8],
        biases: &[i32],
        output: &mut [i32; 32],
    ) {
        unsafe {
            fc0_forward_x86_avx512(transformed, weights, biases, output);
        }
    }
}

fn forward_stack<B: EmberV2Backend>(stack: &EmberV2Stack, transformed: &[u8; HIDDEN_SIZE]) -> i32 {
    let mut fc0 = [0i32; 32];
    B::fc0(transformed, &stack.fc0_weights, &stack.fc0_bias, &mut fc0);

    let mut activation0 = [0u8; 64];
    for index in 0..32 {
        activation0[index] = squared_clipped_relu(fc0[index], WEIGHT_SCALE_BITS + 1);
        activation0[32 + index] = clipped_relu(fc0[index], WEIGHT_SCALE_BITS + 1);
    }

    let mut fc1 = [0i32; 32];
    for (output, value) in fc1.iter_mut().enumerate() {
        let weights = &stack.fc1_weights[output * 64..(output + 1) * 64];
        *value = stack.fc1_bias[output].wrapping_add(B::dot(&activation0, weights));
    }

    let mut activation1 = [0u8; 64];
    for index in 0..32 {
        activation1[index] = squared_clipped_relu(fc1[index], WEIGHT_SCALE_BITS);
        activation1[32 + index] = clipped_relu(fc1[index], WEIGHT_SCALE_BITS);
    }

    let mut activations = [0u8; 128];
    activations[..64].copy_from_slice(&activation0);
    activations[64..].copy_from_slice(&activation1);
    let output = stack
        .fc2_bias
        .wrapping_add(B::dot(&activations, &stack.fc2_weights));
    output.wrapping_add(fc0[30].wrapping_sub(fc0[31]))
}

fn evaluate_ember_v2_acc_components<B: EmberV2Backend>(
    net: &EmberV2Data,
    accumulator: &EmberV2Accumulator,
    state: &BoardState,
) -> (i32, i32) {
    debug_assert_eq!(net.hidden_size, HIDDEN_SIZE);
    debug_assert_eq!(net.psq_dims, PSQ_DIMS);
    debug_assert_eq!(net.threat_dims, THREAT_DIMS);
    debug_assert_eq!(net.num_stacks, PSQT_BUCKETS);

    let side_to_move = usize::from(!state.w);
    let opponent = 1 - side_to_move;
    let piece_count: u32 = state.bb.iter().map(|bb| bb.count_ones()).sum();
    let bucket = (((piece_count as i32 - 1) / 4).clamp(0, (PSQT_BUCKETS - 1) as i32)) as usize;
    let perspectives = [side_to_move, opponent];
    let mut transformed = [0u8; HIDDEN_SIZE];
    for (output_side, &perspective) in perspectives.iter().enumerate() {
        let base = output_side * HIDDEN_SIZE / 2;
        B::transform(
            &accumulator.accumulation[perspective],
            &mut transformed[base..base + HIDDEN_SIZE / 2],
        );
    }

    let psqt_value = (accumulator.psqt[side_to_move][bucket] - accumulator.psqt[opponent][bucket])
        .wrapping_div(2)
        / OUTPUT_SCALE;
    let forward = forward_stack::<B>(&net.stacks[bucket], &transformed);
    let multiplier = i64::from(600 * OUTPUT_SCALE);
    let denominator = i64::from(HIDDEN_ONE_VAL) * i64::from(1 << WEIGHT_SCALE_BITS) * 2;
    let positional = ((i64::from(forward) * multiplier) / denominator) as i32 / OUTPUT_SCALE;
    (psqt_value, positional)
}

pub(crate) fn evaluate_ember_v2_acc_with_backend<B: EmberV2Backend>(
    net: &EmberV2Data,
    accumulator: &EmberV2Accumulator,
    state: &BoardState,
) -> i32 {
    let (psqt, positional) = evaluate_ember_v2_acc_components::<B>(net, accumulator, state);
    psqt + positional
}

pub fn evaluate_ember_v2(net: &EmberV2Data, state: &BoardState) -> i32 {
    evaluate_ember_v2_with_backend::<ScalarNnueBackend>(net, state)
}

pub(crate) fn evaluate_ember_v2_with_backend<B: EmberV2Backend>(
    net: &EmberV2Data,
    state: &BoardState,
) -> i32 {
    let mut accumulator = EmberV2Accumulator::new();
    accumulator.refresh_with_backend::<B>(net, state);
    evaluate_ember_v2_acc_with_backend::<B>(net, &accumulator, state)
}

#[cfg(test)]
mod tests {
    use super::{
        collect_active_threat_indices, halfka_index, threat_lut, THREAT_DIMS, THREAT_REMOVE_BIT,
    };
    use crate::Engine;

    fn v2_chain_games<B: super::EmberV2Backend>(
        seed: u64,
        games: usize,
        plies: usize,
    ) -> (usize, usize) {
        use super::EmberV2Accumulator;
        use crate::board::{move_ec, move_er, move_promotion, move_sc, move_sr};
        use crate::movegen::{apply_move, generate_moves};
        use rand::rngs::SmallRng;
        use rand::seq::SliceRandom;
        use rand::SeedableRng;

        let net =
            crate::evaluate::current_ember_v2().expect("embedded Ember V2 net must be initialized");
        let mut scratch = super::EmberV2ThreatDiffScratch::new();
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut checked = 0usize;
        let mut mismatches = 0usize;

        for _game in 0..games {
            let mut engine = Engine::new();
            engine.book = None;
            engine.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
            let mut st = engine.st;
            let mut true_acc = EmberV2Accumulator::new();
            true_acc.refresh_with_backend::<B>(&net, &st);

            for ply in 0..plies {
                let moves = generate_moves(&st, st.w, &st.cr, st.ep);
                if moves.is_empty() {
                    break;
                }
                let mv = *moves.choose(&mut rng).unwrap();
                let before = st;
                let mut after = before;
                apply_move(
                    &mut after,
                    move_sr(mv),
                    move_sc(mv),
                    move_er(mv),
                    move_ec(mv),
                    move_promotion(mv),
                );

                let mut incremental = EmberV2Accumulator::new();
                incremental.update_from_parent_with_backend::<B>(
                    &true_acc,
                    &net,
                    &before,
                    &after,
                    &mut scratch,
                );
                let mut refreshed = EmberV2Accumulator::new();
                // Independent full-refresh and dense-inference oracle: using B
                // on both sides would let a shared backend error pass unnoticed.
                refreshed.refresh_with_backend::<super::ScalarNnueBackend>(&net, &after);

                checked += 1;
                let mut incremental_threats = incremental.threat_indices.clone();
                let mut refreshed_threats = refreshed.threat_indices.clone();
                for side in 0..2 {
                    incremental_threats[side].sort_unstable();
                    refreshed_threats[side].sort_unstable();
                }
                if incremental.accumulation != refreshed.accumulation
                    || incremental.psqt != refreshed.psqt
                    || incremental_threats != refreshed_threats
                    || super::evaluate_ember_v2_acc_with_backend::<B>(&net, &incremental, &after)
                        != super::evaluate_ember_v2_acc_with_backend::<super::ScalarNnueBackend>(
                            &net, &refreshed, &after,
                        )
                {
                    mismatches += 1;
                    if mismatches <= 3 {
                        let delta: i64 = incremental.accumulation[0]
                            .iter()
                            .zip(refreshed.accumulation[0].iter())
                            .map(|(a, b)| i64::from(i32::from(*a) - i32::from(*b)).abs())
                            .sum();
                        eprintln!(
                            "v2_chain mismatch after ply {ply} (seed {seed}): |accum0| delta sum = {delta}"
                        );
                    }
                }
                // Keep the actual incremental result as the next parent. Using the
                // refreshed oracle here would only check isolated one-ply updates and
                // could hide drift that appears after several chained moves.
                true_acc = incremental;
                st = after;
            }
        }
        (checked, mismatches)
    }

    fn assert_v2_chain_parity<B: super::EmberV2Backend>(backend: &str) {
        for seed in [1u64, 7, 12345] {
            let (checked, mismatches) = v2_chain_games::<B>(seed, 4, 80);
            assert_eq!(mismatches, 0, "v2 {backend} chain parity seed {seed}");
            assert!(
                checked >= 240,
                "expected a full {backend} game sample, checked {checked}"
            );
        }
    }

    #[test]
    fn v2_chain_parity_random_games() {
        // Checks private accumulator state and backend-specialized inference;
        // a UCI move fixture cannot observe either contract independently.
        crate::evaluate::init_embedded_nnue().expect("embedded NNUE should load");
        #[cfg(target_arch = "aarch64")]
        {
            assert_v2_chain_parity::<crate::nnue::Simd128NnueBackend>("simd128");
            assert_v2_chain_parity::<crate::nnue::SimdNnueBackend>("simd256");
            assert_v2_chain_parity::<crate::nnue::Simd512NnueBackend>("simd512");
        }
        #[cfg(not(target_arch = "aarch64"))]
        assert_v2_chain_parity::<crate::nnue::SimdNnueBackend>("simd256");
    }

    fn assert_v2_material_bucket_parity<B: super::EmberV2Backend>() {
        let net = crate::evaluate::current_ember_v2().expect("embedded V2 network");
        // Four pieces per step exercises every PSQT/dense bucket, including
        // sparse positions that short random games from startpos rarely reach.
        let boards = [
            "4k3/p7/8/8/8/8/P7/4K3",
            "r3k3/pp6/8/8/8/8/PP6/R3K3",
            "r3k2r/ppp5/8/8/8/8/PPP5/R3K2R",
            "r2qk2r/pppp4/8/8/8/8/PPPP4/R2QK2R",
            "r1bqkb1r/pppp4/8/8/8/8/PPPP4/R1BQKB1R",
            "rnbqkbnr/pppp4/8/8/8/8/PPPP4/RNBQKBNR",
            "rnbqkbnr/pppp4/8/8/8/8/PPPPPPPP/RNBQKBNR",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
        ];
        for (bucket, board) in boards.iter().enumerate() {
            for side in ["w", "b"] {
                let mut engine = Engine::new();
                engine.set_fen(&format!("{board} {side} - - 0 1"));
                let state = &engine.st;
                let count: u32 = state.bb.iter().map(|bb| bb.count_ones()).sum();
                assert_eq!((count as usize - 1) / 4, bucket);
                let mut native = super::EmberV2Accumulator::new();
                native.refresh_with_backend::<B>(&net, state);
                let mut scalar = super::EmberV2Accumulator::new();
                scalar.refresh_with_backend::<super::ScalarNnueBackend>(&net, state);
                assert_eq!(native.accumulation, scalar.accumulation);
                assert_eq!(native.psqt, scalar.psqt);
                assert_eq!(
                    super::evaluate_ember_v2_acc_components::<B>(&net, &native, state),
                    super::evaluate_ember_v2_acc_components::<super::ScalarNnueBackend>(
                        &net, &scalar, state,
                    ),
                    "bucket {bucket}, side {side}"
                );
            }
        }
    }

    #[test]
    fn v2_real_network_material_buckets_match_scalar() {
        // Observes private accumulator and PSQT/dense components separately so
        // compensating score errors cannot hide behind one final evaluation.
        crate::evaluate::init_embedded_nnue().expect("embedded NNUE should load");
        assert_v2_material_bucket_parity::<crate::nnue::Simd128NnueBackend>();
        assert_v2_material_bucket_parity::<crate::nnue::Simd512NnueBackend>();
        #[cfg(target_arch = "aarch64")]
        assert_v2_material_bucket_parity::<crate::nnue::SimdNnueBackend>();
        #[cfg(target_arch = "x86_64")]
        {
            if crate::backend::x86_v3_available() {
                assert_v2_material_bucket_parity::<crate::nnue::SimdNnueBackend>();
            }
            if crate::backend::x86_avx512_available() {
                assert_v2_material_bucket_parity::<crate::nnue::Avx512NnueBackend>();
            }
        }
    }

    #[test]
    #[cfg(feature = "search-perf")]
    fn v2_update_strategy_counters_cover_each_complete_update() {
        use crate::search::perf;
        use std::sync::atomic::Ordering;

        // Observes private instrumentation and the empty-threat fallback state;
        // neither is reachable as an assertion through a move fixture.
        crate::evaluate::init_embedded_nnue().expect("embedded NNUE should load");
        let net = crate::evaluate::current_ember_v2().expect("embedded V2 network");
        let counts = || {
            [
                perf::ACC_SLOT_UPDATE_CALLS.load(Ordering::Relaxed),
                perf::ACC_SCAN_UPDATE_CALLS.load(Ordering::Relaxed),
                perf::ACC_REFRESH_UPDATE_CALLS.load(Ordering::Relaxed),
            ]
        };
        let (before, after) = v2_bench_move(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            6,
            4,
            4,
            4,
        );
        let (sparse_before, sparse_after) =
            v2_bench_move("4k3/8/8/8/8/8/P7/4K3 w - - 0 1", 6, 0, 5, 0);
        for (index, (before, after)) in [
            (before, after),
            (sparse_before, sparse_after),
            (before, after),
        ]
        .into_iter()
        .enumerate()
        {
            let mut parent = super::EmberV2Accumulator::new();
            parent.refresh_with_backend::<super::ScalarNnueBackend>(&net, &before);
            if index == 2 {
                parent.threat_indices.iter_mut().for_each(Vec::clear);
            }
            let mut child = super::EmberV2Accumulator::new();
            let mut scratch = super::EmberV2ThreatDiffScratch::new();
            let previous = counts();
            child.update_from_parent_with_backend::<super::ScalarNnueBackend>(
                &parent,
                &net,
                &before,
                &after,
                &mut scratch,
            );
            let current = counts();
            let mut expected = [0; 3];
            expected[index] = 1;
            assert_eq!(
                std::array::from_fn::<_, 3, _>(|i| current[i] - previous[i]),
                expected
            );
            let mut oracle = super::EmberV2Accumulator::new();
            oracle.refresh_with_backend::<super::ScalarNnueBackend>(&net, &after);
            assert_eq!(child.accumulation, oracle.accumulation);
            assert_eq!(child.psqt, oracle.psqt);
        }
    }

    fn v2_bench_move(
        fen: &str,
        sr: usize,
        sc: usize,
        er: usize,
        ec: usize,
    ) -> (crate::board::BoardState, crate::board::BoardState) {
        let mut engine = Engine::new();
        engine.book = None;
        engine.set_fen(fen);
        let before = engine.st;
        assert!(engine.make_move_uci(sr, sc, er, ec, 0));
        (before, engine.st)
    }

    fn v2_microbench_backend<B: super::EmberV2Backend>(
        name: &str,
        net: &super::EmberV2Data,
        states: &[crate::board::BoardState],
        loops: usize,
    ) {
        use std::hint::black_box;
        use std::time::Instant;

        let refresh_rounds = (loops / 100).max(1);
        let update_rounds = (loops / 10).max(1);
        let mut checksum = 0i64;

        let mut refreshed = super::EmberV2Accumulator::new();
        let start = Instant::now();
        for _ in 0..refresh_rounds {
            for state in states {
                refreshed.refresh_with_backend::<B>(black_box(net), black_box(state));
                black_box(&refreshed);
                checksum = checksum.wrapping_add(i64::from(refreshed.accumulation[0][0]));
            }
        }
        let refresh_calls = refresh_rounds * states.len();
        let refresh_ns = start.elapsed().as_nanos() as f64 / refresh_calls as f64;

        let mut prepared = super::EmberV2Accumulator::new();
        prepared.refresh_with_backend::<B>(net, &states[0]);
        let mut copied = super::EmberV2Accumulator::new();
        let start = Instant::now();
        for index in 0..loops {
            copied.accumulation = black_box(prepared.accumulation);
            copied.psqt = black_box(prepared.psqt);
            checksum = checksum.wrapping_add(i64::from(copied.accumulation[index & 1][0]));
            black_box(&copied);
        }
        let copy_ns = start.elapsed().as_nanos() as f64 / loops as f64;

        let mut transformed = [0u8; super::HIDDEN_SIZE];
        let start = Instant::now();
        for _ in 0..loops {
            B::transform(
                black_box(&prepared.accumulation[0]),
                &mut transformed[..512],
            );
            B::transform(
                black_box(&prepared.accumulation[1]),
                &mut transformed[512..],
            );
            checksum = checksum.wrapping_add(i64::from(transformed[black_box(0)]));
            black_box(&mut transformed);
        }
        let transform_ns = start.elapsed().as_nanos() as f64 / loops as f64;

        let stack = &net.stacks[0];
        let mut fc0 = [0i32; 32];
        let start = Instant::now();
        for index in 0..loops {
            B::fc0(
                black_box(&transformed),
                black_box(&stack.fc0_weights),
                black_box(&stack.fc0_bias),
                &mut fc0,
            );
            checksum = checksum.wrapping_add(i64::from(fc0[index & 31]));
            black_box(&mut fc0);
        }
        let fc0_ns = start.elapsed().as_nanos() as f64 / loops as f64;

        let start = Instant::now();
        for _ in 0..loops {
            checksum = checksum.wrapping_add(i64::from(B::dot(
                black_box(&transformed[..64]),
                black_box(&stack.fc1_weights[..64]),
            )));
        }
        let dot64_ns = start.elapsed().as_nanos() as f64 / loops as f64;

        let start = Instant::now();
        for _ in 0..loops {
            checksum = checksum.wrapping_add(i64::from(B::dot(
                black_box(&transformed[..128]),
                black_box(&stack.fc2_weights),
            )));
        }
        let dot128_ns = start.elapsed().as_nanos() as f64 / loops as f64;

        let start = Instant::now();
        for _ in 0..loops {
            checksum =
                checksum.wrapping_add(i64::from(super::evaluate_ember_v2_acc_with_backend::<B>(
                    black_box(net),
                    black_box(&prepared),
                    black_box(&states[0]),
                )));
        }
        let eval_ns = start.elapsed().as_nanos() as f64 / loops as f64;

        let (ordinary_before, ordinary_after) = v2_bench_move(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            6,
            4,
            4,
            4,
        );
        let (king_before, king_after) =
            v2_bench_move("4k3/pppppppp/8/8/8/8/PPPPPPPP/3K4 w - - 0 1", 7, 3, 7, 4);
        let (sparse_before, sparse_after) =
            v2_bench_move("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", 6, 4, 5, 4);

        let bench_update = |before: &crate::board::BoardState,
                            after: &crate::board::BoardState|
         -> (f64, i64) {
            let mut parent = super::EmberV2Accumulator::new();
            parent.refresh_with_backend::<B>(net, before);
            let mut child = super::EmberV2Accumulator::new();
            let mut scratch = super::EmberV2ThreatDiffScratch::new();
            let mut local_checksum = 0i64;
            let start = Instant::now();
            for _ in 0..update_rounds {
                child.update_from_parent_with_backend::<B>(
                    black_box(&parent),
                    black_box(net),
                    black_box(before),
                    black_box(after),
                    &mut scratch,
                );
                local_checksum = local_checksum.wrapping_add(i64::from(child.accumulation[0][0]));
                black_box(&mut child);
            }
            (
                start.elapsed().as_nanos() as f64 / update_rounds as f64,
                local_checksum,
            )
        };
        let (ordinary_update_ns, ordinary_checksum) =
            bench_update(&ordinary_before, &ordinary_after);
        let (king_update_ns, king_checksum) = bench_update(&king_before, &king_after);
        let (sparse_update_ns, sparse_checksum) = bench_update(&sparse_before, &sparse_after);
        checksum = checksum
            .wrapping_add(ordinary_checksum)
            .wrapping_add(king_checksum)
            .wrapping_add(sparse_checksum);

        eprintln!(
            "v2_microbench backend={name} loops={loops} refresh_calls={refresh_calls} \
             refresh_ns={refresh_ns:.2} copy_ns={copy_ns:.2} transform_ns={transform_ns:.2} \
             fc0_ns={fc0_ns:.2} dot64_ns={dot64_ns:.2} dot128_ns={dot128_ns:.2} \
             eval_ns={eval_ns:.2} update_ns={ordinary_update_ns:.2} \
             king_update_ns={king_update_ns:.2} sparse_update_ns={sparse_update_ns:.2} \
             checksum={checksum}"
        );
    }

    #[cfg(target_arch = "aarch64")]
    fn v2_microbench_aarch64_dense(
        net: &super::EmberV2Data,
        state: &crate::board::BoardState,
        loops: usize,
    ) {
        use std::hint::black_box;
        use std::time::Instant;

        let mut accumulator = super::EmberV2Accumulator::new();
        accumulator.refresh_with_backend::<crate::nnue::ScalarNnueBackend>(net, state);
        let mut transformed = [0u8; super::HIDDEN_SIZE];
        super::transformed_features_scalar(&accumulator.accumulation[0], &mut transformed[..512]);
        super::transformed_features_scalar(&accumulator.accumulation[1], &mut transformed[512..]);
        let stack = &net.stacks[0];

        let bench =
            |name: &str, dot: super::Aarch64DotKernel, fc0_kernel: super::Aarch64Fc0Kernel| {
                let mut checksum = 0i64;
                let start = Instant::now();
                for _ in 0..loops {
                    checksum = checksum.wrapping_add(i64::from(unsafe {
                        dot(
                            black_box(&transformed[..64]),
                            black_box(&stack.fc1_weights[..64]),
                        )
                    }));
                }
                let dot64_ns = start.elapsed().as_nanos() as f64 / loops as f64;

                let start = Instant::now();
                for _ in 0..loops {
                    checksum = checksum.wrapping_add(i64::from(unsafe {
                        dot(
                            black_box(&transformed[..128]),
                            black_box(&stack.fc2_weights),
                        )
                    }));
                }
                let dot128_ns = start.elapsed().as_nanos() as f64 / loops as f64;

                let mut fc0 = [0i32; 32];
                let start = Instant::now();
                for index in 0..loops {
                    unsafe {
                        fc0_kernel(
                            black_box(&transformed),
                            black_box(&stack.fc0_weights),
                            black_box(&stack.fc0_bias),
                            &mut fc0,
                        );
                    }
                    checksum = checksum.wrapping_add(i64::from(fc0[index & 31]));
                    black_box(&mut fc0);
                }
                let fc0_ns = start.elapsed().as_nanos() as f64 / loops as f64;

                eprintln!(
                    "v2_aarch64_dense_microbench kernel={name} loops={loops} \
                 fc0_ns={fc0_ns:.2} dot64_ns={dot64_ns:.2} dot128_ns={dot128_ns:.2} \
                 checksum={checksum}"
                );
            };

        bench(
            "neon",
            super::dot_product_aarch64_neon,
            super::fc0_forward_aarch64_neon,
        );
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            bench(
                "dotprod",
                super::dot_product_aarch64_dotprod,
                super::fc0_forward_aarch64_dotprod,
            );
        }
    }

    #[test]
    #[ignore = "release-only Ember V2 kernel and accumulator microbenchmark"]
    fn ember_v2_kernel_microbench() {
        // This exercises private kernel and accumulator phases that a public UCI
        // benchmark cannot isolate. Run it serially in release mode and preserve
        // the emitted line with the exact revision and machine metadata.
        crate::evaluate::init_embedded_nnue().expect("embedded Ember V2 net must load");
        let net = crate::evaluate::current_ember_v2().expect("embedded Ember V2 net must exist");
        let states = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/2P5/1p2P3/2N2N2/PP1PBPPP/R2QK2R w KQkq - 0 1",
            "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP3PPP/RNBQ1RK1 w - - 0 8",
            "2r2rk1/1b2bppp/p3pn2/1p1p4/3P4/1BN1PN2/PP3PPP/2R2RK1 w - - 0 14",
            "8/2p2pk1/1p4p1/p2Pp3/P1P1P1P1/1P3K2/8/8 w - - 0 40",
            "8/5pk1/6p1/3N4/3P4/5P2/6PK/8 w - - 0 45",
        ]
        .map(|fen| {
            let mut engine = Engine::new();
            engine.book = None;
            engine.set_fen(fen);
            engine.st
        });
        let loops = std::env::var("EMBER_V2_BENCH_LOOPS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(10_000usize)
            .max(1);

        v2_microbench_backend::<crate::nnue::ScalarNnueBackend>("scalar", &net, &states, loops);
        v2_microbench_backend::<crate::nnue::Simd128NnueBackend>("simd128", &net, &states, loops);
        #[cfg(target_arch = "aarch64")]
        {
            v2_microbench_backend::<crate::nnue::SimdNnueBackend>("simd256", &net, &states, loops);
            v2_microbench_aarch64_dense(&net, &states[0], loops);
        }
        v2_microbench_backend::<crate::nnue::Simd512NnueBackend>("simd512", &net, &states, loops);
        #[cfg(target_arch = "x86_64")]
        {
            if crate::backend::x86_v3_available() {
                v2_microbench_backend::<crate::nnue::SimdNnueBackend>(
                    "x86-v3", &net, &states, loops,
                );
            }
            if crate::backend::x86_avx512_available() {
                v2_microbench_backend::<crate::nnue::Avx512NnueBackend>(
                    "x86-avx512",
                    &net,
                    &states,
                    loops,
                );
            }
        }
    }

    fn synthetic_net(states: &[crate::board::BoardState]) -> super::EmberV2Data {
        let mut max_index = 0;
        for state in states {
            for perspective in 0..2u32 {
                let king_square = super::find_king(state, perspective);
                for piece in 0..12u32 {
                    let mut pieces = state.bb[piece as usize];
                    while pieces != 0 {
                        let square = pieces.trailing_zeros();
                        pieces &= pieces - 1;
                        max_index = max_index.max(super::halfka_index(
                            perspective,
                            square,
                            piece,
                            king_square,
                        ));
                    }
                }
                let mut threats = Vec::new();
                super::collect_active_threat_indices(state, perspective, &mut threats);
                assert!(
                    threats.is_empty(),
                    "synthetic position must have no threats"
                );
            }
        }

        let mut psq_weights = vec![0i16; (max_index + 1) * super::HIDDEN_SIZE];
        for (index, value) in psq_weights.iter_mut().enumerate() {
            *value = ((index * 17 + 5) % 31) as i16 - 15;
        }
        let mut psqt = vec![0i32; (max_index + 1) * super::PSQT_BUCKETS];
        for (index, value) in psqt.iter_mut().enumerate() {
            *value = (index as i32 * 97).wrapping_sub(4_001);
        }
        let mut ft_bias = vec![0i16; super::HIDDEN_SIZE];
        for (index, value) in ft_bias.iter_mut().enumerate() {
            *value = ((index * 23 + 3) % 257) as i16 - 1;
        }

        let stacks = (0..super::PSQT_BUCKETS)
            .map(|bucket| {
                let mut fc0_weights = vec![0i8; 32 * super::HIDDEN_SIZE];
                for (index, weight) in fc0_weights.iter_mut().enumerate() {
                    *weight = ((index * 29 + bucket * 11 + 7) % 256) as u8 as i8;
                }
                let mut fc1_weights = vec![0i8; 32 * 64];
                for (index, weight) in fc1_weights.iter_mut().enumerate() {
                    *weight = ((index * 31 + bucket * 13 + 9) % 256) as u8 as i8;
                }
                let mut fc2_weights = vec![0i8; 128];
                for (index, weight) in fc2_weights.iter_mut().enumerate() {
                    *weight = ((index * 37 + bucket * 17 + 1) % 256) as u8 as i8;
                }
                super::EmberV2Stack {
                    fc0_bias: (0..32)
                        .map(|index| index * 10_007 - bucket as i32 * 503)
                        .collect(),
                    fc0_weights,
                    fc1_bias: (0..32)
                        .map(|index| index * 2_003 + bucket as i32 * 101)
                        .collect(),
                    fc1_weights,
                    fc2_bias: bucket as i32 * 997 - 2_011,
                    fc2_weights,
                }
            })
            .collect();

        super::EmberV2Data {
            hidden_size: super::HIDDEN_SIZE,
            psq_dims: super::PSQ_DIMS,
            threat_dims: super::THREAT_DIMS,
            num_stacks: super::PSQT_BUCKETS,
            ft_bias,
            threat_weights: Vec::new(),
            threat_psqt: Vec::new(),
            psq_weights,
            psqt,
            stacks,
            overview: "synthetic backend parity net".into(),
        }
    }

    fn assert_accumulator_backend_matches_scalar<B: super::EmberV2Backend>(
        net: &super::EmberV2Data,
        before: &crate::board::BoardState,
        after: &crate::board::BoardState,
    ) {
        let mut scalar_before = super::EmberV2Accumulator::new();
        scalar_before.refresh_with_backend::<crate::nnue::ScalarNnueBackend>(net, before);
        let expected_before = super::evaluate_ember_v2_acc_with_backend::<
            crate::nnue::ScalarNnueBackend,
        >(net, &scalar_before, before);

        let mut backend_before = super::EmberV2Accumulator::new();
        backend_before.refresh_with_backend::<B>(net, before);
        assert_eq!(backend_before.accumulation, scalar_before.accumulation);
        assert_eq!(backend_before.psqt, scalar_before.psqt);
        assert_eq!(
            super::evaluate_ember_v2_acc_with_backend::<B>(net, &backend_before, before),
            expected_before
        );

        let mut incremental = super::EmberV2Accumulator::new();
        let mut scratch = super::EmberV2ThreatDiffScratch::new();
        incremental.update_from_parent_with_backend::<B>(
            &backend_before,
            net,
            before,
            after,
            &mut scratch,
        );
        let mut refreshed = super::EmberV2Accumulator::new();
        refreshed.refresh_with_backend::<B>(net, after);
        assert_eq!(incremental.accumulation, refreshed.accumulation);
        assert_eq!(incremental.psqt, refreshed.psqt);
        let mut incremental_sorted = incremental.threat_indices.clone();
        let mut refreshed_sorted = refreshed.threat_indices.clone();
        for side in 0..2 {
            incremental_sorted[side].sort_unstable();
            refreshed_sorted[side].sort_unstable();
        }
        assert_eq!(incremental_sorted, refreshed_sorted);
    }

    fn synthetic_row_net(psq_rows: usize, threat_rows: usize) -> super::EmberV2Data {
        super::EmberV2Data {
            hidden_size: super::HIDDEN_SIZE,
            psq_dims: super::PSQ_DIMS,
            threat_dims: super::THREAT_DIMS,
            num_stacks: super::PSQT_BUCKETS,
            ft_bias: vec![0i16; super::HIDDEN_SIZE],
            threat_weights: (0..threat_rows * super::HIDDEN_SIZE)
                .map(|index| ((index * 43 + 7) % 256) as u8 as i8)
                .collect(),
            threat_psqt: (0..threat_rows * super::PSQT_BUCKETS)
                .map(|index| (index as i32 * 71).wrapping_sub(1_003))
                .collect(),
            psq_weights: (0..psq_rows * super::HIDDEN_SIZE)
                .map(|index| ((index * 7_919) % 4_001) as i16 - 2_000)
                .collect(),
            psqt: (0..psq_rows * super::PSQT_BUCKETS)
                .map(|index| (index as i32 * 97).wrapping_sub(101))
                .collect(),
            stacks: Vec::new(),
            overview: "synthetic row-op parity net".into(),
        }
    }

    #[test]
    fn blocked_row_ops_match_the_row_fold_reference() {
        let net = synthetic_row_net(8, 5);
        let mut base = [0i16; super::HIDDEN_SIZE];
        for (index, value) in base.iter_mut().enumerate() {
            *value = ((index as i32 * 7_919) % 997 - 498) as i16;
        }
        base[..6].copy_from_slice(&[i16::MIN, i16::MAX, 0, -1, 1, 255]);

        let psq_ops = [
            0u32,
            3,
            5 | super::PSQ_REMOVE_BIT,
            7,
            2 | super::PSQ_REMOVE_BIT,
        ];
        let threat_ops = [
            1u32,
            4,
            4,
            2 | super::THREAT_REMOVE_BIT,
            super::THREAT_REMOVE_BIT,
        ];

        let mut expected = base;
        for &op in psq_ops.iter() {
            let index = (op & !super::PSQ_REMOVE_BIT) as usize;
            let row =
                &net.psq_weights[index * super::HIDDEN_SIZE..(index + 1) * super::HIDDEN_SIZE];
            for (value, weight) in expected.iter_mut().zip(row.iter()) {
                *value = if op & super::PSQ_REMOVE_BIT != 0 {
                    value.wrapping_sub(*weight)
                } else {
                    value.wrapping_add(*weight)
                };
            }
        }
        for &op in threat_ops.iter() {
            let index = (op & !THREAT_REMOVE_BIT) as usize;
            let row =
                &net.threat_weights[index * super::HIDDEN_SIZE..(index + 1) * super::HIDDEN_SIZE];
            for (value, weight) in expected.iter_mut().zip(row.iter()) {
                *value = if op & THREAT_REMOVE_BIT != 0 {
                    value.wrapping_sub(i16::from(*weight))
                } else {
                    value.wrapping_add(i16::from(*weight))
                };
            }
        }

        let mut blocked = base;
        <crate::nnue::SimdNnueBackend as super::EmberV2Backend>::apply_row_ops(
            &mut blocked,
            &psq_ops,
            &threat_ops,
            &net,
        );
        assert_eq!(blocked, expected);
    }

    #[test]
    fn row_op_marker_bits_leave_threat_indices_intact() {
        let mut covers_wide_index = false;
        for index in [0usize, 1, 32_767, 32_768, THREAT_DIMS - 1] {
            let add = index as u32;
            let remove = index as u32 | THREAT_REMOVE_BIT;
            assert_eq!(add & !THREAT_REMOVE_BIT, index as u32);
            assert_eq!(remove & !THREAT_REMOVE_BIT, index as u32);
            assert_ne!(remove & THREAT_REMOVE_BIT, 0);
            covers_wide_index |= index >= 32_768;
        }
        assert!(covers_wide_index);
    }

    #[test]
    fn halfka_indices_match_v2_square_conventions() {
        // These indices exercise Ember's A8=0 board against the v2 network's
        // A1=0 feature space. A public move fixture cannot observe this private row
        // selection contract.
        let white_king_e1 = 60;
        assert_eq!(halfka_index(0, 52, 0, white_king_e1), 21_836);
        assert_eq!(halfka_index(0, 12, 6, white_king_e1), 21_940);
        assert_eq!(halfka_index(0, white_king_e1, 5, white_king_e1), 22_468);

        let black_king_e8 = 4;
        assert_eq!(halfka_index(1, black_king_e8, 11, black_king_e8), 22_468);
    }

    #[test]
    fn full_threat_lut_has_v2_dimension() {
        let lut = threat_lut();
        assert_eq!(lut.index_lut2.len(), 12 * 64 * 64);
        assert_eq!(THREAT_DIMS, 60_720);
    }

    #[test]
    fn blocked_pawn_push_is_an_active_threat() {
        let mut engine = Engine::new();
        engine.set_fen("7k/8/8/8/8/4p3/4P3/2K5 w - - 0 1");
        let mut indices = Vec::new();
        collect_active_threat_indices(&engine.st, 0, &mut indices);
        assert_eq!(indices.len(), 1);
    }

    fn assert_backend_kernels_match_scalar<B: super::EmberV2Backend>() {
        let mut accumulator = [0i16; super::HIDDEN_SIZE];
        for (index, value) in accumulator.iter_mut().enumerate() {
            *value = ((index as i32 * 7919) % 997 - 498) as i16;
        }
        accumulator[..6].copy_from_slice(&[0, 255, 256, -1, i16::MIN, i16::MAX]);

        let mut expected_features = [0u8; super::HIDDEN_SIZE / 2];
        super::transformed_features_scalar(&accumulator, &mut expected_features);
        let mut actual_features = [0u8; super::HIDDEN_SIZE / 2];
        B::transform(&accumulator, &mut actual_features);
        assert_eq!(actual_features, expected_features);

        let mut input = [0u8; super::HIDDEN_SIZE];
        let mut weights = [0i8; super::HIDDEN_SIZE];
        for (index, value) in input.iter_mut().enumerate() {
            *value = ((index * 37 + 11) % 128) as u8;
        }
        for (index, weight) in weights.iter_mut().enumerate() {
            *weight = ((index * 53 + 19) % 256) as u8 as i8;
        }
        input[..4].fill(127);
        weights[..4].copy_from_slice(&[127, 127, -128, -128]);
        for width in [64, 128, super::HIDDEN_SIZE] {
            assert_eq!(
                B::dot(&input[..width], &weights[..width]),
                super::dot_product_scalar(&input[..width], &weights[..width]),
                "dot-product mismatch at width {width}"
            );
        }

        let mut fc0_weights = vec![0i8; 32 * super::HIDDEN_SIZE];
        for (index, weight) in fc0_weights.iter_mut().enumerate() {
            *weight = ((index * 29 + index / super::HIDDEN_SIZE * 17 + 7) % 256) as u8 as i8;
        }
        let mut biases = [0i32; 32];
        for (index, bias) in biases.iter_mut().enumerate() {
            *bias = match index {
                0 => i32::MAX,
                1 => i32::MIN,
                _ => (index as i32 * 104_729).wrapping_sub(700_001),
            };
        }
        let mut expected_fc0 = [0i32; 32];
        super::fc0_forward_scalar(&input, &fc0_weights, &biases, &mut expected_fc0);
        let mut actual_fc0 = [0i32; 32];
        B::fc0(&input, &fc0_weights, &biases, &mut actual_fc0);
        assert_eq!(actual_fc0, expected_fc0);

        let mut row = [0i8; super::HIDDEN_SIZE];
        for (index, value) in row.iter_mut().enumerate() {
            *value = ((index * 43 + 23) % 256) as u8 as i8;
        }
        let mut row_accumulator = [0i16; super::HIDDEN_SIZE];
        for (index, value) in row_accumulator.iter_mut().enumerate() {
            *value = (index as i16 % 401) - 200;
        }
        let mut expected_accumulator = row_accumulator;
        crate::simd::scalar_add_i8_row(&mut expected_accumulator, &row);
        let mut actual_accumulator = row_accumulator;
        B::add_i8_row(&mut actual_accumulator, &row);
        assert_eq!(actual_accumulator, expected_accumulator);
        B::sub_i8_row(&mut actual_accumulator, &row);
        assert_eq!(actual_accumulator, row_accumulator);
    }

    #[test]
    fn portable_ember_v2_backends_match_scalar_kernels() {
        assert_backend_kernels_match_scalar::<crate::nnue::Simd128NnueBackend>();
        assert_backend_kernels_match_scalar::<crate::nnue::Simd512NnueBackend>();
        #[cfg(target_arch = "aarch64")]
        assert_backend_kernels_match_scalar::<crate::nnue::SimdNnueBackend>();
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn aarch64_native_dense_kernels_match_scalar() {
        let mut input = [0u8; super::HIDDEN_SIZE];
        let mut weights = [0i8; super::HIDDEN_SIZE];
        for (index, value) in input.iter_mut().enumerate() {
            *value = ((index * 37 + 11) % 128) as u8;
        }
        for (index, weight) in weights.iter_mut().enumerate() {
            *weight = ((index * 53 + 19) % 256) as u8 as i8;
        }
        input[..4].fill(127);
        weights[..4].copy_from_slice(&[127, 127, -128, -128]);
        for width in [64, 128, super::HIDDEN_SIZE] {
            let expected = super::dot_product_scalar(&input[..width], &weights[..width]);
            assert_eq!(
                unsafe { super::dot_product_aarch64_neon(&input[..width], &weights[..width]) },
                expected,
                "baseline NEON dot-product mismatch at width {width}"
            );
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                assert_eq!(
                    unsafe {
                        super::dot_product_aarch64_dotprod(&input[..width], &weights[..width])
                    },
                    expected,
                    "DOTPROD dot-product mismatch at width {width}"
                );
            }
        }

        let mut fc0_weights = vec![0i8; 32 * super::HIDDEN_SIZE];
        for (index, weight) in fc0_weights.iter_mut().enumerate() {
            *weight = ((index * 29 + index / super::HIDDEN_SIZE * 17 + 7) % 256) as u8 as i8;
        }
        let biases: [i32; 32] = std::array::from_fn(|index| match index {
            0 => i32::MAX,
            1 => i32::MIN,
            _ => (index as i32 * 104_729).wrapping_sub(700_001),
        });
        let mut expected = [0i32; 32];
        super::fc0_forward_scalar(&input, &fc0_weights, &biases, &mut expected);
        let mut actual = [0i32; 32];
        unsafe {
            super::fc0_forward_aarch64_neon(&input, &fc0_weights, &biases, &mut actual);
        }
        assert_eq!(actual, expected, "baseline NEON FC0 mismatch");
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            actual.fill(0);
            unsafe {
                super::fc0_forward_aarch64_dotprod(&input, &fc0_weights, &biases, &mut actual);
            }
            assert_eq!(actual, expected, "DOTPROD FC0 mismatch");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_ember_v2_backends_match_scalar_kernels() {
        if crate::backend::x86_v3_available() {
            assert_backend_kernels_match_scalar::<crate::nnue::SimdNnueBackend>();
        }
        if crate::backend::x86_avx512_available() {
            assert_backend_kernels_match_scalar::<crate::nnue::Avx512NnueBackend>();
        }
    }

    #[test]
    fn ember_v2_backends_match_full_refresh_and_incremental_scores() {
        let mut engine = Engine::new();
        engine.set_fen("K7/8/8/8/8/8/8/k7 w - - 0 1");
        let before = engine.st;
        assert!(engine.make_move_uci(0, 0, 0, 1, 0));
        let after = engine.st;
        let net = synthetic_net(&[before, after]);

        assert_accumulator_backend_matches_scalar::<crate::nnue::ScalarNnueBackend>(
            &net, &before, &after,
        );
        assert_accumulator_backend_matches_scalar::<crate::nnue::Simd128NnueBackend>(
            &net, &before, &after,
        );
        assert_accumulator_backend_matches_scalar::<crate::nnue::Simd512NnueBackend>(
            &net, &before, &after,
        );
        #[cfg(target_arch = "aarch64")]
        assert_accumulator_backend_matches_scalar::<crate::nnue::SimdNnueBackend>(
            &net, &before, &after,
        );
        #[cfg(target_arch = "x86_64")]
        {
            if crate::backend::x86_v3_available() {
                assert_accumulator_backend_matches_scalar::<crate::nnue::SimdNnueBackend>(
                    &net, &before, &after,
                );
            }
            if crate::backend::x86_avx512_available() {
                assert_accumulator_backend_matches_scalar::<crate::nnue::Avx512NnueBackend>(
                    &net, &before, &after,
                );
            }
        }
    }

    #[test]
    fn transformed_features_simd_matches_scalar() {
        let mut acc = [0i16; super::HIDDEN_SIZE];
        for (i, v) in acc.iter_mut().enumerate() {
            let x = i as i32;
            *v = ((x * 7919) % 97 - 48) as i16;
        }
        acc[0] = 0;
        acc[1] = 255;
        acc[2] = 256;
        acc[3] = -1;
        acc[4] = i16::MIN;
        acc[5] = i16::MAX;
        acc[super::HIDDEN_SIZE / 2] = 127;
        acc[super::HIDDEN_SIZE / 2 + 1] = -32768;

        let mut expected = [0u8; super::HIDDEN_SIZE / 2];
        for (index, slot) in expected.iter_mut().enumerate() {
            *slot = super::transformed_feature(&acc, index);
        }

        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: gated on runtime AVX2 detection above.
            let mut actual = [0u8; super::HIDDEN_SIZE / 2];
            unsafe { super::transformed_features_avx2(&acc, &mut actual) };
            assert_eq!(actual, expected);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fused_avx2_dot_products_match_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }

        // This directly checks the private quantized arithmetic introduced by
        // the fused AVX2 path; a public move fixture cannot isolate it.
        fn scalar_dot(input: &[u8], weights: &[i8]) -> i32 {
            input
                .iter()
                .zip(weights)
                .fold(0i32, |sum, (&input, &weight)| {
                    sum.wrapping_add(i32::from(input) * i32::from(weight))
                })
        }

        let mut input = [0u8; super::HIDDEN_SIZE];
        for (index, value) in input.iter_mut().enumerate() {
            *value = ((index * 37 + 11) % 128) as u8;
        }
        input[..4].fill(127);

        let mut dot_weights = [0i8; super::HIDDEN_SIZE];
        for (index, weight) in dot_weights.iter_mut().enumerate() {
            *weight = ((index * 53 + 19) % 256) as u8 as i8;
        }
        dot_weights[0] = 127;
        dot_weights[1] = 127;
        dot_weights[2] = -128;
        dot_weights[3] = -128;

        for width in [64, 128, super::HIDDEN_SIZE] {
            let expected = scalar_dot(&input[..width], &dot_weights[..width]);
            // SAFETY: runtime detection above guarantees AVX2 support, and all
            // tested widths are multiples of 32.
            let actual = unsafe { super::dot_product_avx2(&input[..width], &dot_weights[..width]) };
            assert_eq!(actual, expected, "dot-product mismatch at width {width}");
        }

        let mut fc0_weights = vec![0i8; 32 * super::HIDDEN_SIZE];
        for (index, weight) in fc0_weights.iter_mut().enumerate() {
            *weight = ((index * 29 + index / super::HIDDEN_SIZE * 17 + 7) % 256) as u8 as i8;
        }
        fc0_weights[..4].copy_from_slice(&[127, 127, -128, -128]);

        let mut biases = [0i32; 32];
        for (index, bias) in biases.iter_mut().enumerate() {
            *bias = match index {
                0 => i32::MAX,
                1 => i32::MIN,
                _ => (index as i32 * 104_729).wrapping_sub(700_001),
            };
        }

        let mut expected = [0i32; 32];
        for (output, value) in expected.iter_mut().enumerate() {
            let weights =
                &fc0_weights[output * super::HIDDEN_SIZE..(output + 1) * super::HIDDEN_SIZE];
            *value = biases[output].wrapping_add(scalar_dot(&input, weights));
        }

        let mut actual = [0i32; 32];
        // SAFETY: runtime detection above guarantees AVX2 support and the
        // buffers have the exact fixed sizes required by the fused kernel.
        unsafe { super::fc0_forward_avx2(&input, &fc0_weights, &biases, &mut actual) };
        assert_eq!(actual, expected);
    }
}
