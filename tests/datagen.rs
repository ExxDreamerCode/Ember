use ember_chess::board::{
    board_to_fen, move_ec, move_er, move_promotion, move_sc, move_sr, move_to_uci, BoardState,
};
use ember_chess::chainpack::{
    build_chain_entries, scan_chunk, unpack_chain, ChainEntryBytes, ChainLink, ChainPos, STEM_SIZE,
};
use ember_chess::engine::Engine;
use ember_chess::movegen::{apply_move, generate_moves};

const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

fn start_board() -> BoardState {
    let mut engine = Engine::try_new().expect("failed to create engine");
    engine.set_fen(START_FEN);
    engine.st
}

fn uci_move(st: &BoardState, uci: &str) -> u16 {
    let moves = generate_moves(st, st.w, &st.cr, st.ep);
    moves
        .into_iter()
        .find(|&m| move_to_uci(st, m) == uci)
        .expect("UCI move not found among legal moves")
}

fn play_links(start: &BoardState, moves: &[&str]) -> (BoardState, Vec<ChainLink>) {
    let mut st = *start;
    let mut links = Vec::new();
    for (ply_idx, uci) in moves.iter().enumerate() {
        let ply = ply_idx as u16;
        let mv = uci_move(&st, uci);
        let score = 100i16.wrapping_add(ply as i16 * 10);
        links.push(ChainLink {
            score,
            bestmove: uci.to_string(),
            ply,
            result: if ply.is_multiple_of(2) { 1 } else { -1 },
        });
        apply_move(
            &mut st,
            move_sr(mv),
            move_sc(mv),
            move_er(mv),
            move_ec(mv),
            move_promotion(mv),
        );
    }
    (st, links)
}

fn chainpack_payload(entries: &[ChainEntryBytes]) -> Vec<u8> {
    let mut payload = Vec::new();
    for entry in entries {
        payload.extend_from_slice(&entry.stem);
        payload.extend_from_slice(&entry.num_plies.to_be_bytes());
        payload.extend_from_slice(&entry.movetext);
    }
    payload
}

#[test]
fn test_builtin_chain_pack_roundtrip() {
    let start = start_board();
    let (_end, links) = play_links(&start, &["e2e4", "e7e5", "g1f3", "b8c6"]);
    assert_eq!(links.len(), 4);

    let entries = build_chain_entries(&start, &links).expect("chain built");
    assert!(!entries.is_empty());

    let payload = chainpack_payload(&entries);

    let (entries_count, consumed) = scan_chunk(&payload).expect("scan chunk");
    assert_eq!(entries_count, 4);
    assert_eq!(consumed, payload.len());

    let mut stem = [0u8; STEM_SIZE];
    stem.copy_from_slice(&payload[..STEM_SIZE]);
    let num_plies = u16::from_be_bytes([payload[STEM_SIZE], payload[STEM_SIZE + 1]]);
    let unpacked = unpack_chain(&stem, num_plies, &payload[STEM_SIZE + 2..]).expect("unpack chain");
    assert_eq!(unpacked.len(), 4);

    let expected = [(0, 100, 1), (1, 110, -1), (2, 120, 1), (3, 130, -1)];
    for (i, &(ply, score, result)) in expected.iter().enumerate() {
        assert_eq!(unpacked[i].ply, ply, "position {i} ply");
        assert_eq!(unpacked[i].score, score, "position {i} score");
        assert_eq!(unpacked[i].result, result, "position {i} result");
        assert!(!unpacked[i].mv.is_null, "position {i} move not null");
        assert_ne!(
            unpacked[i].mv.from, unpacked[i].mv.to,
            "position {i} move not empty"
        );
    }

    let unpacked_stem = unpack_chain(&stem, 0, &[]).expect("ステム");
    assert_eq!(unpacked_stem.len(), 1);
    assert_eq!(
        board_to_fen(&ember_pos_to_board(&unpacked_stem[0].pos)),
        board_to_fen(&start)
    );
}

fn ember_pos_to_board(pos: &ChainPos) -> BoardState {
    let mut st = BoardState::empty();
    st.w = pos.white_stm;
    st.ep = pos.ep;
    st.cr = pos.castling;
    st.halfmove_clock = pos.rule50 as u8;
    for (pi, bb) in pos.bb.iter().enumerate() {
        st.bb[pi] = bb.swap_bytes();
    }
    st.refresh_mailbox();
    st
}

#[test]
fn test_empty_links_produce_no_entries() {
    let start = start_board();
    assert!(build_chain_entries(&start, &[]).is_none());
}

#[test]
fn test_single_move_chain_has_one_entry() {
    let start = start_board();
    let (_end, links) = play_links(&start, &["e2e4"]);
    let entries = build_chain_entries(&start, &links).expect("one chain");
    assert_eq!(entries.len(), 1);
    let payload = chainpack_payload(&entries);
    let (count, consumed) = scan_chunk(&payload).expect("scan");
    assert_eq!(count, 1);
    assert_eq!(consumed, payload.len());
}
