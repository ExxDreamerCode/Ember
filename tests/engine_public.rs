use std::sync::Arc;
use std::time::{Duration, Instant};

use ember_chess::{book, Engine, OpeningBook};

fn wait_for_disarms(engine: &Engine, expected: u64) {
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        if engine.deadline_watchdog.stats().disarms >= expected {
            return;
        }
        std::thread::yield_now();
    }
    assert!(
        engine.deadline_watchdog.stats().disarms >= expected,
        "deadline registration was not disarmed"
    );
}

fn play_uci(engine: &mut Engine, uci: &str) {
    let bytes = uci.as_bytes();
    assert!(bytes.len() >= 4, "invalid UCI move: {uci}");
    let promotion = bytes.get(4).map_or(0, |piece| piece.to_ascii_uppercase());
    assert!(
        engine.make_move_uci(
            8 - usize::from(bytes[1] - b'0'),
            usize::from(bytes[0] - b'a'),
            8 - usize::from(bytes[3] - b'0'),
            usize::from(bytes[2] - b'a'),
            promotion,
        ),
        "expected legal move {uci}"
    );
}

#[test]
fn embedded_book_ponder_fallback_uses_book_reply_without_tt() {
    let mut engine = Engine::new();
    engine.book = Some(Arc::new(
        OpeningBook::load_from_bytes(book::BOOK_DATA, "<embedded>").unwrap(),
    ));
    engine.own_book = true;

    let ponder = engine
        .ponder_move_after("e2e4")
        .expect("embedded book should provide a black reply after 1.e4");

    assert!(
        ["c7c5", "e7e5", "e7e6", "c7c6", "d7d6"].contains(&ponder.as_str()),
        "unexpected embedded-book ponder reply after 1.e4: {ponder}"
    );
}

#[test]
fn ponder_book_reply_can_relax_normal_book_confidence() {
    let mut engine = Engine::new();
    engine.book = Some(Arc::new(
        OpeningBook::load_from_bytes(book::BOOK_DATA, "<embedded>").unwrap(),
    ));
    engine.own_book = true;
    engine.book_min_move_weight = u16::MAX;

    let ponder = engine
        .ponder_move_after("e2e4")
        .expect("relaxed book fallback should still provide a ponder reply");

    assert_eq!(ponder, "c7c5");
}

#[test]
fn book_confidence_cutoff_rejects_weight_one_tail_move() {
    let mut engine = Engine::new();
    engine.book = Some(Arc::new(
        OpeningBook::load_from_bytes(book::BOOK_DATA, "<embedded>").unwrap(),
    ));
    engine.own_book = true;
    for mv in [
        "e2e4", "e7e6", "d2d4", "d7d5", "e4e5", "c7c5", "c2c3", "c5d4", "c3d4", "b8c6", "g1f3",
        "g8e7", "f1d3", "e7f5", "d3f5", "e6f5", "b1c3", "f8e7",
    ] {
        play_uci(&mut engine, mv);
    }

    // Observe book rejection through search node accounting. An untimed depth
    // keeps scheduler delays from expiring the clock before any node is visited.
    let (_best_move, _score, nodes, _elapsed) = engine.find_best_move_prepared_untimed(1, None);

    assert!(
        nodes > 0,
        "the weight-one 10.h4 book tail should be rejected so search starts"
    );
}

#[test]
fn random_book_move_returns_before_search_when_a_good_move_exists() {
    let mut engine = Engine::new();
    engine.book = Some(Arc::new(
        OpeningBook::load_from_bytes(book::BOOK_DATA, "<embedded>").unwrap(),
    ));
    engine.own_book = true;
    engine.random_book_move = true;
    for mv in ["g1f3", "c7c5", "e2e4", "a7a6"] {
        play_uci(&mut engine, mv);
    }

    let (best_move, _score, nodes, _elapsed) = engine.find_best_move_with_time_limits(1.0, 1.0, 64);

    assert!(
        ["d2d4", "c2c3"].contains(&best_move.as_str()),
        "random book selection returned an unexpected move for \
         https://lichess.org/F1W14oiR: {best_move}"
    );
    assert_eq!(
        nodes, 0,
        "random book selection must not start search when a confident move exists"
    );
}

#[test]
fn caller_supplied_start_time_is_used_for_clock_search() {
    let mut engine = Engine::new();
    engine.book = None;
    engine.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    let expired_start = Instant::now() - Duration::from_millis(50);

    let (_, _, nodes, elapsed) = engine.find_best_move_with_time_limits_prepared_started_at(
        0.005,
        0.010,
        64,
        None,
        expired_start,
    );

    assert_eq!(nodes, 0, "search ignored the already-expired clock");
    assert!(
        elapsed >= 0.050,
        "reported elapsed time must include the caller's start point: {elapsed}"
    );
}

#[test]
fn explicit_untimed_search_does_not_arm_the_deadline_watchdog() {
    let mut engine = Engine::new();
    engine.book = None;
    let arms_before = engine.deadline_watchdog.stats().arms;

    let (best_move, _, nodes, _) = engine.find_best_move_prepared_untimed(1, None);

    assert_ne!(best_move, "0000");
    assert!(nodes > 0);
    assert_eq!(engine.deadline_watchdog.stats().arms, arms_before);
}

#[test]
fn terminal_result_disarms_a_before_setup_deadline() {
    let mut engine = Engine::new();
    engine.book = None;
    engine.set_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    let before = engine.deadline_watchdog.stats();

    let (best_move, _, nodes, _) =
        engine.find_best_move_with_time_limits_started_at(1.0, 1.0, 64, None, Instant::now());

    assert_eq!(best_move, "0000");
    assert_eq!(nodes, 0);
    assert_eq!(engine.deadline_watchdog.stats().arms, before.arms + 1);
    wait_for_disarms(&engine, before.disarms + 1);
}

#[test]
fn book_result_disarms_a_before_setup_deadline() {
    let mut engine = Engine::new();
    engine.book = Some(Arc::new(
        OpeningBook::load_from_bytes(book::BOOK_DATA, "<embedded>").unwrap(),
    ));
    engine.own_book = true;
    let before = engine.deadline_watchdog.stats();

    let (_, _, nodes, _) =
        engine.find_best_move_with_time_limits_started_at(1.0, 1.0, 64, None, Instant::now());

    assert_eq!(nodes, 0);
    assert_eq!(engine.deadline_watchdog.stats().arms, before.arms + 1);
    wait_for_disarms(&engine, before.disarms + 1);
}

#[test]
fn own_book_is_disabled_by_default_and_gates_the_embedded_book() {
    let mut engine = Engine::new();
    engine.book = Some(Arc::new(
        OpeningBook::load_from_bytes(book::BOOK_DATA, "<embedded>").unwrap(),
    ));
    assert!(!engine.own_book, "OwnBook must default to false");

    play_uci(&mut engine, "e2e4");
    let (_, _, nodes, _) = engine.find_best_move_with_time_limits(0.05, 0.05, 1);
    assert!(
        nodes > 0,
        "search must run when OwnBook is disabled, even with a loaded book"
    );

    engine.own_book = true;
    let (_, _, nodes, _) = engine.find_best_move_with_time_limits(0.05, 0.05, 1);
    assert_eq!(
        nodes, 0,
        "enabling OwnBook must consult the embedded book without searching"
    );
}

#[test]
fn ponder_move_after_ignores_the_book_when_own_book_is_disabled() {
    let mut engine = Engine::new();
    engine.book = Some(Arc::new(
        OpeningBook::load_from_bytes(book::BOOK_DATA, "<embedded>").unwrap(),
    ));

    assert!(
        engine.ponder_move_after("e2e4").is_none(),
        "a disabled OwnBook must not reveal book replies as ponder hints"
    );

    engine.own_book = true;
    assert!(
        engine.ponder_move_after("e2e4").is_some(),
        "an enabled OwnBook must provide the book ponder reply"
    );
}
