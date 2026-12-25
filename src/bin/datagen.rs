use std::env;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::exit;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

use ember_chess::board::{
    is_attacked, move_ec, move_er, move_promotion, move_sc, move_sr, move_to_uci, BoardState,
};
use ember_chess::book::OpeningBook;
use ember_chess::chainpack::{
    build_chain_entries, ChainEntryBytes, ChainLink, ChunkedWriter, CHUNK_MAGIC,
};
use ember_chess::engine::Engine;
use ember_chess::evaluate;
use ember_chess::movegen::{apply_move, generate_moves};
use ember_chess::search::SEARCH_THREAD_STACK_SIZE;
use ember_chess::types::{Move, MATE, MATE_THRESHOLD};

const DEFAULT_GAMES: u64 = 1000;
const DEFAULT_DEPTH: i32 = 6;
const DEFAULT_NODES: u64 = 0;
const DEFAULT_MAX_PLY: u32 = 512;
const DEFAULT_RANDOM_PROB: f64 = 0.1;
const DEFAULT_HASH_MB: usize = 64;
const DEFAULT_BOOK_PLIES: u32 = 16;
const STATE_SAVE_EVERY: u64 = 10_000;
const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[derive(Clone, Copy, PartialEq, Eq)]
enum MoveSelection {
    Best,
    Mixed,
}

#[derive(Clone)]
struct DatagenConfig {
    games: u64,
    depth: i32,
    nodes: u64,
    max_ply: u32,
    eval_only: bool,
    random_prob: f64,
    move_selection: MoveSelection,
    hash_mb: usize,
    nnue_on: bool,
    nnue_off: bool,
    seed: u64,
    threads: usize,
    output: PathBuf,
    book: Option<OpeningBook>,
    book_plies: u32,
    random_book: bool,
}

struct GameResult {
    start_state: BoardState,
    links: Vec<ChainLink>,
    result: i8,
}

fn score_cp_to_i16(score_cp: i32) -> i16 {
    let score_cp = if score_cp.abs() >= MATE_THRESHOLD {
        let plies_to_mate = (MATE - score_cp.abs()).max(0);
        score_cp.signum() * (32000 - plies_to_mate)
    } else {
        score_cp
    };
    score_cp.clamp(i16::MIN as i32, i16::MAX as i32) as i16
}

fn probe_book_move(book: &OpeningBook, st: &BoardState, random_book: bool) -> Option<String> {
    let legal = generate_moves(st, st.w, &st.cr, st.ep);
    if legal.is_empty() {
        return None;
    }

    let choice = if random_book {
        book.pick_move_with_quality(
            st,
            &legal,
            ember_chess::book::DEFAULT_BOOK_MIN_MOVE_WEIGHT,
            ember_chess::book::DEFAULT_BOOK_MIN_MOVE_WEIGHT_PERMILLE,
            ember_chess::book::DEFAULT_BOOK_MAX_EVAL_LOSS_CP,
            |_mv| 0,
        )
    } else {
        book.best_move_with_confidence(
            st,
            &legal,
            ember_chess::book::DEFAULT_BOOK_MIN_MOVE_WEIGHT,
            ember_chess::book::DEFAULT_BOOK_MIN_MOVE_WEIGHT_PERMILLE,
        )
    };

    choice.map(|c| move_to_uci(st, c.mv))
}

fn evaluate_position(
    engine: &mut Engine,
    depth: i32,
    node_limit: Option<u64>,
    eval_only: bool,
) -> i32 {
    if eval_only {
        return engine.searcher.corrected_eval(&engine.st);
    }
    let (_best, score_cp, _nodes, _elapsed) =
        engine.find_best_move_prepared_untimed(depth, node_limit);
    score_cp
}

fn select_move(
    engine: &mut Engine,
    rng: &mut SmallRng,
    config: &DatagenConfig,
) -> Option<(String, i16)> {
    let legal = generate_moves(&engine.st, engine.st.w, &engine.st.cr, engine.st.ep);
    if legal.is_empty() {
        return None;
    }

    let node_limit = if config.nodes == 0 {
        None
    } else {
        Some(config.nodes)
    };
    let score_cp = evaluate_position(engine, config.depth, node_limit, config.eval_only);

    let best_uci = if config.eval_only {
        let mut best_mv: Option<Move> = None;
        let mut best_val: Option<i32> = None;
        for &mv in &legal {
            let mut child = engine.st;
            apply_move(
                &mut child,
                move_sr(mv),
                move_sc(mv),
                move_er(mv),
                move_ec(mv),
                move_promotion(mv),
            );
            let val = -engine.searcher.corrected_eval(&child);
            if best_val.is_none() || val > best_val.unwrap() {
                best_val = Some(val);
                best_mv = Some(mv);
            }
        }
        best_mv.map(|mv| move_to_uci(&engine.st, mv))
    } else {
        let (best, _score, _nodes, _elapsed) =
            engine.find_best_move_prepared_untimed(config.depth, node_limit);
        if best == "0000" {
            None
        } else {
            Some(best)
        }
    };

    let best_uci = best_uci?;

    let mut mv = legal
        .iter()
        .find(|&&m| move_to_uci(&engine.st, m) == best_uci)
        .copied();

    if config.move_selection == MoveSelection::Mixed && rng.gen_bool(config.random_prob) {
        let idx = rng.gen_range(0..legal.len());
        mv = Some(legal[idx]);
    }

    let uci = move_to_uci(&engine.st, mv?);
    Some((uci, score_cp_to_i16(score_cp)))
}

fn play_game(engine: &mut Engine, rng: &mut SmallRng, config: &DatagenConfig) -> GameResult {
    let _ = engine.try_set_fen(START_FEN);
    let start_state = engine.st;
    let mut board = start_state;

    let mut links: Vec<ChainLink> = Vec::new();
    let mut ply: u16 = 0;

    loop {
        if ply as u32 >= config.max_ply {
            break;
        }
        let legal = generate_moves(&board, board.w, &board.cr, board.ep);
        if legal.is_empty() {
            break;
        }

        let book_move = if ply < config.book_plies as u16 {
            config
                .book
                .as_ref()
                .and_then(|b| probe_book_move(b, &board, config.random_book))
        } else {
            None
        };

        let (uci, score) = match book_move {
            Some(uci) => {
                let score = engine.searcher.corrected_eval(&board);
                (uci, score_cp_to_i16(score))
            }
            None => {
                engine.st = board;
                match select_move(engine, rng, config) {
                    Some(m) => m,
                    None => break,
                }
            }
        };

        let mv = legal
            .iter()
            .find(|&&m| move_to_uci(&board, m) == uci)
            .copied()
            .expect("move must be legal");

        links.push(ChainLink {
            score,
            bestmove: uci,
            ply,
            result: 0,
        });

        apply_move(
            &mut board,
            move_sr(mv),
            move_sc(mv),
            move_er(mv),
            move_ec(mv),
            move_promotion(mv),
        );
        engine.st = board;
        ply = ply.wrapping_add(1);
        engine.searcher.clear_learning();
    }

    let result = if generate_moves(&board, board.w, &board.cr, board.ep).is_empty() {
        let stm_white = board.w;
        let ks = board.king_sq(stm_white);
        let in_check = is_attacked(&board.bb, ks, !stm_white);
        if in_check {
            if stm_white {
                -1
            } else {
                1
            }
        } else {
            0
        }
    } else {
        0
    };

    GameResult {
        start_state,
        links,
        result,
    }
}

fn build_game_entries(game: &GameResult) -> Vec<ChainEntryBytes> {
    let mut links = game.links.clone();
    let stm_white_start = game.start_state.w;
    let result: i16 = game.result as i16;
    for link in &mut links {
        let stm_white = (link.ply % 2) == 0;
        link.result = if result == 0 {
            0
        } else if stm_white == stm_white_start {
            result
        } else {
            -result
        };
    }
    build_chain_entries(&game.start_state, &links).unwrap_or_default()
}

#[derive(Clone, Debug, Default)]
struct ProgressState {
    positions_written: u64,
    games_completed: u64,
    current_file: String,
}

fn state_path_for(output: &Path) -> PathBuf {
    output.with_extension("datagen.state")
}

fn load_state(path: &Path) -> Option<ProgressState> {
    let content = fs::read_to_string(path).ok()?;
    let mut state = ProgressState::default();
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("positions_written:") {
            state.positions_written = rest.trim().parse().ok()?;
        } else if let Some(rest) = line.strip_prefix("games_completed:") {
            state.games_completed = rest.trim().parse().ok()?;
        } else if let Some(rest) = line.strip_prefix("current_file:") {
            state.current_file = rest.trim().to_string();
        }
    }
    Some(state)
}

fn save_state(path: &Path, state: &ProgressState) {
    let content = format!(
        "positions_written: {}\ngames_completed: {}\ncurrent_file: {}\n",
        state.positions_written, state.games_completed, state.current_file
    );
    let _ = fs::write(path, content);
}

fn truncate_to_last_complete_chunk(file: &mut File) -> std::io::Result<(u64, u64)> {
    let mut pos: u64 = 0;
    let len = file.metadata()?.len();
    let mut total_entries: u64 = 0;
    while pos < len {
        file.seek(SeekFrom::Start(pos))?;
        let mut magic = [0u8; 4];
        if file.read_exact(&mut magic).is_err() {
            break;
        }
        if &magic != CHUNK_MAGIC {
            break;
        }
        let mut size_buf = [0u8; 4];
        if file.read_exact(&mut size_buf).is_err() {
            break;
        }
        let size = u32::from_le_bytes(size_buf) as u64;
        let chunk_end = pos + 8 + size;
        if chunk_end > len {
            break;
        }
        let mut payload = vec![0u8; size as usize];
        file.seek(SeekFrom::Start(pos + 8))?;
        if file.read_exact(&mut payload).is_err() {
            break;
        }
        match ember_chess::chainpack::scan_chunk(&payload) {
            Some((entries, consumed)) if consumed == payload.len() => {
                total_entries += entries;
                pos = chunk_end;
            }
            _ => break,
        }
    }
    file.set_len(pos)?;
    Ok((pos, total_entries))
}

struct GameBatch {
    game_idx: u64,
    entries: Vec<ChainEntryBytes>,
}

enum ProducerMsg {
    Game(u64),
}

enum ResultMsg {
    Batch(GameBatch),
}

fn new_engine(config: &DatagenConfig) -> Engine {
    let mut engine = Engine::try_new().expect("failed to create engine");
    engine.set_hash_mb(config.hash_mb);
    engine.num_threads = 1;
    engine.quiet = true;

    if config.nnue_off {
        let _ = evaluate::reset_nnue();
    }
    if config.nnue_on {
        if let Err(e) = evaluate::init_embedded_nnue() {
            eprintln!("failed to load embedded NNUE: {e}");
        }
    }
    engine.searcher.refresh_nnue_net();
    engine
}

fn worker_loop(
    config: Arc<DatagenConfig>,
    game_rx: Arc<Mutex<mpsc::Receiver<ProducerMsg>>>,
    result_tx: mpsc::Sender<ResultMsg>,
    worker_index: usize,
) {
    let mut engine = new_engine(&config);
    let mut rng = SmallRng::seed_from_u64(config.seed.wrapping_add(worker_index as u64));
    let mut total_games: u64 = 0;
    let mut total_positions: u64 = 0;

    loop {
        let msg = {
            let rx = game_rx.lock().unwrap();
            match rx.recv() {
                Ok(m) => m,
                Err(_) => break,
            }
        };
        match msg {
            ProducerMsg::Game(game_idx) => {
                let game = play_game(&mut engine, &mut rng, &config);
                let entries = build_game_entries(&game);
                let _ = result_tx.send(ResultMsg::Batch(GameBatch { game_idx, entries }));
                total_games += 1;
                total_positions += game.links.len() as u64;
            }
        }
    }
    eprintln!("worker {worker_index}: {total_games} games, {total_positions} positions");
}

fn parse_args() -> Result<DatagenConfig, String> {
    let args: Vec<String> = env::args().collect();
    let mut games = DEFAULT_GAMES;
    let mut depth = DEFAULT_DEPTH;
    let mut nodes = DEFAULT_NODES;
    let mut max_ply = DEFAULT_MAX_PLY;
    let mut random_prob = DEFAULT_RANDOM_PROB;
    let mut hash_mb = DEFAULT_HASH_MB;
    let mut seed: u64 = 0;
    let mut threads: usize = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut eval_only = false;
    let mut nnue_on = false;
    let mut nnue_off = false;
    let mut output: Option<PathBuf> = None;
    let mut book_path: Option<PathBuf> = None;
    let mut book_plies: u32 = DEFAULT_BOOK_PLIES;
    let mut random_book = true;

    let mut iter = args[1..].iter().peekable();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--games" => {
                games = iter
                    .next()
                    .ok_or("--games requires a number")?
                    .parse()
                    .map_err(|_| "--games must be a number".to_string())?;
            }
            "--depth" => {
                depth = iter
                    .next()
                    .ok_or("--depth requires a number")?
                    .parse()
                    .map_err(|_| "--depth must be a number".to_string())?;
            }
            "--nodes" => {
                nodes = iter
                    .next()
                    .ok_or("--nodes requires a number")?
                    .parse()
                    .map_err(|_| "--nodes must be a number".to_string())?;
            }
            "--max-ply" => {
                max_ply = iter
                    .next()
                    .ok_or("--max-ply requires a number")?
                    .parse()
                    .map_err(|_| "--max-ply must be a number".to_string())?;
            }
            "--random-prob" => {
                random_prob = iter
                    .next()
                    .ok_or("--random-prob requires a number")?
                    .parse()
                    .map_err(|_| "--random-prob must be a number".to_string())?;
            }
            "--hash" => {
                hash_mb = iter
                    .next()
                    .ok_or("--hash requires a number")?
                    .parse()
                    .map_err(|_| "--hash must be a number".to_string())?;
            }
            "--seed" => {
                seed = iter
                    .next()
                    .ok_or("--seed requires a number")?
                    .parse()
                    .map_err(|_| "--seed must be a number".to_string())?;
            }
            "--threads" => {
                threads = iter
                    .next()
                    .ok_or("--threads requires a number")?
                    .parse()
                    .map_err(|_| "--threads must be a number".to_string())?;
            }
            "--output" => {
                output = Some(PathBuf::from(
                    iter.next().ok_or("--output requires a path")?.as_str(),
                ));
            }
            "--format" => {
                let _fmt = iter.next().ok_or("--format requires binpack")?.as_str();
            }
            "--eval-only" => eval_only = true,
            "--nnue-on" => nnue_on = true,
            "--nnue-off" => nnue_off = true,
            "--book" => {
                book_path = Some(PathBuf::from(
                    iter.next().ok_or("--book requires a path")?.as_str(),
                ));
            }
            "--book-plies" => {
                book_plies = iter
                    .next()
                    .ok_or("--book-plies requires a number")?
                    .parse()
                    .map_err(|_| "--book-plies must be a number".to_string())?;
            }
            "--random-book" => random_book = true,
            _ => {
                return Err(format!("unknown option: {arg}"));
            }
        }
    }

    if seed == 0 {
        seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1);
    }

    let output = output.unwrap_or_else(|| PathBuf::from("results/datagen/selfplay.binpack"));

    let book = match &book_path {
        Some(path) => match OpeningBook::load(path.to_str().unwrap_or("")) {
            Ok(b) => {
                eprintln!("datagen: opening book loaded from {}", path.display());
                Some(b)
            }
            Err(e) => {
                return Err(format!("failed to load book from {path:?}: {e}"));
            }
        },
        None => None,
    };

    Ok(DatagenConfig {
        games,
        depth,
        nodes,
        max_ply,
        eval_only,
        random_prob,
        move_selection: if random_prob > 0.0 {
            MoveSelection::Mixed
        } else {
            MoveSelection::Best
        },
        hash_mb,
        nnue_on,
        nnue_off,
        seed,
        threads,
        output,
        book,
        book_plies,
        random_book,
    })
}

fn usage() -> String {
    "Usage: datagen [options]\n\
     Options:\n\
        --games N        number of self-play games (default: 1000)\n\
        --depth D        search depth per move (default: 6)\n\
        --nodes N        node limit per move, 0 = no limit (default: 0)\n\
        --max-ply N      maximum number of plies per game (default: 512)\n\
        --random-prob P  probability of random move instead of best (default: 0.1)\n\
        --hash MB        hash table size per worker in MB (default: 64)\n\
        --seed N         PRNG seed (default: random)\n\
        --threads N      number of worker threads (default: CPU count)\n\
        --output FILE    output .binpack path (default: results/datagen/selfplay.binpack)\n\
        --eval-only      static evaluation without search (fast, no bestmove)\n\
        --book FILE      path to opening book file (Polyglot .bin), e.g. src/book.bin\n\
        --book-plies N   number of first plies to take from book (default: 16)\n\
        --random-book    choose book move with randomness (like random_book_move)\n\
        --nnue-on       force embedded NNUE\n\
        --nnue-off       disable NNUE (classic evaluation)\n"
        .to_string()
}

fn main() {
    let config = Arc::new(match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("datagen: {e}");
            eprintln!("{}", usage());
            exit(1);
        }
    });
    eprintln!(
        "datagen: {} games, depth {}, nodes {}, random prob {}, threads {}, seed {}\n\
         output: {}",
        config.games,
        config.depth,
        if config.nodes == 0 {
            "no limit".to_string()
        } else {
            config.nodes.to_string()
        },
        config.random_prob,
        config.threads,
        config.seed,
        config.output.display()
    );

    let output_path_buf = config.output.clone();
    fs::create_dir_all(output_path_buf.parent().unwrap_or_else(|| Path::new(".")))
        .expect("failed to create output directory");
    let state_path = state_path_for(&output_path_buf);

    let state = Arc::new(Mutex::new(load_state(&state_path).unwrap_or_default()));
    let resume = !state.lock().unwrap().current_file.is_empty();

    let (start_game, skip_games_in_current) = {
        let s = state.lock().unwrap();
        if resume {
            (0, s.games_completed)
        } else {
            (0, 0)
        }
    };

    if resume {
        let s = state.lock().unwrap();
        eprintln!(
            "Resume: {} positions already written, skipped {} games in {}",
            s.positions_written, skip_games_in_current, s.current_file
        );
    }

    let (game_tx, game_rx) = mpsc::channel::<ProducerMsg>();
    let (result_tx, result_rx) = mpsc::channel::<ResultMsg>();
    let game_rx_arc = Arc::new(Mutex::new(game_rx));

    let mut worker_handles = Vec::new();
    for i in 0..config.threads {
        let game_rx = game_rx_arc.clone();
        let result_tx = result_tx.clone();
        let config = Arc::clone(&config);
        worker_handles.push(
            thread::Builder::new()
                .stack_size(SEARCH_THREAD_STACK_SIZE)
                .spawn(move || worker_loop(config, game_rx, result_tx, i))
                .unwrap(),
        );
    }
    drop(result_tx);

    let producer_config = Arc::clone(&config);
    let producer = thread::spawn(move || {
        let mut games_sent: u64 = 0;
        for game_idx in 0..producer_config.games {
            if game_idx < start_game {
                continue;
            }
            if game_tx.send(ProducerMsg::Game(game_idx)).is_err() {
                return;
            }
            games_sent += 1;
            if games_sent.is_multiple_of(1000) {
                eprintln!("producer: {} games sent", games_sent);
            }
        }
        eprintln!("producer: sent {} games", games_sent);
    });

    let mut out_file = if resume {
        match File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&output_path_buf)
        {
            Ok(f) => f,
            Err(_) => File::create(&output_path_buf).expect("failed to create output"),
        }
    } else {
        File::create(&output_path_buf).expect("failed to create output")
    };

    if resume {
        let (_bytes_on_disk, _entries_on_disk) =
            match truncate_to_last_complete_chunk(&mut out_file) {
                Ok(n) => n,
                Err(e) => {
                    eprintln!("datagen: cannot rescan output file: {e}");
                    exit(1);
                }
            };
        out_file
            .seek(SeekFrom::End(0))
            .expect("failed to seek output to end");
    }

    let mut writer = ChunkedWriter::new(out_file);
    let mut expected = start_game;
    let mut safe = expected;
    let mut pending: std::collections::BTreeMap<u64, GameBatch> = Default::default();
    let mut last_saved_entries: u64 = 0;
    let mut last_report = Instant::now();

    for msg in result_rx {
        match msg {
            ResultMsg::Batch(batch) => {
                pending.insert(batch.game_idx, batch);
            }
        }

        while let Some(batch) = pending.remove(&expected) {
            let flushed_before = writer.entries_flushed();
            for entry in batch.entries {
                if let Err(e) = writer.write_entry(&entry.stem, entry.num_plies, &entry.movetext) {
                    eprintln!("datagen: write error: {e}");
                    exit(1);
                }
            }
            if writer.entries_flushed() != flushed_before {
                safe = batch.game_idx;
            }
            expected = batch.game_idx + 1;
        }

        let flushed_now = writer.entries_flushed();

        if last_report.elapsed().as_secs() >= 5 {
            eprintln!("progress: {} positions written", flushed_now);
            last_report = Instant::now();
        }

        if flushed_now - last_saved_entries >= STATE_SAVE_EVERY {
            let mut s = state.lock().unwrap();
            s.positions_written = flushed_now;
            s.current_file = output_path_buf.to_string_lossy().to_string();
            s.games_completed = safe;
            save_state(&state_path, &s);
            last_saved_entries = flushed_now;
        }
    }

    let (total_bytes, total_chunks, total_entries_flushed) = match writer.flush() {
        Ok(n) => n,
        Err(e) => {
            eprintln!("datagen: final write error: {e}");
            exit(1);
        }
    };

    {
        let mut s = state.lock().unwrap();
        s.positions_written = total_entries_flushed;
        s.current_file = output_path_buf.to_string_lossy().to_string();
        s.games_completed = expected;
        save_state(&state_path, &s);
    }

    let _ = fs::remove_file(&state_path);

    let _ = producer.join();
    for h in worker_handles {
        let _ = h.join();
    }

    println!(
        "datagen: wrote {} chains in {} chunks from {} games -> {} ({} bytes)",
        total_entries_flushed,
        total_chunks,
        config.games,
        output_path_buf.display(),
        total_bytes
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_score_cp_to_i16_clamps() {
        assert_eq!(score_cp_to_i16(100), 100);
        assert_eq!(score_cp_to_i16(-50), -50);
        assert_eq!(score_cp_to_i16(32767), 32767);
        assert_eq!(score_cp_to_i16(-32768), -32768);
    }

    #[test]
    fn test_score_cp_to_i16_mate() {
        let m = score_cp_to_i16(MATE);
        assert!(m > 30000);
        let mm = score_cp_to_i16(-MATE);
        assert!(mm < -30000);
    }

    #[test]
    fn test_play_game_terminates_from_start() {
        let config = DatagenConfig {
            games: 1,
            depth: 2,
            nodes: 0,
            max_ply: 40,
            eval_only: true,
            random_prob: 0.0,
            move_selection: MoveSelection::Best,
            hash_mb: 16,
            nnue_on: false,
            nnue_off: false,
            seed: 7,
            threads: 1,
            output: PathBuf::from("target/datagen_test.binpack"),
            book: None,
            book_plies: 0,
            random_book: false,
        };
        let mut engine = new_engine(&config);
        let mut rng = SmallRng::seed_from_u64(config.seed);
        let game = play_game(&mut engine, &mut rng, &config);
        assert!(!game.links.is_empty());
        assert!(game.links.len() as u32 <= config.max_ply);
        for link in &game.links {
            assert!((-1..=1).contains(&link.result));
        }
        let entries = build_game_entries(&game);
        assert!(!entries.is_empty());
    }
}
