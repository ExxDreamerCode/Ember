# Datagen — PGN → .binpack / position database

The `datagen` directory contains tools for generating chess training data:

| Tool | Purpose |
|------|---------|
| **datagen** | Self-play Ember vs Ember → `.binpack` (position chains for NNUE training) |
| **chainpack** | PGN/zst → engine evaluation → chain-based `.binpack` (compressed-binpack compatible) |
| **score_db** | TSV/FEN positions → Ember evaluation → chunked scored TSV (`scored_NNNNN.tsv`) |
| **fen_db** | PGN/EPD/zst → extract positions → sort + dedupe → unique `.fen` chunks |

Each tool has its own README with usage details. See the subdirectory for the tool you want to use.

---

## chainpack — PGN/zst → .binpack

Single-tool pipeline: PGN/zst → engine evaluation → chain-based `.binpack`.

## Usage

```bash
cargo build --release --bin chainpack
target/release/chainpack [options] <input.pgn|zst> [<input.pgn|zst> ...] <output.binpack>
```

### Options

- `--threads N` — number of worker threads (default: CPU parallelism). Each worker runs its own Ember Engine instance.
- `--nodes N` — engine node limit per position (default: 5000)
- `--depth D` — fixed search depth per position (default: 64)
- `--eval-only` — use static corrected_eval instead of search (much faster, no bestmove search)
- `--nnue-off` — disable NNUE for classic-eval data
- `--nnue-on` — force embedded NNUE
- `--batch-size N` — entries per write batch (default: 1000000)

### Resume

If the run is interrupted, a `<output>.chainpack.state` file records progress
(`positions_written`, `games_completed`, `current_file`). On restart,
`chainpack` skips already-processed games and resumes from the middle of the current input file.
The state file is removed automatically on successful completion.

### Input format

`.pgn` or `.pgn.zst` files. Each game is parsed move-by-move from standard chess history.
Every position in the game is evaluated by the Ember engine and written as a chain link
in the output `.binpack`.

### Output format

Chunks are written with `BINP` magic + u32 LE size header, target ~32 MiB per chunk.
Each chunk payload is a sequence of chains in the standard compressed training-data
binpack layout:

- **Stem** (32 bytes): compressed position (24 B) + compressed move (2 B) + zigzag score
  (2 B) + ply+result (2 B) + rule50 (2 B). The first entry of each game is a stem.
- **Count** (2 bytes, big-endian): number of continuation entries that follow
- **Movetext**: bit-packed continuations, one `piece_id + move_id + VLE score delta`
  triple per ply. Positions, plies, results, and rule50 counters of continuations are
  recovered by replaying the moves from the stem.

The layout is read by Ember's own codec in the `ember_chess::chainpack` module and by
third-party readers of the compressed binpack format. Files produced by older chainpack
builds (flat stems with an always-zero count) can be re-chained by regrouping consecutive
entries whose position equals the previous entry's position after its move; no
re-evaluation is needed.

## Example

```bash
target/release/chainpack --threads 8 --nodes 5000 --depth 10 game.pgn output.binpack

target/release/chainpack --threads 8 --eval-only game.pgn.zst output.binpack

target/release/chainpack --threads 8 --eval-only --nnue-off game.pgn output.binpack

target/release/chainpack --threads 8 game1.pgn game2.pgn.zst output.binpack
```

---

## datagen — Ember self-play → `.binpack`

Generates training positions by playing games of Ember against itself and immediately
packing them into `.binpack` (the same format as `chainpack`, ready for NNUE training).
Each game is one chain of positions connected by the moves played; for each position
the score, best move, and result from the perspective of the side to move are recorded.

### Build

```bash
cargo build --release --bin datagen
```

### Usage

```bash
target/release/datagen [options]
```

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `--games N` | 1000 | Number of self-play games |
| `--depth D` | 6 | Search depth per move |
| `--nodes N` | 0 | Node limit per move (0 = no limit, depth only) |
| `--max-ply N` | 512 | Maximum number of plies per game |
| `--random-prob P` | 0.1 | Probability of a random move instead of the best (position diversity) |
| `--hash MB` | 64 | Hash table size per worker in MB |
| `--seed N` | random | PRNG seed (reproducible games) |
| `--threads N` | CPU count | Number of worker threads (each runs its own engine) |
| `--output FILE` | `results/datagen/selfplay.binpack` | Output `.binpack` path |
| `--eval-only` | — | Static evaluation without search (fast, no bestmove) |
| `--nnue-on` | — | Force embedded NNUE |
| `--nnue-off` | — | Disable NNUE (classic evaluation) |
| `--book FILE` | — | Path to opening book file (Polyglot `.bin`), e.g. `src/book.bin` |
| `--book-plies N` | 16 | Number of first plies of each game to take from the book (0 = disabled) |
| `--random-book` | enabled | Choose book move with randomness (like `random_book_move` in UCI). Enabled by default, otherwise all games from the same start position will be identical. |

### Resume

Progress is saved to `<output>.datagen.state` every `STATE_SAVE_EVERY`
written positions. On restart, already-played games are skipped and the
output file is truncated to the last complete chunk.

### Opening book

By default all games start from the standard chess starting position. To diversify
openings, you can connect a Polyglot format opening book (`.bin` — the same book
used by the UCI engine, `src/book.bin`):

```bash
# First 16 plies from the book, book move chosen deterministically
target/release/datagen --games 2000 --depth 8 --book src/book.bin \
  --book-plies 16 --seed 42 --output data/selfplay_book.binpack

# Same, but with random book move selection (like random_book_move in UCI)
target/release/datagen --games 2000 --depth 8 --book src/book.bin \
  --book-plies 16 --random-book --seed 42 --output data/selfplay_book_rand.binpack
```

When `--book-plies` plies are exhausted, datagen switches to normal engine
search (or static evaluation with `--eval-only`).

### Example

```bash
# 2000 games, depth 8, some randomness for diversity, 8 threads
target/release/datagen --games 2000 --depth 8 --random-prob 0.1 --seed 42 \
  --threads 8 --output data/selfplay.binpack

# Fast generation on static evaluation (no search)
target/release/datagen --games 5000 --eval-only --nnue-on --threads 8 \
  --output data/selfplay_eval.binpack
```

Training pipeline: `datagen` → `.binpack` → feed into NNUE training code.
If you already have games in PGN, you can pack them directly via
`chainpack` (see section above).

### Relation to other tools

- `fen_db` — extraction and deduplication of positions from PGN into `.fen` chunks.
- `score_db` — rescoring positions from `.fen`/TSV into scored TSV.
- `chainpack` — PGN/zst → `.binpack` with engine evaluation.
- `datagen` — self-play game generation directly into `.binpack`.
