#[cfg(all(
    feature = "mimalloc",
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
#[global_allocator]
static GLOBAL_ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    let main_thread = std::thread::Builder::new()
        .name("main".into())
        .stack_size(ember_chess::search::SEARCH_THREAD_STACK_SIZE)
        .spawn(ember_chess::uci::run_uci_loop)
        .expect("failed to spawn main thread");
    main_thread.join().expect("main thread panicked");
}
