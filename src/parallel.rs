//! Parallel loops whose outcome does not depend on the threads.

use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

/// The results of `task(0)` to `task(count - 1)`, in this order.
///
/// The error is the one of the lowest index that fails. Collecting the same
/// loop into a `Result` returns the error that comes first in time. A task
/// behind one that has failed cannot change the outcome and is skipped.
pub(crate) fn try_map<T, E, F>(count: usize, task: F) -> Result<Vec<T>, E>
where
    T: Send,
    E: Send,
    F: Fn(usize) -> Result<T, E> + Sync + Send,
{
    let failed = AtomicUsize::new(usize::MAX);
    let results: Vec<Option<Result<T, E>>> = (0..count)
        .into_par_iter()
        .map(|index| {
            if index > failed.load(Ordering::Relaxed) {
                return None;
            }
            let result = task(index);
            if result.is_err() {
                failed.fetch_min(index, Ordering::Relaxed);
            }
            Some(result)
        })
        .collect();
    results.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    use super::*;

    fn on_threads<T: Send>(threads: usize, run: impl FnOnce() -> T + Send) -> T {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a thread pool")
            .install(run)
    }

    #[test]
    fn results_keep_their_order() {
        for threads in [1, 4] {
            let squares = on_threads(threads, || try_map(100, |i| Ok::<_, usize>(i * i)));
            assert_eq!(squares, Ok((0..100).map(|i| i * i).collect()));
        }
        assert_eq!(try_map(0, |_| Err::<usize, _>("not called")), Ok(vec![]));
    }

    #[test]
    fn the_lowest_failed_index_names_the_error() {
        let last_failed = AtomicBool::new(false);
        let outcome = on_threads(2, || {
            try_map(2, |i| {
                if i == 1 {
                    last_failed.store(true, Ordering::Release);
                } else {
                    let deadline = Instant::now() + Duration::from_secs(20);
                    while !last_failed.load(Ordering::Acquire) && Instant::now() < deadline {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err::<usize, _>(i)
            })
        });
        assert!(last_failed.into_inner(), "the tasks did not overlap");
        assert_eq!(outcome, Err(0));
    }

    #[test]
    fn tasks_behind_a_failed_one_are_skipped() {
        let calls = AtomicUsize::new(0);
        let outcome = on_threads(1, || {
            try_map(1000, |i| {
                calls.fetch_add(1, Ordering::Relaxed);
                if i < 3 { Ok(i) } else { Err(i) }
            })
        });
        assert_eq!(outcome, Err(3));
        assert_eq!(calls.into_inner(), 4);
    }
}
