//! Small things that need extra care on Windows, for every crate that starts programs or
//! replaces files.

use std::io;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

/// Gives a finished file its real name and replaces what had that name before.
///
/// On Windows a virus scanner or the search index may hold a new file for a moment, and until it
/// lets go the file cannot be renamed. So this tries again for a little more than half a second.
pub fn replace_file(from: &Path, to: &Path) -> io::Result<()> {
    patiently(|| std::fs::rename(from, to), |error| cfg!(windows) && is_held(error))
}

/// Access denied, a sharing violation or a lock, as Windows numbers them.
fn is_held(error: &io::Error) -> bool {
    matches!(error.raw_os_error(), Some(5 | 32 | 33))
}

fn patiently(mut attempt: impl FnMut() -> io::Result<()>, passes: impl Fn(&io::Error) -> bool) -> io::Result<()> {
    for pause in [10, 20, 40, 80, 160, 320] {
        match attempt() {
            Err(error) if passes(&error) => std::thread::sleep(Duration::from_millis(pause)),
            result => return result,
        }
    }
    attempt()
}

/// Lets a helper program run without a window of its own. Windows opens a console for each one
/// that a process without a console starts. Other systems never do that.
pub fn hide_window(command: &mut Command) -> &mut Command {
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(command, crate::win32::CREATE_NO_WINDOW);
    command
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replacing_a_file_waits_for_whoever_holds_it() {
        let held = || Err(io::Error::from_raw_os_error(32));
        let mut attempts = 0;
        let result = patiently(
            || {
                attempts += 1;
                if attempts < 3 { held() } else { Ok(()) }
            },
            is_held,
        );
        assert!(result.is_ok());
        assert_eq!(attempts, 3);
    }

    #[test]
    fn other_errors_are_reported_at_once() {
        let mut attempts = 0;
        let result = patiently(
            || {
                attempts += 1;
                Err(io::Error::from_raw_os_error(2))
            },
            is_held,
        );
        assert_eq!((result.unwrap_err().raw_os_error(), attempts), (Some(2), 1));
    }

    #[test]
    fn a_file_takes_the_place_of_another() {
        let folder = std::env::temp_dir().join(format!("pengby-replace-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let (new, old) = (folder.join("new"), folder.join("old"));
        std::fs::write(&new, "new").unwrap();
        std::fs::write(&old, "old").unwrap();
        replace_file(&new, &old).unwrap();
        assert_eq!(std::fs::read_to_string(&old).unwrap(), "new");
        assert!(!new.exists() && replace_file(&new, &old).is_err());
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
