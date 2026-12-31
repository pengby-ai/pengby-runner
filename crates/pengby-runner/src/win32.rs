//! The one place in this crate that calls into Windows.
#![allow(unsafe_code)]

use std::io;
use std::os::windows::io::AsRawHandle;
use windows_sys::Win32::Foundation::{HANDLE_FLAG_INHERIT, SetHandleInformation};
use windows_sys::Win32::Storage::FileSystem::{FILE_TYPE_DISK, FILE_TYPE_PIPE, GetFileType};
use windows_sys::Win32::System::Console::{
    ENABLE_ECHO_INPUT, GetConsoleMode, GetStdHandle, STD_INPUT_HANDLE, SetConsoleMode,
};

/// Runs without a console window of its own.
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;
/// Does not get the Ctrl-C of the console that started it.
pub const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;

/// Whether the standard input is a pipe or a file, and not a console, `NUL` or nothing at all.
pub fn input_is_pipe_or_file() -> bool {
    // SAFETY: both functions accept any handle, also none and one that is not valid. For those
    // the type is unknown.
    let kind = unsafe { GetFileType(GetStdHandle(STD_INPUT_HANDLE)) };
    matches!(kind, FILE_TYPE_PIPE | FILE_TYPE_DISK)
}

/// Keeps the standard handles of this process out of the programs it starts from now on.
///
/// Windows passes on every handle that can be inherited, also when the new program gets others as
/// its own input and output. A runner in the background would then hold the pipe of whoever reads
/// the output of this command, and they would wait for its end until the runner stops.
pub fn keep_handles_private() {
    for handle in [io::stdin().as_raw_handle(), io::stdout().as_raw_handle(), io::stderr().as_raw_handle()] {
        // SAFETY: the function accepts any handle and fails for one that is not valid, which is
        // fine. It changes nothing but the flag.
        unsafe { SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0) };
    }
}

/// Runs `read` while the console does not show what is typed.
pub fn without_echo<T>(read: impl FnOnce() -> io::Result<T>) -> io::Result<T> {
    let console = io::stdin().as_raw_handle();
    let mut before = 0;
    // SAFETY: `before` is writable, and the function fails for a handle that is not a console.
    if unsafe { GetConsoleMode(console, &raw mut before) } == 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the function takes plain values and fails for a handle that is not a console.
    if unsafe { SetConsoleMode(console, before & !ENABLE_ECHO_INPUT) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let result = read();
    // SAFETY: as above. This is the mode that the console had before.
    unsafe { SetConsoleMode(console, before) };
    result
}
