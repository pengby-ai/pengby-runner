//! Attaches the devices of other computers, so that a model can span several of them.
//!
//! ggml ends the process if it cannot reach a worker or if the worker speaks another version
//! of the protocol. Everything that can be checked in advance is therefore checked here
//! first. A worker that disappears while a model uses it still ends the process.
#![allow(unsafe_code)]

use super::device::{self, Device};
use crate::{EngineError, Result};
use llama_cpp_sys_2 as sys;
use runner_protocol::manage::EngineKind;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::Duration;

/// The protocol of the bundled llama.cpp.
const PROTOCOL: (u8, u8) = (7, 0);
const HELLO: u8 = 14;
/// Both sides describe their network hardware in this many bytes. Zeros mean plain TCP.
const CAPS: usize = 24;
const TIMEOUT: Duration = Duration::from_secs(5);
/// How many devices one model can use. The list that llama.cpp gets holds 16 and must end
/// with an empty entry.
pub(super) const MAX_DEVICES: usize = 15;

type AddServer = unsafe extern "C" fn(*const c_char) -> sys::ggml_backend_reg_t;
type StartServer = unsafe extern "C" fn(*const c_char, *const c_char, usize, usize, *mut sys::ggml_backend_dev_t);

fn failed(endpoint: &str, reason: impl std::fmt::Display) -> EngineError {
    EngineError::Unavailable { engine: EngineKind::Ggml, reason: format!("remote worker {endpoint}: {reason}") }
}

/// Held by each model that uses a worker, until ggml has closed its connection to it.
pub(super) type Lease = Arc<()>;

/// Connects to a worker at `host:port` and returns its devices.
///
/// A worker serves one connection at a time, and only one more can wait. macOS refuses any
/// further one, and ggml ends the process if that happens to it. So nothing that this function
/// opens may still wait when ggml connects.
pub(super) fn attach(endpoint: &str) -> Result<(Vec<Device>, Lease)> {
    static ATTACHED: Mutex<Option<HashMap<String, Weak<()>>>> = Mutex::new(None);
    let name = CString::new(endpoint).map_err(|e| failed(endpoint, e))?;
    device::backend()?;
    let mut attached = ATTACHED.lock().unwrap_or_else(PoisonError::into_inner);
    let attached = attached.get_or_insert_default();
    // Models of one process share a connection. While there is one, the worker does not answer
    // anyone else, and there is nothing to ask.
    let shared = attached.get(endpoint).and_then(Weak::upgrade);
    if shared.is_none() {
        // An answer means that the worker has taken this connection.
        greet(&mut connect(endpoint)?).map_err(|reason| failed(endpoint, reason))?;
    }
    let lease = shared.unwrap_or_default();
    if !attached.contains_key(endpoint) {
        // SAFETY: The function has this signature in the bundled ggml.
        let add: AddServer = unsafe { std::mem::transmute(function(c"ggml_backend_rpc_add_server")?) };
        // SAFETY: `name` is a C string, and ggml copies it. A registry it returns lives as
        // long as the process, and is registered once because of `attached`.
        unsafe {
            let registry = add(name.as_ptr());
            if registry.is_null() {
                return Err(failed(endpoint, "it shares no devices"));
            }
            sys::ggml_backend_register(registry);
        }
    }
    attached.insert(endpoint.to_owned(), Arc::downgrade(&lease));
    // A remote device has its worker's address as its description.
    let devices = device::all()?.into_iter().filter(|d| d.is_remote() && d.description == endpoint).collect();
    Ok((devices, lease))
}

/// Shares this computer's GPUs, or its CPU if it has none, with runners on other computers.
/// Returns only if that is not possible.
///
/// The protocol has no authentication or encryption. Use it in trusted networks only.
pub fn share_devices(endpoint: &str) -> Result<()> {
    let name = CString::new(endpoint).map_err(|e| failed(endpoint, e))?;
    let all = device::all()?;
    let mut chosen = device::local_gpus(&all);
    if chosen.is_empty() {
        chosen.extend(all.into_iter().find(|d| d.kind == device::DeviceKind::Cpu));
    }
    // SAFETY: The function has this signature in the bundled ggml.
    let start: StartServer = unsafe { std::mem::transmute(function(c"ggml_backend_rpc_start_server")?) };
    // SAFETY: The indices are from ggml's list. `name` and `devices` outlive the call, and
    // the folder for cached tensors may be null.
    unsafe {
        let mut devices: Vec<_> = chosen.iter().map(|d| sys::ggml_backend_dev_get(d.index)).collect();
        start(name.as_ptr(), std::ptr::null(), super::threads(), devices.len(), devices.as_mut_ptr());
    }
    Err(failed(endpoint, "the devices could not be shared at this address"))
}

/// Ends a process that shares its devices, at once.
///
/// An ordinary exit takes down the devices first. While a model of a client is still on them,
/// ggml calls that an error and aborts.
pub fn end_sharing() -> ! {
    // SAFETY: This is the signature of the function in the C library of every platform.
    unsafe extern "C" {
        safe fn _exit(status: std::ffi::c_int) -> !;
    }
    _exit(0)
}

/// Looks up a function of the network backend, which the bindings do not declare.
fn function(name: &CStr) -> Result<*mut c_void> {
    // SAFETY: Both names are C strings, and the registry is checked before its use.
    let found = unsafe {
        let registry = sys::ggml_backend_reg_by_name(c"RPC".as_ptr());
        if registry.is_null() {
            std::ptr::null_mut()
        } else {
            sys::ggml_backend_reg_get_proc_address(registry, name.as_ptr())
        }
    };
    if found.is_null() {
        let reason = "this build has no support for remote workers (GGML_RPC=ON was not set)".into();
        return Err(EngineError::Unavailable { engine: EngineKind::Ggml, reason });
    }
    Ok(found)
}

fn connect(endpoint: &str) -> Result<TcpStream> {
    let addresses = endpoint.to_socket_addrs().map_err(|e| failed(endpoint, e))?;
    let mut error = failed(endpoint, "the name has no address");
    for address in addresses {
        match TcpStream::connect_timeout(&address, TIMEOUT) {
            Ok(stream) => return Ok(stream),
            Err(e) => error = failed(endpoint, e),
        }
    }
    Err(error)
}

fn greet(stream: &mut TcpStream) -> Result<(), String> {
    let mut ask = || -> std::io::Result<Option<[u8; 3]>> {
        stream.set_read_timeout(Some(TIMEOUT))?;
        stream.set_write_timeout(Some(TIMEOUT))?;
        let mut message = vec![HELLO];
        message.extend((CAPS as u64).to_le_bytes());
        message.extend([0; CAPS]);
        stream.write_all(&message)?;
        let mut size = [0; 8];
        stream.read_exact(&mut size)?;
        // Three version numbers, one unused byte, and the capabilities.
        if u64::from_le_bytes(size) != (4 + CAPS) as u64 {
            return Ok(None);
        }
        let mut answer = [0; 4 + CAPS];
        stream.read_exact(&mut answer)?;
        Ok(Some([answer[0], answer[1], answer[2]]))
    };
    match ask() {
        Ok(Some([major, minor, _])) if major == PROTOCOL.0 && minor <= PROTOCOL.1 => Ok(()),
        Ok(Some([major, minor, patch])) => Err(format!(
            "it speaks protocol {major}.{minor}.{patch}, but this runner needs {}.{}",
            PROTOCOL.0, PROTOCOL.1
        )),
        Ok(None) => Err("it speaks another protocol".into()),
        Err(error) => Err(format!("it does not answer: {error}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    /// Serves one greeting with this answer.
    fn server(answer: Vec<u8>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut greeting = [0; 1 + 8 + CAPS];
            stream.read_exact(&mut greeting).unwrap();
            assert_eq!((greeting[0], greeting[1]), (HELLO, CAPS as u8));
            stream.write_all(&answer).unwrap();
        });
        endpoint
    }

    fn version(major: u8, minor: u8) -> Vec<u8> {
        let mut answer = 28u64.to_le_bytes().to_vec();
        answer.extend([major, minor, 0, 0]);
        answer.extend([0; CAPS]);
        answer
    }

    #[test]
    fn only_workers_that_ggml_can_talk_to_pass() {
        let ask = |answer| greet(&mut connect(&server(answer)).unwrap());
        assert_eq!(ask(version(7, 0)), Ok(()));
        assert!(ask(version(7, 1)).unwrap_err().contains("7.1.0"));
        assert!(ask(version(6, 0)).unwrap_err().contains("6.0.0"));
        assert!(ask(b"HTTP/1.1 400 Bad Request".to_vec()).unwrap_err().contains("another protocol"));
        assert!(ask(Vec::new()).unwrap_err().contains("does not answer"));
    }

    #[test]
    fn an_unreachable_worker_is_an_error_and_not_a_crash() {
        let free = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
        assert!(matches!(attach(&free), Err(EngineError::Unavailable { .. })));
        assert!(attach("no port").is_err());
        assert!(attach("nul\0:1").is_err());
    }
}
