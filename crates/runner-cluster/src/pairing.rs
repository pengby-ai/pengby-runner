//! How two computers begin to trust each other.
//!
//! One computer shows a six-digit PIN, and a person types it on the other. The two then run
//! SPAKE2, which gives both the same strong key if they used the same PIN, and tells nobody
//! anything about it. The PIN itself is never sent. The key also depends on the certificates of
//! both sides, so someone in the middle, who has to show another certificate, gets another key.
//!
//! A wrong PIN costs an attempt, and there are ten in an hour. Someone who guesses has a chance
//! of one in 100,000 in that time, and only while a person has pairing open.

use crate::identity::{Identity, fingerprint_of};
use crate::trust::clean_name;
use crate::{ClusterError, Result, now_ms, tls};
use hmac::{Hmac, KeyInit, Mac};
use runner_protocol::manage::PairingWindow;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use spake2::{Ed25519Group, Password, Spake2};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// How long a PIN is valid.
pub const PIN_LIFETIME: Duration = Duration::from_secs(120);
/// Wrong PINs that are accepted in an hour.
pub const MAX_FAILURES: usize = 10;
const HOUR: Duration = Duration::from_secs(3600);
const MAX_MESSAGE: u32 = 4096;
const TIMEOUT: Duration = Duration::from_secs(15);

struct Open {
    pin: String,
    until: Instant,
    expires_at_ms: i64,
}

#[derive(Default)]
struct State {
    open: Option<Open>,
    failures: VecDeque<Instant>,
}

/// The side that shows the PIN.
#[derive(Default)]
pub struct PairingDesk {
    state: Mutex<State>,
}

/// What the other side is called, and the port at which it can be reached.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Partner {
    pub fingerprint: String,
    pub name: String,
    pub port: u16,
}

#[derive(Serialize, Deserialize)]
struct Hello {
    name: String,
    port: u16,
    share: String,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Answer<T> {
    Ok(T),
    WrongPin,
    NotPairing,
    Locked { minutes: u64 },
}

#[derive(Serialize, Deserialize)]
struct Proof {
    proof: String,
}

fn new_pin() -> Result<String> {
    // Numbers above the last multiple of a million would make some PINs more likely.
    const LIMIT: u32 = u32::MAX - u32::MAX % 1_000_000;
    loop {
        let mut bytes = [0; 4];
        getrandom::fill(&mut bytes).map_err(|e| ClusterError::Pairing(e.to_string()))?;
        let number = u32::from_le_bytes(bytes);
        if number < LIMIT {
            return Ok(format!("{:06}", number % 1_000_000));
        }
    }
}

impl PairingDesk {
    fn state(&self) -> MutexGuard<'_, State> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let now = Instant::now();
        state.open.take_if(|open| open.until <= now);
        while state.failures.front().is_some_and(|at| now.duration_since(*at) >= HOUR) {
            state.failures.pop_front();
        }
        state
    }

    fn locked(state: &State) -> Option<u64> {
        let first = state.failures.front().filter(|_| state.failures.len() >= MAX_FAILURES)?;
        Some(HOUR.saturating_sub(first.elapsed()).as_secs().div_ceil(60).max(1))
    }

    /// Shows a new PIN. An older one is no longer valid.
    pub fn open(&self) -> Result<PairingWindow> {
        self.open_for(PIN_LIFETIME)
    }

    fn open_for(&self, lifetime: Duration) -> Result<PairingWindow> {
        let pin = new_pin()?;
        let mut state = self.state();
        if let Some(minutes) = Self::locked(&state) {
            return Err(ClusterError::Locked { minutes });
        }
        let expires_at_ms = now_ms() + lifetime.as_millis() as i64;
        state.open = Some(Open { pin: pin.clone(), until: Instant::now() + lifetime, expires_at_ms });
        Ok(PairingWindow { pin, expires_at_ms })
    }

    pub fn close(&self) {
        self.state().open = None;
    }

    pub fn window(&self) -> Option<PairingWindow> {
        let state = self.state();
        state.open.as_ref().map(|open| PairingWindow { pin: open.pin.clone(), expires_at_ms: open.expires_at_ms })
    }

    /// Takes the PIN for one attempt. It counts as a failure until it turns out to be none, so
    /// many attempts at once do not get around the limit.
    fn begin(&self) -> Result<(String, Instant), Answer<()>> {
        let mut state = self.state();
        if let Some(minutes) = Self::locked(&state) {
            return Err(Answer::Locked { minutes });
        }
        let pin = state.open.as_ref().map(|open| open.pin.clone()).ok_or(Answer::NotPairing)?;
        let now = Instant::now();
        state.failures.push_back(now);
        Ok((pin, now))
    }

    /// Uses up the PIN. False if that has happened already.
    fn succeed(&self, pin: &str, attempt: Instant) -> bool {
        let mut state = self.state();
        if state.open.take_if(|open| open.pin == pin).is_none() {
            return false;
        }
        if let Some(index) = state.failures.iter().position(|at| *at == attempt) {
            state.failures.remove(index);
        }
        true
    }

    /// Answers a computer that wants to pair. `ours` and `theirs` are the certificates of this
    /// connection.
    pub async fn host(
        &self,
        stream: &mut (impl AsyncRead + AsyncWrite + Unpin),
        name: &str,
        port: u16,
        ours: &str,
        theirs: &str,
    ) -> Result<Partner> {
        let work = async {
            let hello: Hello = receive(stream).await?;
            let (pin, attempt) = match self.begin() {
                Ok(started) => started,
                Err(refusal) => {
                    let error = refusal_error(&refusal);
                    send(stream, &refusal).await?;
                    return Err(error);
                }
            };
            let (password, guest_id, host_id) = parties(&pin, theirs, ours);
            let (exchange, share) = Spake2::<Ed25519Group>::start_b(&password, &guest_id, &host_id);
            let reply = Hello { name: name.to_owned(), port, share: hex::encode(&share) };
            let keys = Keys::new(exchange, &hello, &reply, &hello.share, theirs, ours)?;
            send(stream, &Answer::Ok(reply)).await?;
            let proof: Proof = receive(stream).await?;
            if !keys.verify("guest", &proof) {
                send(stream, &Answer::<Proof>::WrongPin).await?;
                return Err(ClusterError::WrongPin);
            }
            if !self.succeed(&pin, attempt) {
                send(stream, &Answer::<Proof>::NotPairing).await?;
                return Err(ClusterError::NotPairing);
            }
            send(stream, &Answer::Ok(keys.proof("host"))).await?;
            Ok(Partner { fingerprint: theirs.to_owned(), name: clean_name(&hello.name), port: hello.port })
        };
        tokio::time::timeout(TIMEOUT, work).await.unwrap_or_else(|_| Err(timed_out()))
    }
}

/// Pairs with the computer at `host:port` that shows `pin`.
pub async fn join(address: &str, pin: &str, identity: &Identity, name: &str, port: u16) -> Result<Partner> {
    let pin: String = pin.chars().filter(|c| !matches!(c, ' ' | '-')).collect();
    if pin.len() != 6 || !pin.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ClusterError::Invalid("a PIN has six digits".into()));
    }
    // Any certificate will do here. SPAKE2 proves that it belongs to whoever shows the PIN.
    let config = tls::client_config(identity, Arc::new(|_| true), tls::PAIRING)?;
    let mut stream = tls::connect(address, config).await?;
    let theirs = stream.get_ref().1.peer_certificates().and_then(|chain| chain.first()).map(fingerprint_of);
    let theirs = theirs.ok_or_else(|| ClusterError::Pairing("the other computer has no certificate".into()))?;
    if theirs == identity.fingerprint {
        return Err(ClusterError::Invalid("this is the address of this computer".into()));
    }
    guest(&mut stream, &pin, name, port, &identity.fingerprint, &theirs).await
}

async fn guest(
    stream: &mut (impl AsyncRead + AsyncWrite + Unpin),
    pin: &str,
    name: &str,
    port: u16,
    ours: &str,
    theirs: &str,
) -> Result<Partner> {
    let work = async {
        let (password, guest_id, host_id) = parties(pin, ours, theirs);
        let (exchange, share) = Spake2::<Ed25519Group>::start_a(&password, &guest_id, &host_id);
        let hello = Hello { name: name.to_owned(), port, share: hex::encode(&share) };
        send(stream, &hello).await?;
        let reply: Hello = accepted(receive(stream).await?)?;
        let keys = Keys::new(exchange, &hello, &reply, &reply.share, ours, theirs)?;
        send(stream, &keys.proof("guest")).await?;
        let proof: Proof = accepted(receive(stream).await?)?;
        if !keys.verify("host", &proof) {
            return Err(ClusterError::WrongPin);
        }
        Ok(Partner { fingerprint: theirs.to_owned(), name: clean_name(&reply.name), port: reply.port })
    };
    tokio::time::timeout(TIMEOUT, work).await.unwrap_or_else(|_| Err(timed_out()))
}

fn timed_out() -> ClusterError {
    ClusterError::Pairing("the other computer does not answer".into())
}

fn refusal_error<T>(answer: &Answer<T>) -> ClusterError {
    match answer {
        Answer::Locked { minutes } => ClusterError::Locked { minutes: *minutes },
        Answer::NotPairing => ClusterError::NotPairing,
        Answer::Ok(_) | Answer::WrongPin => ClusterError::WrongPin,
    }
}

fn accepted<T>(answer: Answer<T>) -> Result<T> {
    match answer {
        Answer::Ok(value) => Ok(value),
        other => Err(refusal_error(&other)),
    }
}

fn parties(pin: &str, guest: &str, host: &str) -> (Password, spake2::Identity, spake2::Identity) {
    let id =
        |role: &str, fingerprint: &str| spake2::Identity::new(format!("pengby-pair/1 {role} {fingerprint}").as_bytes());
    (Password::new(pin), id("guest", guest), id("host", host))
}

/// The shared key, and everything that was said. Both sides must agree on all of it.
struct Keys {
    key: Vec<u8>,
    transcript: [u8; 32],
}

impl Keys {
    fn new(
        exchange: Spake2<Ed25519Group>,
        hello: &Hello,
        reply: &Hello,
        their_share: &str,
        guest: &str,
        host: &str,
    ) -> Result<Self> {
        let malformed = |_| ClusterError::Pairing("the other computer sent an invalid message".into());
        let share = hex::decode(their_share).map_err(|e| malformed(e.to_string()))?;
        let key = exchange.finish(&share).map_err(|e| malformed(format!("{e:?}")))?;
        let said = serde_json::to_vec(&(guest, host, hello, reply)).expect("the messages are plain data");
        Ok(Self { key, transcript: Sha256::digest(said).into() })
    }

    fn mac(&self, role: &str) -> Hmac<Sha256> {
        let mut mac = Hmac::<Sha256>::new_from_slice(&self.key).expect("HMAC takes keys of any length");
        mac.update(role.as_bytes());
        mac.update(&self.transcript);
        mac
    }

    fn proof(&self, role: &str) -> Proof {
        Proof { proof: hex::encode(self.mac(role).finalize().into_bytes()) }
    }

    fn verify(&self, role: &str, proof: &Proof) -> bool {
        // This comparison takes the same time for all wrong proofs.
        hex::decode(&proof.proof).is_ok_and(|proof| self.mac(role).verify_slice(&proof).is_ok())
    }
}

fn broken(error: std::io::Error) -> ClusterError {
    ClusterError::Pairing(format!("the connection broke: {error}"))
}

async fn send(stream: &mut (impl AsyncWrite + Unpin), message: &impl Serialize) -> Result<()> {
    let bytes = serde_json::to_vec(message).expect("the messages are plain data");
    stream.write_u32(bytes.len() as u32).await.map_err(broken)?;
    stream.write_all(&bytes).await.map_err(broken)?;
    stream.flush().await.map_err(broken)
}

async fn receive<T: DeserializeOwned>(stream: &mut (impl AsyncRead + Unpin)) -> Result<T> {
    let size = stream.read_u32().await.map_err(broken)?;
    if size > MAX_MESSAGE {
        return Err(ClusterError::Pairing("the other computer sent too much".into()));
    }
    let mut bytes = vec![0; size as usize];
    stream.read_exact(&mut bytes).await.map_err(broken)?;
    serde_json::from_slice(&bytes)
        .map_err(|_| ClusterError::Pairing("the other computer speaks another protocol".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GUEST: &str = "guest-certificate";
    const HOST: &str = "host-certificate";

    /// Runs one attempt and returns what each side makes of it, and every byte that was sent.
    async fn attempt(desk: &PairingDesk, pin: &str, seen_by_host: &str) -> (Result<Partner>, Result<Partner>, Vec<u8>) {
        let (guest_end, mut near) = tokio::io::duplex(1 << 16);
        let (mut far, host_end) = tokio::io::duplex(1 << 16);
        let (mut guest_end, mut host_end) = (guest_end, host_end);
        let wire = Arc::new(Mutex::new(Vec::new()));
        let log = wire.clone();
        let relay = tokio::spawn(async move {
            let (mut a, mut b) = ([0; 1024], [0; 1024]);
            loop {
                let (from_guest, bytes) = tokio::select! {
                    n = near.read(&mut a) => (true, a[..n.unwrap_or(0)].to_vec()),
                    n = far.read(&mut b) => (false, b[..n.unwrap_or(0)].to_vec()),
                };
                if bytes.is_empty() {
                    return;
                }
                log.lock().unwrap().extend(&bytes);
                let _ = if from_guest { far.write_all(&bytes).await } else { near.write_all(&bytes).await };
            }
        });
        let (joined, hosted) = tokio::join!(
            guest(&mut guest_end, pin, "laptop", 1, GUEST, HOST),
            desk.host(&mut host_end, "studio", 2, HOST, seen_by_host),
        );
        drop((guest_end, host_end));
        relay.await.unwrap();
        let wire = wire.lock().unwrap().clone();
        (joined, hosted, wire)
    }

    fn other(pin: &str) -> String {
        format!("{:06}", (pin.parse::<u32>().unwrap() + 1) % 1_000_000)
    }

    #[tokio::test]
    async fn the_right_pin_works_once_and_is_never_sent() {
        let desk = PairingDesk::default();
        let window = desk.open().unwrap();
        assert_eq!(desk.window(), Some(window.clone()));
        let (joined, hosted, wire) = attempt(&desk, &window.pin, GUEST).await;
        let partner =
            |fingerprint: &str, name: &str, port| Partner { fingerprint: fingerprint.into(), name: name.into(), port };
        assert_eq!(joined.unwrap(), partner(HOST, "studio", 2));
        assert_eq!(hosted.unwrap(), partner(GUEST, "laptop", 1));
        assert!(!wire.windows(6).any(|bytes| bytes == window.pin.as_bytes()));
        assert_eq!(desk.window(), None);
        let (again, _, _) = attempt(&desk, &window.pin, GUEST).await;
        assert!(matches!(again, Err(ClusterError::NotPairing)));
        assert!(desk.state().failures.is_empty());
    }

    #[tokio::test]
    async fn a_wrong_pin_fails_on_both_sides_and_ten_of_them_lock_pairing() {
        let desk = PairingDesk::default();
        let window = desk.open().unwrap();
        for _ in 0..MAX_FAILURES {
            let (joined, hosted, _) = attempt(&desk, &other(&window.pin), GUEST).await;
            assert!(matches!(joined, Err(ClusterError::WrongPin)));
            assert!(matches!(hosted, Err(ClusterError::WrongPin)));
        }
        // From now on the right one does not help either, nor does a new one.
        let (joined, _, _) = attempt(&desk, &window.pin, GUEST).await;
        assert!(matches!(joined, Err(ClusterError::Locked { minutes: 60 })));
        assert!(matches!(desk.open(), Err(ClusterError::Locked { .. })));
    }

    #[tokio::test]
    async fn someone_in_the_middle_with_another_certificate_gets_nothing() {
        let desk = PairingDesk::default();
        let window = desk.open().unwrap();
        let (joined, hosted, _) = attempt(&desk, &window.pin, "certificate-of-the-one-in-the-middle").await;
        assert!(matches!((joined, hosted), (Err(ClusterError::WrongPin), Err(ClusterError::WrongPin))));
        assert!(desk.window().is_some());
    }

    #[tokio::test]
    async fn an_abandoned_attempt_counts_and_an_old_pin_is_worthless() {
        let desk = PairingDesk::default();
        desk.open().unwrap();
        let (mut near, mut far) = tokio::io::duplex(1 << 16);
        let hello = Hello {
            name: "x".into(),
            port: 1,
            share: hex::encode(
                Spake2::<Ed25519Group>::start_a(
                    &parties("1", GUEST, HOST).0,
                    &parties("1", GUEST, HOST).1,
                    &parties("1", GUEST, HOST).2,
                )
                .1,
            ),
        };
        send(&mut near, &hello).await.unwrap();
        let leave = async {
            let _: Answer<Hello> = receive(&mut near).await.unwrap();
            drop(near);
        };
        let (hosted, ()) = tokio::join!(desk.host(&mut far, "studio", 2, HOST, GUEST), leave);
        assert!(hosted.is_err());
        assert_eq!(desk.state().failures.len(), 1);

        let window = desk.open_for(Duration::from_millis(20)).unwrap();
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(desk.window(), None);
        let (late, _, _) = attempt(&desk, &window.pin, GUEST).await;
        assert!(matches!(late, Err(ClusterError::NotPairing)));
    }

    #[test]
    fn pins_have_six_digits() {
        for _ in 0..1000 {
            let pin = new_pin().unwrap();
            assert!(pin.len() == 6 && pin.bytes().all(|b| b.is_ascii_digit()));
        }
    }
}
