//! The list of computers that belong to the cluster, and where models should run.

use crate::identity::node_id_of;
use crate::{ClusterError, Result, at, now_ms, private_dir, write_private};
use runner_protocol::manage::Placement;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{PoisonError, RwLock};

const FILE: &str = "peers.json";
/// More than a few addresses for one computer are of no use.
const MAX_ADDRESSES: usize = 6;
/// A peer that introduces more computers than this is broken, or worse.
const MAX_PEERS: usize = 256;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrustedPeer {
    pub fingerprint: String,
    pub name: String,
    /// Where it was reachable, best first. A wrong address does no harm, since whoever answers
    /// there needs the right certificate.
    pub addresses: Vec<String>,
    pub added_at_ms: i64,
    /// The peer that vouched for it. `None` if a person typed the PIN.
    #[serde(default)]
    pub introduced_by: Option<String>,
}

impl TrustedPeer {
    pub fn node_id(&self) -> String {
        node_id_of(&self.fingerprint)
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct Contents {
    /// Whether this computer takes part at all.
    enabled: bool,
    peers: Vec<TrustedPeer>,
    /// Computers that were removed here. Introductions cannot bring them back.
    removed: Vec<String>,
    placements: BTreeMap<String, Placement>,
}

pub struct TrustStore {
    path: PathBuf,
    contents: RwLock<Contents>,
}

/// Names come from other computers and are shown in terminals and web pages.
pub(crate) fn clean_name(name: &str) -> String {
    let name: String = name.chars().filter(|c| !c.is_control()).take(64).collect();
    let name = name.trim();
    if name.is_empty() { "unnamed".to_owned() } else { name.to_owned() }
}

/// The character on a keyboard that stands for a typographic one.
fn typed(c: char) -> char {
    match c {
        '\u{2018}'..='\u{201b}' | '\u{2032}' | '\u{02bc}' => '\'',
        '\u{201c}'..='\u{201f}' | '\u{2033}' => '"',
        '\u{2010}'..='\u{2015}' | '\u{2212}' => '-',
        '\u{a0}' | '\u{2000}'..='\u{200a}' | '\u{202f}' | '\u{3000}' => ' ',
        other => other,
    }
}

/// A name for places that only take ASCII, such as HTTP headers. Macs put a curly apostrophe
/// into their names, as in `robin’s Mac Studio`. The result is never empty.
pub fn ascii_name(name: &str) -> String {
    // Marks on top of other letters come after them, so the letter is still there.
    let marks = '\u{300}'..='\u{36f}';
    let plain = |c: char| if c.is_ascii() { c } else { '?' };
    let name: String = clean_name(name).chars().filter(|c| !marks.contains(c)).map(typed).map(plain).collect();
    clean_name(&name)
}

/// Whether two names are the same to someone who types one of them.
pub(crate) fn same_name(a: &str, b: &str) -> bool {
    let typed = |name: &str| name.chars().map(typed).flat_map(char::to_lowercase).collect::<String>();
    typed(a) == typed(b)
}

/// True for `host:port`.
pub(crate) fn is_address(address: &str) -> bool {
    let valid = |(host, port): (&str, &str)| {
        !host.is_empty()
            && port.parse::<u16>().is_ok_and(|port| port > 0)
            && host.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | ':' | '[' | ']' | '%'))
    };
    address.len() < 300 && address.rsplit_once(':').is_some_and(valid)
}

fn is_fingerprint(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl TrustStore {
    pub fn open(dir: &Path) -> Result<Self> {
        private_dir(dir)?;
        let path = dir.join(FILE);
        let contents = match std::fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map_err(|e| ClusterError::Invalid(format!("{} is damaged: {e}", path.display())))?,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Contents::default(),
            Err(error) => return Err(at(&path)(error)),
        };
        Ok(Self { path, contents: RwLock::new(contents) })
    }

    fn read<T>(&self, look: impl FnOnce(&Contents) -> T) -> T {
        look(&self.contents.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// Saves a change before anyone can see it.
    fn change<T>(&self, change: impl FnOnce(&mut Contents) -> T) -> Result<T> {
        let mut contents = self.contents.write().unwrap_or_else(PoisonError::into_inner);
        let mut next = Contents {
            enabled: contents.enabled,
            peers: contents.peers.clone(),
            removed: contents.removed.clone(),
            placements: contents.placements.clone(),
        };
        let result = change(&mut next);
        write_private(&self.path, &serde_json::to_vec_pretty(&next).expect("the list is plain data"))?;
        *contents = next;
        Ok(result)
    }

    pub fn is_enabled(&self) -> bool {
        self.read(|contents| contents.enabled)
    }

    pub fn set_enabled(&self, enabled: bool) -> Result<()> {
        if self.is_enabled() == enabled {
            return Ok(());
        }
        self.change(|contents| contents.enabled = enabled)
    }

    pub fn trusts(&self, fingerprint: &str) -> bool {
        self.read(|contents| contents.peers.iter().any(|peer| peer.fingerprint == fingerprint))
    }

    pub fn peers(&self) -> Vec<TrustedPeer> {
        self.read(|contents| contents.peers.clone())
    }

    /// Finds a peer by its id, the start of its id, or its name.
    pub fn find(&self, name: &str) -> Result<TrustedPeer> {
        let unknown = || ClusterError::UnknownPeer(name.to_owned());
        self.read(|contents| {
            if let Some(peer) = contents.peers.iter().find(|peer| peer.node_id() == name) {
                return Ok(peer.clone());
            }
            let matches = |peer: &&TrustedPeer| {
                same_name(&peer.name, name) || (name.len() >= 4 && peer.fingerprint.starts_with(name))
            };
            let mut found = contents.peers.iter().filter(matches);
            let first = found.next().ok_or_else(unknown)?;
            match found.next() {
                Some(_) => {
                    Err(ClusterError::Invalid(format!("several computers are called `{name}`; use the node id")))
                }
                None => Ok(first.clone()),
            }
        })
    }

    /// Adds a computer after a person has paired it, also if it was removed before.
    pub fn add(&self, fingerprint: &str, name: &str, address: &str) -> Result<TrustedPeer> {
        self.change(|contents| {
            contents.removed.retain(|removed| removed != fingerprint);
            contents.peers.retain(|peer| peer.fingerprint != fingerprint);
            let peer = TrustedPeer {
                fingerprint: fingerprint.to_owned(),
                name: clean_name(name),
                addresses: vec![address.to_owned()],
                added_at_ms: now_ms(),
                introduced_by: None,
            };
            contents.peers.push(peer.clone());
            peer
        })
    }

    /// Adds a computer that a trusted one knows. Returns false if there is nothing to add.
    pub fn introduce(&self, by: &TrustedPeer, fingerprint: &str, name: &str, addresses: &[String]) -> Result<bool> {
        let known = self.read(|contents| {
            contents.removed.iter().any(|removed| removed == fingerprint)
                || contents.peers.iter().any(|peer| peer.fingerprint == fingerprint)
                || contents.peers.len() >= MAX_PEERS
        });
        let addresses: Vec<String> = addresses.iter().filter(|a| is_address(a)).take(MAX_ADDRESSES).cloned().collect();
        if known || !is_fingerprint(fingerprint) || addresses.is_empty() {
            return Ok(false);
        }
        self.change(|contents| {
            contents.peers.push(TrustedPeer {
                fingerprint: fingerprint.to_owned(),
                name: clean_name(name),
                addresses,
                added_at_ms: now_ms(),
                introduced_by: Some(by.node_id()),
            });
        })?;
        Ok(true)
    }

    /// Remembers what a peer is called and where it is. An address that `works` is tried first
    /// from now on. Writes only if something is new.
    pub fn note(&self, fingerprint: &str, name: &str, address: &str, works: bool) -> Result<()> {
        let name = clean_name(name);
        let same = |peer: &TrustedPeer| {
            let known = peer.addresses.iter().position(|a| a == address);
            peer.fingerprint != fingerprint
                || (peer.name == name && known.is_some_and(|position| !works || position == 0))
        };
        if !is_address(address) {
            return Ok(());
        }
        if self.read(|contents| contents.peers.iter().all(same)) {
            return Ok(());
        }
        self.change(|contents| {
            if let Some(peer) = contents.peers.iter_mut().find(|peer| peer.fingerprint == fingerprint) {
                peer.name = name;
                if works {
                    peer.addresses.retain(|known| known != address);
                    peer.addresses.insert(0, address.to_owned());
                    peer.addresses.truncate(MAX_ADDRESSES);
                } else if !peer.addresses.iter().any(|known| known == address) {
                    // The one that has not worked for longest makes room.
                    peer.addresses.truncate(MAX_ADDRESSES - 1);
                    peer.addresses.push(address.to_owned());
                }
            }
        })
    }

    pub fn remove(&self, fingerprint: &str) -> Result<()> {
        self.change(|contents| {
            contents.peers.retain(|peer| peer.fingerprint != fingerprint);
            if !contents.removed.iter().any(|removed| removed == fingerprint) {
                contents.removed.push(fingerprint.to_owned());
            }
        })
    }

    pub fn placements(&self) -> BTreeMap<String, Placement> {
        self.read(|contents| contents.placements.clone())
    }

    pub fn placement(&self, model: &str) -> Placement {
        self.read(|contents| contents.placements.get(&model.to_ascii_lowercase()).copied().unwrap_or_default())
    }

    pub fn set_placement(&self, model: &str, placement: Placement) -> Result<()> {
        let model = model.to_ascii_lowercase();
        self.change(|contents| match placement {
            Placement::Auto => drop(contents.placements.remove(&model)),
            other => drop(contents.placements.insert(model, other)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runner_protocol::manage::SplitKind;

    fn print(c: char) -> String {
        c.to_string().repeat(64)
    }

    #[test]
    fn peers_are_found_by_name_or_id_and_survive_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let store = TrustStore::open(dir.path()).unwrap();
        store.add(&print('a'), "Studio\u{1b}[31m", "10.0.0.2:11441").unwrap();
        store.add(&print('b'), "mini", "10.0.0.3:11441").unwrap();
        store.set_placement("Qwen3:8B", Placement::Split { mode: SplitKind::Pipeline }).unwrap();
        let store = TrustStore::open(dir.path()).unwrap();
        assert!(store.trusts(&print('a')) && !store.trusts(&print('c')));
        assert_eq!(store.find("MINI").unwrap().fingerprint, print('b'));
        assert_eq!(store.find("aaaaaa").unwrap().name, "Studio[31m");
        assert!(matches!(store.find("aa"), Err(ClusterError::UnknownPeer(_))));
        assert_eq!(store.placement("qwen3:8b"), Placement::Split { mode: SplitKind::Pipeline });
        store.set_placement("qwen3:8b", Placement::Auto).unwrap();
        assert!(store.placements().is_empty());
        store.add(&print('c'), "mini", "10.0.0.4:11441").unwrap();
        assert!(store.find("mini").unwrap_err().to_string().contains("several"));
    }

    #[test]
    fn names_with_typographic_characters_are_kept_and_can_be_typed() {
        let dir = tempfile::tempdir().unwrap();
        let store = TrustStore::open(dir.path()).unwrap();
        store.add(&print('a'), "robin\u{2019}s Mac Studio", "10.0.0.2:11441").unwrap();
        store.add(&print('b'), "\u{4e66}\u{623f}", "10.0.0.3:11441").unwrap();
        store.add(&print('c'), "\u{5ba2}\u{5385}", "10.0.0.4:11441").unwrap();
        let store = TrustStore::open(dir.path()).unwrap();
        for typed in ["robin\u{2019}s Mac Studio", "robin's mac studio", "Robin\u{2018}s Mac\u{a0}Studio"] {
            assert_eq!(store.find(typed).unwrap().name, "robin\u{2019}s Mac Studio");
        }
        // They look the same in a header, but they are not.
        assert_eq!(ascii_name("\u{4e66}\u{623f}"), ascii_name("\u{5ba2}\u{5385}"));
        assert_eq!(store.find("\u{4e66}\u{623f}").unwrap().fingerprint, print('b'));
        assert!(store.find("??").is_err());
    }

    #[test]
    fn a_name_always_has_an_ascii_form() {
        for (name, expected) in [
            ("studio", "studio"),
            ("robin\u{2019}s \u{201c}big\u{201d} Mac \u{2013} 2\u{2014}1", "robin's \"big\" Mac - 2-1"),
            ("Zoe\u{308}", "Zoe"),
            ("Zo\u{eb}", "Zo?"),
            ("a\r\nx-evil: 1\u{7f}\u{85}", "ax-evil: 1"),
            ("\u{1F5A5}", "?"),
            ("\u{301}", "unnamed"),
            ("\u{3000}\u{3000}", "unnamed"),
            ("", "unnamed"),
        ] {
            assert_eq!(ascii_name(name), expected, "{name:?}");
        }
    }

    #[test]
    fn a_removed_peer_only_returns_with_a_pin() {
        let dir = tempfile::tempdir().unwrap();
        let store = TrustStore::open(dir.path()).unwrap();
        let friend = store.add(&print('a'), "friend", "h:1").unwrap();
        let addresses = ["10.0.0.9:11441".to_owned()];
        assert!(store.introduce(&friend, &print('b'), "new", &addresses).unwrap());
        assert_eq!(store.find("new").unwrap().introduced_by, Some(friend.node_id()));
        assert!(!store.introduce(&friend, &print('b'), "again", &addresses).unwrap());
        store.remove(&print('b')).unwrap();
        assert!(!store.introduce(&friend, &print('b'), "new", &addresses).unwrap());
        store.add(&print('b'), "new", "h:2").unwrap();
        assert!(store.trusts(&print('b')));
        // Nonsense from a peer is not stored.
        assert!(!store.introduce(&friend, "zz", "x", &addresses).unwrap());
        assert!(!store.introduce(&friend, &print('d'), "x", &["no port".into(), "a/b:1".into()]).unwrap());
    }

    #[test]
    fn the_last_good_address_comes_first() {
        let dir = tempfile::tempdir().unwrap();
        let store = TrustStore::open(dir.path()).unwrap();
        store.add(&print('a'), "x", "one:1").unwrap();
        store.note(&print('a'), "y", "two:2", false).unwrap();
        assert_eq!(store.find("y").unwrap().addresses, ["one:1", "two:2"]);
        store.note(&print('a'), "y", "two:2", true).unwrap();
        store.note(&print('a'), "y", "not an address", true).unwrap();
        assert_eq!(store.find("y").unwrap().addresses, ["two:2", "one:1"]);
        (3..20).for_each(|n| store.note(&print('a'), "y", &format!("h:{n}"), false).unwrap());
        let addresses = store.find("y").unwrap().addresses;
        assert_eq!((addresses.len(), addresses[0].as_str()), (MAX_ADDRESSES, "two:2"));
    }
}
