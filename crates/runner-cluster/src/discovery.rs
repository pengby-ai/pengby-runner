//! Finds other runners in the local network through multicast DNS.
//!
//! What it finds is only a hint. Anyone in the network can announce anything, so a computer
//! still has to be paired before it is trusted.

use crate::trust::clean_name;
use crate::{ClusterError, Result};
use mdns_sd::{IfKind, ServiceDaemon, ServiceEvent, ServiceInfo};
use std::collections::BTreeMap;
use std::net::{IpAddr, SocketAddr, SocketAddrV4};
use std::sync::{Arc, Mutex, PoisonError};

const SERVICE: &str = "_pengby-runner._tcp.local.";
/// Anyone can announce any number of computers.
const MAX_FOUND: usize = 256;
/// An entry of an announcement has room for 255 bytes, including its key.
const MAX_NAME_BYTES: usize = 200;
/// Computers with containers or virtual machines can have many more addresses.
const MAX_OWN_ADDRESSES: usize = 8;

/// How good an address is, from 0 for the best. Two Macs that are joined by a Thunderbolt cable
/// give themselves link-local addresses, and no other way between them is as fast.
pub(crate) fn rank(ip: &IpAddr) -> u8 {
    match ip {
        ip if ip.is_loopback() => 4,
        IpAddr::V4(ip) if ip.is_link_local() => 0,
        IpAddr::V4(ip) if ip.is_private() => 1,
        IpAddr::V4(_) => 2,
        IpAddr::V6(_) => 3,
    }
}

/// The same for `host:port`. Nobody knows what is behind a name.
pub(crate) fn rank_of(address: &str) -> u8 {
    address.parse::<SocketAddr>().map_or(2, |address| rank(&address.ip()))
}

/// Where this computer can be reached if it listens at all of its addresses, best first.
pub(crate) fn own_addresses(listen: SocketAddr) -> Vec<String> {
    if !listen.ip().is_unspecified() {
        return Vec::new();
    }
    let found = if_addrs::get_if_addrs().unwrap_or_default();
    let mut ips: Vec<IpAddr> = found.iter().map(if_addrs::Interface::ip).collect();
    ips.retain(|ip| ip.is_ipv4() && !ip.is_loopback() && is_routable(ip));
    ips.sort_by_key(|ip| (rank(ip), *ip));
    ips.dedup();
    ips.truncate(MAX_OWN_ADDRESSES);
    ips.into_iter().map(|ip| SocketAddr::new(ip, listen.port()).to_string()).collect()
}

/// The addresses that a peer says it has, without those that cannot be right.
pub(crate) fn plausible(addresses: &[String]) -> Vec<String> {
    let valid = |address: &&String| {
        address.parse::<SocketAddrV4>().is_ok_and(|address| {
            let ip = address.ip();
            address.port() > 0 && !(ip.is_loopback() || ip.is_unspecified() || ip.is_multicast() || ip.is_broadcast())
        })
    };
    addresses.iter().filter(valid).take(MAX_OWN_ADDRESSES).cloned().collect()
}

/// The start of a name that fits into an announcement.
fn announced(name: &str) -> String {
    let mut name = clean_name(name);
    while name.len() > MAX_NAME_BYTES {
        name.pop();
    }
    name
}

#[derive(Debug, Clone, PartialEq)]
pub struct Found {
    pub node_id: String,
    pub name: String,
    /// Best first.
    pub addresses: Vec<String>,
}

pub struct Discovery {
    daemon: ServiceDaemon,
    found: Arc<Mutex<BTreeMap<String, Found>>>,
}

impl Discovery {
    /// Announces this computer, and looks for others until this is dropped. If `listen` is only
    /// reachable on this computer, so is the announcement.
    pub fn start(node_id: &str, name: &str, listen: SocketAddr) -> Result<Self> {
        let failed = |e: mdns_sd::Error| ClusterError::Invalid(format!("could not search the network: {e}"));
        let daemon = ServiceDaemon::new().map_err(failed)?;
        if listen.ip().is_loopback() {
            daemon.disable_interface(IfKind::All).map_err(failed)?;
            daemon.enable_interface(vec![IfKind::LoopbackV4, IfKind::LoopbackV6]).map_err(failed)?;
        }
        let host = format!("pengby-{node_id}.local.");
        let name = announced(name);
        let properties = [("id", node_id), ("name", name.as_str()), ("v", "1")];
        let fixed = if listen.ip().is_unspecified() { String::new() } else { listen.ip().to_string() };
        let mut service = ServiceInfo::new(SERVICE, node_id, &host, fixed.as_str(), listen.port(), &properties[..])
            .map_err(failed)?;
        if listen.ip().is_unspecified() {
            service = service.enable_addr_auto();
        }
        daemon.register(service).map_err(failed)?;
        let events = daemon.browse(SERVICE).map_err(failed)?;
        let found = Arc::new(Mutex::new(BTreeMap::new()));
        let (seen, own_id) = (found.clone(), node_id.to_owned());
        tokio::spawn(async move {
            while let Ok(event) = events.recv_async().await {
                let mut seen = seen.lock().unwrap_or_else(PoisonError::into_inner);
                match event {
                    ServiceEvent::ServiceResolved(service) => {
                        let id = service.get_property_val_str("id").unwrap_or_default();
                        let valid = id.len() == 16 && id.bytes().all(|b| b.is_ascii_hexdigit());
                        let mut ips: Vec<IpAddr> = service.get_addresses().iter().map(|ip| ip.to_ip_addr()).collect();
                        ips.retain(is_routable);
                        ips.sort_by_key(|ip| (rank(ip), *ip));
                        if !valid
                            || id == own_id
                            || ips.is_empty()
                            || (seen.len() >= MAX_FOUND && !seen.contains_key(id))
                        {
                            continue;
                        }
                        let found = Found {
                            node_id: id.to_owned(),
                            name: clean_name(service.get_property_val_str("name").unwrap_or_default()),
                            addresses: ips
                                .iter()
                                .map(|ip| SocketAddr::new(*ip, service.get_port()).to_string())
                                .collect(),
                        };
                        seen.insert(id.to_owned(), found);
                    }
                    ServiceEvent::ServiceRemoved(_, name) => {
                        let id = name.split('.').next().unwrap_or_default();
                        seen.remove(id);
                    }
                    _ => {}
                }
            }
        });
        Ok(Self { daemon, found })
    }

    pub fn found(&self) -> Vec<Found> {
        self.found.lock().unwrap_or_else(PoisonError::into_inner).values().cloned().collect()
    }
}

/// Link-local IPv6 addresses only work together with the name of a network interface.
fn is_routable(ip: &IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => !ip.is_unspecified(),
        IpAddr::V6(ip) => !ip.is_unspecified() && !ip.is_unicast_link_local(),
    }
}

impl Drop for Discovery {
    fn drop(&mut self) {
        // Tells the others that this computer is gone, and ends the search.
        let _ = self.daemon.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn a_thunderbolt_cable_is_the_best_way_and_loopback_the_last() {
        let sorted = [
            "169.254.9.1",
            "10.0.0.7",
            "172.16.4.4",
            "192.168.1.20",
            "100.64.0.3",
            "172.32.0.1",
            "203.0.113.5",
            "2001:db8::1",
            "127.0.0.1",
            "::1",
        ];
        let mut ips: Vec<IpAddr> = sorted.iter().rev().map(|ip| ip.parse().unwrap()).collect();
        ips.sort_by_key(|ip| (rank(ip), *ip));
        assert_eq!(ips.iter().map(IpAddr::to_string).collect::<Vec<_>>(), sorted);
        let ranks = ["169.254.0.1:1", "10.1.1.1:1", "studio.local:1", "[2001:db8::1]:1", "127.0.0.1:1"].map(rank_of);
        assert_eq!(ranks, [0, 1, 2, 3, 4]);
    }

    #[test]
    fn a_computer_that_listens_everywhere_names_its_addresses() {
        let own = own_addresses(SocketAddr::from(([0, 0, 0, 0], 11441)));
        assert!(own.len() <= MAX_OWN_ADDRESSES && own.is_sorted_by_key(|address| rank_of(address)), "{own:?}");
        assert_eq!(plausible(&own), own);
        assert!(own_addresses(SocketAddr::from(([10, 0, 0, 1], 11441))).is_empty());
        let nonsense =
            ["127.0.0.1:1", "0.0.0.0:1", "10.0.0.1:0", "255.255.255.255:9", "224.0.0.1:9", "host:1", "[::1]:1"];
        assert!(plausible(&nonsense.map(str::to_owned)).is_empty());
        assert_eq!(plausible(&vec!["10.0.0.1:9".to_owned(); 50]).len(), MAX_OWN_ADDRESSES);
    }

    #[tokio::test]
    async fn names_in_any_language_are_announced() {
        let start =
            |id: &str, name: &str, port| Discovery::start(id, name, SocketAddr::from(([127, 0, 0, 1], port))).unwrap();
        let names = ["robin\u{2019}s Mac Studio".to_owned(), "\u{1F5A5}".repeat(100)];
        let a = start("00000000000000ca", &names[0], 40003);
        let b = start("00000000000000cb", &names[1], 40004);
        let sees = |list: Vec<Found>, id: &str| list.into_iter().find(|found| found.node_id == id);
        for _ in 0..200 {
            if let (Some(b), Some(a)) = (sees(a.found(), "00000000000000cb"), sees(b.found(), "00000000000000ca")) {
                assert_eq!((a.name, b.name), (names[0].clone(), "\u{1F5A5}".repeat(50)));
                return;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("they did not find each other within ten seconds: {:?} {:?}", a.found(), b.found());
    }

    #[tokio::test]
    async fn two_runners_find_each_other_but_not_themselves() {
        let start =
            |id: &str, name: &str, port| Discovery::start(id, name, SocketAddr::from(([127, 0, 0, 1], port))).unwrap();
        let a = start("00000000000000aa", "studio", 40001);
        let b = start("00000000000000bb", "laptop", 40002);
        let sees = |list: Vec<Found>, id: &str| list.into_iter().find(|found| found.node_id == id);
        for _ in 0..200 {
            if let (Some(b), Some(a)) = (sees(a.found(), "00000000000000bb"), sees(b.found(), "00000000000000aa")) {
                assert_eq!((b.name.as_str(), a.name.as_str()), ("laptop", "studio"));
                assert!(b.addresses.iter().any(|address| address == "127.0.0.1:40002"), "{:?}", b.addresses);
                return;
            }
            assert!(sees(a.found(), "00000000000000aa").is_none());
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("they did not find each other within ten seconds: {:?} {:?}", a.found(), b.found());
    }
}
