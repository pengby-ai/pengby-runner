//! The certificate and key that a computer is known by in its cluster.

use crate::{ClusterError, Result, at, private_dir, write_private};
use rcgen::{CertificateParams, DnType, KeyPair, PKCS_ED25519};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use sha2::{Digest, Sha256};
use std::path::Path;

const CERTIFICATE: &str = "node.crt";
const KEY: &str = "node.key";

pub struct Identity {
    /// Hex SHA-256 of the certificate. Peers pin this.
    pub fingerprint: String,
    pub(crate) certificate: CertificateDer<'static>,
    pub(crate) key: PrivateKeyDer<'static>,
}

impl Clone for Identity {
    fn clone(&self) -> Self {
        Self { fingerprint: self.fingerprint.clone(), certificate: self.certificate.clone(), key: self.key.clone_key() }
    }
}

/// The hex SHA-256 of a certificate.
pub fn fingerprint_of(certificate: &CertificateDer<'_>) -> String {
    hex::encode(Sha256::digest(certificate))
}

/// A short name for a node. It follows from the certificate, so nobody can claim another's.
pub fn node_id_of(fingerprint: &str) -> String {
    fingerprint.chars().take(16).collect()
}

impl Identity {
    /// Reads the identity in `dir`, or makes a new one. Peers do not recognize a new one, so a
    /// damaged identity is an error and is never replaced silently.
    pub fn load_or_create(dir: &Path) -> Result<Self> {
        private_dir(dir)?;
        let (certificate_path, key_path) = (dir.join(CERTIFICATE), dir.join(KEY));
        if !certificate_path.exists() && !key_path.exists() {
            let failed = |e: rcgen::Error| ClusterError::Identity(e.to_string());
            let key = KeyPair::generate_for(&PKCS_ED25519).map_err(failed)?;
            let mut params = CertificateParams::new(vec!["node.pengby-runner.internal".to_owned()]).map_err(failed)?;
            params.distinguished_name.push(DnType::CommonName, "Pengby Model Runner node");
            let certificate = params.self_signed(&key).map_err(failed)?;
            write_private(&key_path, key.serialize_pem().as_bytes())?;
            write_private(&certificate_path, certificate.pem().as_bytes())?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600)).map_err(at(&key_path))?;
        }
        let read = |path: &Path| std::fs::read(path).map_err(at(path));
        let damaged =
            |path: &Path, e: &dyn std::fmt::Display| ClusterError::Identity(format!("{}: {e}", path.display()));
        let certificate = CertificateDer::from_pem_slice(&read(&certificate_path)?);
        let certificate = certificate.map_err(|e| damaged(&certificate_path, &e))?;
        let key = PrivateKeyDer::from_pem_slice(&read(&key_path)?).map_err(|e| damaged(&key_path, &e))?;
        Ok(Self { fingerprint: fingerprint_of(&certificate), certificate, key })
    }

    pub fn node_id(&self) -> String {
        node_id_of(&self.fingerprint)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_identity_is_made_once_and_kept_private() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("cluster");
        let first = Identity::load_or_create(&home).unwrap();
        assert_eq!((first.fingerprint.len(), first.node_id().len()), (64, 16));
        assert_eq!(Identity::load_or_create(&home).unwrap().fingerprint, first.fingerprint);
        assert_ne!(Identity::load_or_create(&dir.path().join("other")).unwrap().fingerprint, first.fingerprint);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
            assert_eq!((mode(&home), mode(&home.join(KEY))), (0o700, 0o600));
        }
        std::fs::write(home.join(KEY), "not a key").unwrap();
        assert!(matches!(Identity::load_or_create(&home), Err(ClusterError::Identity(_))));
        std::fs::remove_file(home.join(KEY)).unwrap();
        assert!(Identity::load_or_create(&home).is_err());
    }
}
