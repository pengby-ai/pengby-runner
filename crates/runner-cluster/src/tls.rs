//! TLS 1.3 between runners. Both sides show their certificate, and each checks that it knows
//! the hash of the other one. Names, dates and certificate authorities do not matter.

use crate::identity::{Identity, fingerprint_of};
use crate::{ClusterError, Result};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::client::{ClientConfig, Resumption};
use rustls::crypto::{CryptoProvider, WebPkiSupportedAlgorithms, aws_lc_rs, verify_tls13_signature};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::server::ServerConfig;
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::{CertificateError, DigitallySignedStruct, DistinguishedName, Error, SignatureScheme};
use std::fmt;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;
use tokio_rustls::client::TlsStream;

/// What a connection is for. TLS names it before anything else is said.
pub(crate) const CONTROL: &[u8] = b"http/1.1";
pub(crate) const PAIRING: &[u8] = b"pengby-pair/1";
pub(crate) const WORKER: &[u8] = b"pengby-worker/1";
pub(crate) const STAGE: &[u8] = b"pengby-mlx-stage/1";

const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// After this much silence, the system asks whether the other side is still there.
const KEEP_ALIVE: Duration = Duration::from_secs(5);
const KEEP_ALIVE_RETRY: Duration = Duration::from_secs(1);

/// Makes a connection fail within seconds if the cable is pulled while nothing is sent.
/// Otherwise it would just stay silent forever.
pub(crate) fn keep_alive(stream: &TcpStream) {
    let settings = socket2::TcpKeepalive::new().with_time(KEEP_ALIVE).with_interval(KEEP_ALIVE_RETRY);
    if let Err(error) = socket2::SockRef::from(stream).set_tcp_keepalive(&settings) {
        tracing::debug!(%error, "a connection cannot check whether the other side is there");
    }
}

/// Decides by its fingerprint whether a certificate is accepted.
pub type Trusted = Arc<dyn Fn(&str) -> bool + Send + Sync>;

/// Accepts a certificate only if its hash is trusted, and only from someone who has its key.
pub struct PinnedVerifier {
    trusted: Trusted,
    algorithms: WebPkiSupportedAlgorithms,
}

impl PinnedVerifier {
    pub fn new(trusted: Trusted) -> Self {
        Self { trusted, algorithms: provider().signature_verification_algorithms }
    }

    fn check(&self, certificate: &CertificateDer<'_>) -> Result<(), Error> {
        if (self.trusted)(&fingerprint_of(certificate)) {
            return Ok(());
        }
        Err(Error::InvalidCertificate(CertificateError::ApplicationVerificationFailure))
    }

    fn signature(
        &self,
        message: &[u8],
        certificate: &CertificateDer<'_>,
        signed: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        verify_tls13_signature(message, certificate, signed, &self.algorithms)
    }
}

impl fmt::Debug for PinnedVerifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PinnedVerifier")
    }
}

fn too_old() -> Error {
    Error::General("runners only speak TLS 1.3".into())
}

impl ServerCertVerifier for PinnedVerifier {
    fn verify_server_cert(
        &self,
        certificate: &CertificateDer<'_>,
        _: &[CertificateDer<'_>],
        _: &ServerName<'_>,
        _: &[u8],
        _: UnixTime,
    ) -> Result<ServerCertVerified, Error> {
        self.check(certificate).map(|()| ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _: &[u8],
        _: &CertificateDer<'_>,
        _: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        Err(too_old())
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        certificate: &CertificateDer<'_>,
        signed: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        self.signature(message, certificate, signed)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algorithms.supported_schemes()
    }
}

impl ClientCertVerifier for PinnedVerifier {
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }

    fn verify_client_cert(
        &self,
        certificate: &CertificateDer<'_>,
        _: &[CertificateDer<'_>],
        _: UnixTime,
    ) -> Result<ClientCertVerified, Error> {
        self.check(certificate).map(|()| ClientCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _: &[u8],
        _: &CertificateDer<'_>,
        _: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        Err(too_old())
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        certificate: &CertificateDer<'_>,
        signed: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        self.signature(message, certificate, signed)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algorithms.supported_schemes()
    }
}

fn provider() -> CryptoProvider {
    aws_lc_rs::default_provider()
}

fn unusable(error: Error) -> ClusterError {
    ClusterError::Identity(error.to_string())
}

/// Settings for incoming connections. The other side must show a trusted certificate.
pub fn server_config(identity: &Identity, trusted: Trusted, protocol: &[u8]) -> Result<ServerConfig> {
    let builder = ServerConfig::builder_with_provider(Arc::new(provider()));
    let mut config = builder
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(unusable)?
        .with_client_cert_verifier(Arc::new(PinnedVerifier::new(trusted)))
        .with_single_cert(vec![identity.certificate.clone()], identity.key.clone_key())
        .map_err(unusable)?;
    config.alpn_protocols = vec![protocol.to_vec()];
    // A resumed session would skip the check, also after the peer was removed.
    config.send_tls13_tickets = 0;
    Ok(config)
}

/// Settings for outgoing connections.
pub fn client_config(identity: &Identity, trusted: Trusted, protocol: &[u8]) -> Result<ClientConfig> {
    let builder = ClientConfig::builder_with_provider(Arc::new(provider()));
    let mut config = builder
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(unusable)?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(PinnedVerifier::new(trusted)))
        .with_client_auth_cert(vec![identity.certificate.clone()], identity.key.clone_key())
        .map_err(unusable)?;
    config.alpn_protocols = vec![protocol.to_vec()];
    config.resumption = Resumption::disabled();
    Ok(config)
}

/// Trusts exactly one certificate.
pub fn only(fingerprint: &str) -> Trusted {
    let expected = fingerprint.to_owned();
    Arc::new(move |found| found == expected)
}

/// Connects to a runner at `host:port`.
pub(crate) async fn connect(address: &str, config: ClientConfig) -> Result<TlsStream<TcpStream>> {
    let failed = |reason: String| ClusterError::Connect { address: address.to_owned(), reason };
    let work = async {
        let stream = TcpStream::connect(address).await.map_err(|e| failed(e.to_string()))?;
        let _ = stream.set_nodelay(true);
        keep_alive(&stream);
        // The name only has to be valid. The certificate is checked by its hash.
        let name = ServerName::try_from("node.pengby-runner.internal").expect("the name is fixed and valid");
        TlsConnector::from(Arc::new(config)).connect(name, stream).await.map_err(|e| failed(e.to_string()))
    };
    tokio::time::timeout(CONNECT_TIMEOUT, work).await.unwrap_or_else(|_| Err(failed("it does not answer".into())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio_rustls::TlsAcceptor;

    fn identity() -> Identity {
        Identity::load_or_create(&tempfile::tempdir().unwrap().keep()).unwrap()
    }

    /// Connects two identities that trust the given fingerprints, and exchanges one byte.
    async fn meet(server: &Identity, server_trusts: &str, client: &Identity, client_trusts: &str) -> (bool, bool) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let accepting = TlsAcceptor::from(Arc::new(server_config(server, only(server_trusts), CONTROL).unwrap()));
        let serve = async {
            let (stream, _) = listener.accept().await.unwrap();
            let mut stream = accepting.accept(stream).await?;
            stream.write_all(b"!").await?;
            stream.shutdown().await
        };
        let ask = async {
            let mut stream =
                connect(&address, client_config(client, only(client_trusts), CONTROL).unwrap()).await.ok()?;
            let mut byte = [0];
            stream.read_exact(&mut byte).await.ok()
        };
        let (served, asked) = tokio::join!(serve, ask);
        (served.is_ok(), asked.is_some())
    }

    #[tokio::test]
    async fn both_sides_must_know_each_other() {
        let (a, b, stranger) = (identity(), identity(), identity());
        assert_eq!(meet(&a, &b.fingerprint, &b, &a.fingerprint).await, (true, true));
        // A certificate that the server does not know, and one that the client does not expect.
        assert_eq!(meet(&a, &b.fingerprint, &stranger, &a.fingerprint).await, (false, false));
        assert_eq!(meet(&stranger, &b.fingerprint, &b, &a.fingerprint).await, (false, false));
    }

    #[tokio::test]
    async fn a_client_without_a_certificate_is_refused() {
        let a = identity();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let accepting = TlsAcceptor::from(Arc::new(server_config(&a, Arc::new(|_| true), CONTROL).unwrap()));
        let anonymous = ClientConfig::builder_with_provider(Arc::new(provider()))
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(PinnedVerifier::new(only(&a.fingerprint))))
            .with_no_client_auth();
        let serve = async {
            let (stream, _) = listener.accept().await.unwrap();
            accepting.accept(stream).await.map(drop)
        };
        let (served, _) = tokio::join!(serve, connect(&address, anonymous));
        assert!(served.is_err());
    }

    #[test]
    fn a_stolen_certificate_is_of_no_use_without_its_key() {
        let (a, b) = (identity(), identity());
        let mixed = Identity { key: b.key.clone_key(), ..a };
        assert!(client_config(&mixed, only(&b.fingerprint), CONTROL).is_err());
    }
}
