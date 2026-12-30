use crate::{CBORBoundedDecodable, CBORBoundedEncodable, CBORCddl, CBORTryClone, FixedBytes};

/// A UUID in network byte order, carried by one untagged 16-byte string.
/// The enclosing schema decides whether nil and particular versions are legal.
/// The carrier neither generates identifiers nor modifies version or variant bits.
#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    CBORBoundedEncodable,
    CBORBoundedDecodable,
    CBORCddl,
    CBORTryClone,
)]
pub struct UuidBytes(FixedBytes<16>);

impl UuidBytes {
    /// Borrow the original octets without converting to host byte order.
    pub const fn as_bytes(&self) -> &[u8; 16] {
        self.0.as_array()
    }

    pub fn is_nil(&self) -> bool {
        self.as_bytes() == &[0; 16]
    }
}

impl From<[u8; 16]> for UuidBytes {
    fn from(bytes: [u8; 16]) -> Self {
        Self(bytes.into())
    }
}

impl TryFrom<&[u8]> for UuidBytes {
    type Error = crate::Error;

    fn try_from(bytes: &[u8]) -> crate::Result<Self> {
        FixedBytes::from_slice(bytes).map(Self)
    }
}
