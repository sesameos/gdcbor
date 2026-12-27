#![cfg(all(feature = "derive", feature = "std"))]

use dcbor::UuidBytes;
use dcbor::bounded::{Ceilings, governance::Governor};
use hex_literal::hex;

#[test]
fn uuid_bytes_have_one_wire_form_and_leave_nil_policy_to_the_owner() {
    let governor = Governor::new(Ceilings::UNLIMITED);
    let mut scope = governor.serialization(Ceilings::UNLIMITED);
    assert_eq!(
        dcbor::cddl::document::<UuidBytes>(),
        "dcbor-root = UuidBytes\nUuidBytes = bstr .size 16\n"
    );
    for (bytes, wire, nil) in [
        ([0; 16], hex!("5000000000000000000000000000000000"), true),
        (
            hex!("00112233445546778899aabbccddeeff"),
            hex!("5000112233445546778899aabbccddeeff"),
            false,
        ),
        ([255; 16], hex!("50ffffffffffffffffffffffffffffffff"), false),
    ] {
        let id = UuidBytes::from(bytes);
        assert_eq!(UuidBytes::try_from(bytes.as_slice()).unwrap(), id);
        assert_eq!(scope.encode(&id).unwrap().as_ref(), wire);
        let decoded = scope.decode::<UuidBytes>(&wire).unwrap();
        assert_eq!(decoded.value().as_bytes(), &bytes);
        assert_eq!(decoded.value().is_nil(), nil);
        drop(decoded);
        assert_eq!(scope.usage().live, 0);
        for end in 0..wire.len() {
            assert!(scope.decode::<UuidBytes>(&wire[..end]).is_err());
            assert_eq!(scope.usage().live, 0);
        }
    }
    for invalid in [
        &hex!("4f000000000000000000000000000000")[..],
        &hex!("510000000000000000000000000000000000"),
        // Nonminimal definite length and indefinite chunks of the same 16 bytes.
        &hex!("58 10 0000000000000000 0000000000000000"),
        &hex!("5f 48 0000000000000000 48 0000000000000000 ff"),
        &hex!("d8255000000000000000000000000000000000"),
        &hex!("5000000000000000000000000000000000f6"),
        &hex!("9000000000000000000000000000000000"),
        b"\x700123456789abcdef",
    ] {
        assert!(
            scope.decode::<UuidBytes>(invalid).is_err(),
            "{invalid:02x?}"
        );
        assert_eq!(scope.usage().live, 0);
        assert!(
            scope.inspect::<UuidBytes>(invalid).is_err(),
            "{invalid:02x?}"
        );
        assert_eq!(scope.usage().live, 0);
    }
    for length in [0, 15, 17] {
        assert!(UuidBytes::try_from(&[0; 17][..length]).is_err());
    }
    assert_eq!(governor.live_bytes(), 0);
}
