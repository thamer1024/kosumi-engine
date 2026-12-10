//! A small protobuf writer for the parts of `onnx.proto` that the emitter uses. Fields are
//! written in the order the caller gives them; the emitter gives them by field number, as
//! protobuf's own `SerializeToString` does, so that the bytes match KataGo's.

/// One message being written.
#[derive(Default)]
pub(super) struct Msg(pub(super) Vec<u8>);

const VARINT: u64 = 0;
const LEN: u64 = 2;

impl Msg {
    fn raw_varint(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.0.push((v as u8) | 0x80);
            v >>= 7;
        }
        self.0.push(v as u8);
    }

    fn tag(&mut self, field: u32, wire: u64) {
        self.raw_varint((u64::from(field) << 3) | wire);
    }

    /// An `int32`, `int64` or enum field. Negative values take ten bytes, as protobuf writes
    /// them.
    pub(super) fn int(&mut self, field: u32, v: i64) -> &mut Self {
        self.tag(field, VARINT);
        self.raw_varint(v.cast_unsigned());
        self
    }

    /// A `bytes` or `string` field.
    pub(super) fn bytes(&mut self, field: u32, v: &[u8]) -> &mut Self {
        self.tag(field, LEN);
        self.raw_varint(v.len() as u64);
        self.0.extend_from_slice(v);
        self
    }

    /// A `string` field.
    pub(super) fn str(&mut self, field: u32, v: &str) -> &mut Self {
        self.bytes(field, v.as_bytes())
    }

    /// An embedded message.
    pub(super) fn msg(&mut self, field: u32, m: &Msg) -> &mut Self {
        self.bytes(field, &m.0)
    }

    /// A repeated, unpacked `int64` field.
    pub(super) fn ints(&mut self, field: u32, vs: &[i64]) -> &mut Self {
        for &v in vs {
            self.int(field, v);
        }
        self
    }

    /// A packed `repeated float` field. Empty writes nothing, as protobuf does.
    pub(super) fn packed_floats(&mut self, field: u32, vs: &[f32]) -> &mut Self {
        if !vs.is_empty() {
            self.tag(field, LEN);
            self.raw_varint(4 * vs.len() as u64);
            self.0.reserve(4 * vs.len());
            for v in vs {
                self.0.extend_from_slice(&v.to_le_bytes());
            }
        }
        self
    }

    /// A packed `repeated int64` field. Empty writes nothing, as protobuf does.
    pub(super) fn packed_ints(&mut self, field: u32, vs: &[i64]) -> &mut Self {
        if !vs.is_empty() {
            let mut body = Msg::default();
            for &v in vs {
                body.raw_varint(v.cast_unsigned());
            }
            self.bytes(field, &body.0);
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_the_wire_format() {
        let mut m = Msg::default();
        m.int(1, 150).str(2, "ab").int(3, -1);
        assert_eq!(
            m.0,
            [
                0x08, 0x96, 0x01, 0x12, 2, b'a', b'b', 0x18, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                0xff, 0xff, 0xff, 0x01
            ]
        );
        let mut p = Msg::default();
        p.packed_floats(4, &[1.0])
            .packed_ints(7, &[3, 300])
            .ints(8, &[1, 2]);
        assert_eq!(
            p.0,
            [
                0x22, 4, 0, 0, 0x80, 0x3f, 0x3a, 3, 3, 0xac, 0x02, 0x40, 1, 0x40, 2
            ]
        );
        let mut f = Msg::default();
        f.packed_floats(4, &[]);
        assert!(f.0.is_empty());
    }
}
