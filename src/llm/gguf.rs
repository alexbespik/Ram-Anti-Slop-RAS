//! Bounded GGUF v2/v3 metadata reader. Stops before tensor descriptors and
//! never reads tensor data. Unknown or oversized values are skipped.
use std::{
    collections::HashMap,
    fs::File,
    io::{self, BufReader, Read, Seek},
    path::Path,
};

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i128),
    Float(f64),
    Bool(bool),
    Text(String),
    Ints(Vec<i128>),
    Bools(Vec<bool>),
    /// Element count of an array that was skipped (e.g. tokenizer vocabularies).
    Len(u64),
}

impl Value {
    pub fn int(&self) -> Option<u64> {
        match self {
            Self::Int(n) => u64::try_from(*n).ok(),
            _ => None,
        }
    }
}

pub struct Header {
    pub kv: HashMap<String, Value>,
}

const MAX_KEYS: u64 = 1 << 16;
const MAX_STRING: u64 = 1 << 20;
const MAX_KEPT_ARRAY: u64 = 1 << 12;
const MAX_ARRAY: u64 = 1 << 26;

fn bad(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

struct Reader<R>(R);

impl<R: Read + Seek> Reader<R> {
    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut buffer = [0; N];
        self.0.read_exact(&mut buffer)?;
        Ok(buffer)
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn skip(&mut self, n: u64) -> io::Result<()> {
        let n = i64::try_from(n).map_err(|_| bad("GGUF length overflow"))?;
        self.0.seek_relative(n)
    }
    fn string(&mut self, limit: u64) -> io::Result<Option<String>> {
        let len = self.u64()?;
        if len > limit {
            self.skip(len)?;
            return Ok(None);
        }
        let mut buffer = vec![0; len as usize];
        self.0.read_exact(&mut buffer)?;
        Ok(Some(String::from_utf8_lossy(&buffer).into_owned()))
    }

    /// Element size for fixed-width GGUF types.
    fn width(kind: u32) -> Option<u64> {
        Some(match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            _ => return None,
        })
    }

    fn scalar(&mut self, kind: u32) -> io::Result<Option<Value>> {
        Ok(Some(match kind {
            0 => Value::Int(self.bytes::<1>()?[0].into()),
            1 => Value::Int((self.bytes::<1>()?[0] as i8).into()),
            2 => Value::Int(u16::from_le_bytes(self.bytes()?).into()),
            3 => Value::Int(i16::from_le_bytes(self.bytes()?).into()),
            4 => Value::Int(self.u32()?.into()),
            5 => Value::Int(i32::from_le_bytes(self.bytes()?).into()),
            6 => Value::Float(f32::from_le_bytes(self.bytes()?).into()),
            7 => Value::Bool(self.bytes::<1>()?[0] != 0),
            8 => return Ok(self.string(MAX_STRING)?.map(Value::Text)),
            10 => Value::Int(self.u64()?.into()),
            11 => Value::Int(i64::from_le_bytes(self.bytes()?).into()),
            12 => Value::Float(f64::from_le_bytes(self.bytes()?)),
            _ => return Err(bad("unknown GGUF value type")),
        }))
    }

    fn value(&mut self, kind: u32) -> io::Result<Option<Value>> {
        if kind != 9 {
            return self.scalar(kind);
        }
        let item = self.u32()?;
        let len = self.u64()?;
        if len > MAX_ARRAY {
            return Err(bad("GGUF array too long"));
        }
        let keep = len <= MAX_KEPT_ARRAY && matches!(item, 0..=5 | 7 | 10 | 11);
        if !keep {
            match Self::width(item) {
                Some(width) => self.skip(len * width)?,
                None if item == 8 => {
                    for _ in 0..len {
                        let n = self.u64()?;
                        self.skip(n)?;
                    }
                }
                None => return Err(bad("unsupported GGUF array type")),
            }
            return Ok(Some(Value::Len(len)));
        }
        let mut ints = Vec::with_capacity(len as usize);
        let mut bools = Vec::new();
        for _ in 0..len {
            match self.scalar(item)? {
                Some(Value::Int(n)) => ints.push(n),
                Some(Value::Bool(b)) => bools.push(b),
                _ => return Err(bad("unexpected GGUF array element")),
            }
        }
        Ok(Some(if item == 7 {
            Value::Bools(bools)
        } else {
            Value::Ints(ints)
        }))
    }
}

pub fn read(path: &Path) -> io::Result<Header> {
    let mut r = Reader(BufReader::with_capacity(1 << 16, File::open(path)?));
    if &r.bytes::<4>()? != b"GGUF" {
        return Err(bad("not a GGUF file"));
    }
    if !matches!(r.u32()?, 2 | 3) {
        return Err(bad("unsupported GGUF version"));
    }
    let _tensors = r.u64()?;
    let count = r.u64()?;
    if count > MAX_KEYS {
        return Err(bad("too many GGUF metadata keys"));
    }
    let mut kv = HashMap::new();
    for _ in 0..count {
        let key = r.string(1 << 16)?.ok_or_else(|| bad("GGUF key too long"))?;
        let kind = r.u32()?;
        if let Some(value) = r.value(kind)? {
            kv.insert(key, value);
        }
    }
    Ok(Header { kv })
}

/// llama.cpp `llama_ftype` names for `general.file_type`.
pub fn file_type(code: u64) -> Option<&'static str> {
    Some(match code {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4",
        _ => return None,
    })
}
