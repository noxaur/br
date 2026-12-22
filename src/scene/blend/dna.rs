//! Blender file addresses are relocation keys, never process pointers. DATA blocks
//! belong to the preceding ID. Blender can reuse the same address in another ID.
use crate::Result;
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{BufRead, BufReader, Read},
    path::Path,
};

struct Cursor<'a>(&'a [u8]);
impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (v, rest) = self.0.split_at_checked(n).ok_or("truncated Blender data")?;
        self.0 = rest;
        Ok(v)
    }
    fn u16(&mut self) -> Result<usize> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as usize)
    }
    fn u32(&mut self) -> Result<usize> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn tag(&mut self, name: &[u8]) -> Result<()> {
        if self.take(name.len())? != name {
            return Err("invalid Blender SDNA section".into());
        }
        Ok(())
    }
    fn strings(&mut self, tag: &[u8]) -> Result<Vec<&'a str>> {
        self.tag(tag)?;
        let n = self.u32()?;
        if n > 65536 {
            return Err("oversized Blender SDNA table".into());
        }
        let len = self.0.len();
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let k = self
                .0
                .iter()
                .position(|&b| b == 0)
                .ok_or("unterminated SDNA string")?;
            out.push(std::str::from_utf8(self.take(k)?).map_err(|_| "invalid SDNA name")?);
            self.take(1)?;
        }
        self.take((len - self.0.len()).next_multiple_of(4) - (len - self.0.len()))?;
        Ok(out)
    }
}

struct Field<'a> {
    kind: &'a str,
    offset: usize,
    size: usize,
}
struct Layout<'a> {
    size: usize,
    fields: HashMap<&'a str, Field<'a>>,
}
struct Block<'a> {
    scope: usize,
    address: u64,
    kind: &'a str,
    bytes: &'a [u8],
}
pub struct Dna<'a> {
    layouts: HashMap<&'a str, Layout<'a>>,
    blocks: Vec<Block<'a>>,
    addresses: HashMap<(usize, u64), usize>,
}
pub fn read(path: &Path) -> Result<Vec<u8>> {
    let mut input = BufReader::new(File::open(path).map_err(|e| e.to_string())?);
    let mut reader: Box<dyn Read> = match input.fill_buf().map_err(|e| e.to_string())? {
        [0x28, 0xb5, 0x2f, 0xfd, ..] => {
            Box::new(zstd::Decoder::with_buffer(input).map_err(|e| e.to_string())?)
        }
        [0x1f, 0x8b, ..] => Box::new(flate2::read::MultiGzDecoder::new(input)),
        _ => Box::new(input),
    };
    let mut data = Vec::new();
    const LIMIT: u64 = 4 << 30;
    reader
        .by_ref()
        .take(LIMIT + 1)
        .read_to_end(&mut data)
        .map_err(|e| format!("cannot decode .blend: {e}"))?;
    if data.len() as u64 > LIMIT {
        return Err("decoded .blend exceeds 4 GiB".into());
    }
    Ok(data)
}
impl<'a> Dna<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        let mut c = Cursor(data);
        c.tag(b"BLENDER").map_err(|_| "missing BLENDER header")?;
        let modern = c.0.starts_with(b"17-01v");
        if modern {
            c.take(6)?;
        } else {
            c.tag(b"-v")
                .map_err(|_| "expected little-endian 64-bit .blend")?;
        }
        let version = c.take(if modern { 4 } else { 3 })?;
        if !version.iter().all(u8::is_ascii_digit) {
            return Err("invalid .blend version".into());
        }
        let mut pending = Vec::new();
        let mut schema = None;
        let mut scope = 0;
        loop {
            let code = c.take(4)?;
            let first = c.u32()?;
            let address = c.u64()?;
            let (kind, len) = if modern {
                (
                    first,
                    usize::try_from(c.u64()?).map_err(|_| "oversized block")?,
                )
            } else {
                (c.u32()?, first)
            };
            c.take(if modern { 8 } else { 4 })?;
            let bytes = c.take(len)?;
            if code == b"ENDB" {
                break;
            }
            if code == b"DNA1" {
                schema = Some(bytes);
                continue;
            }
            let local = code == b"DATA";
            if !local {
                scope = pending.len() + 1
            }
            pending.push((scope, local, address, kind, bytes));
            if pending.len() > 4_000_000 {
                return Err("too many Blender blocks".into());
            }
        }
        let mut c = Cursor(schema.ok_or("missing .blend DNA1")?);
        c.tag(b"SDNA")?;
        let names = c.strings(b"NAME")?;
        let types = c.strings(b"TYPE")?;
        c.tag(b"TLEN")?;
        let sizes = (0..types.len())
            .map(|_| c.u16())
            .collect::<Result<Vec<_>>>()?;
        if types.len() % 2 != 0 {
            c.take(2)?;
        }
        c.tag(b"STRC")?;
        let mut layouts = HashMap::new();
        let mut kinds = vec![];
        let count = c.u32()?;
        if count > types.len() {
            return Err("invalid SDNA structure count".into());
        }
        for _ in 0..count {
            let idx = c.u16()?;
            let kind = *types.get(idx).ok_or("invalid SDNA type")?;
            kinds.push(kind);
            let mut offset = 0usize;
            let mut fields = HashMap::new();
            for _ in 0..c.u16()? {
                let t = c.u16()?;
                let ty = *types.get(t).ok_or("invalid SDNA field type")?;
                let decl = *names.get(c.u16()?).ok_or("invalid SDNA name index")?;
                let mut size = if decl.contains('*') { 8 } else { sizes[t] };
                for dim in decl.split('[').skip(1) {
                    size = size
                        .checked_mul(
                            dim.split(']')
                                .next()
                                .unwrap()
                                .parse()
                                .map_err(|_| "invalid SDNA dimension")?,
                        )
                        .ok_or("SDNA size overflow")?;
                }
                let name = decl
                    .trim_start_matches(['(', '*'])
                    .split(['[', ')'])
                    .next()
                    .unwrap();
                fields.insert(
                    name,
                    Field {
                        kind: ty,
                        offset,
                        size,
                    },
                );
                offset = offset.checked_add(size).ok_or("SDNA offset overflow")?;
            }
            if offset == sizes[idx] && offset != 0 {
                layouts.insert(
                    kind,
                    Layout {
                        size: offset,
                        fields,
                    },
                );
            }
        }
        let mut blocks = Vec::with_capacity(pending.len());
        let mut addresses = HashMap::new();
        for (scope, local, address, index, bytes) in pending {
            let kind = *kinds.get(index).ok_or("invalid block SDNA index")?;
            if address != 0 {
                addresses.insert((if local { scope } else { 0 }, address), blocks.len());
            }
            blocks.push(Block {
                scope,
                address,
                kind,
                bytes,
            });
        }
        Ok(Self {
            layouts,
            blocks,
            addresses,
        })
    }
    fn at(&'a self, i: usize) -> Value<'a> {
        let b = &self.blocks[i];
        Value {
            dna: self,
            scope: b.scope,
            address: b.address,
            kind: b.kind,
            bytes: b.bytes,
        }
    }
    pub fn scene(&'a self) -> Result<Value<'a>> {
        self.blocks
            .iter()
            .position(|b| b.kind == "FileGlobal")
            .and_then(|i| self.at(i).link("curscene"))
            .filter(|v| v.kind == "Scene")
            .ok_or_else(|| "no active Blender scene".into())
    }
}
#[derive(Clone, Copy)]
pub struct Value<'a> {
    dna: &'a Dna<'a>,
    scope: usize,
    pub address: u64,
    pub kind: &'a str,
    pub bytes: &'a [u8],
}
impl<'a> Value<'a> {
    pub fn field(mut self, path: &str) -> Option<Self> {
        for name in path.split('.') {
            let f = self.dna.layouts.get(self.kind)?.fields.get(name)?;
            self.bytes = self.bytes.get(f.offset..f.offset + f.size)?;
            self.kind = f.kind;
        }
        Some(self)
    }
    pub fn items(self) -> impl Iterator<Item = Self> {
        let stride = self
            .dna
            .layouts
            .get(self.kind)
            .map_or(usize::MAX, |l| l.size);
        self.bytes
            .chunks_exact(stride)
            .map(move |bytes| Self { bytes, ..self })
    }
    pub fn resolve(self, address: u64) -> Option<Self> {
        let ids = &self.dna.addresses;
        let i = ids
            .get(&(self.scope, address))
            .or_else(|| ids.get(&(0, address)))?;
        Some(self.dna.at(*i))
    }
    pub fn link(self, path: &str) -> Option<Self> {
        self.resolve(u64::from_le_bytes(self.field(path)?.bytes.try_into().ok()?))
    }
    pub fn links(self, path: &str) -> impl Iterator<Item = Self> {
        self.link(path)
            .into_iter()
            .flat_map(|v| v.bytes.as_chunks::<8>().0.iter())
            .filter_map(move |b| self.resolve(u64::from_le_bytes(*b)))
    }
    pub fn list(self, head: &str) -> impl Iterator<Item = Self> {
        let mut seen = HashSet::new();
        std::iter::successors(self.link(head), |v| v.link("next"))
            .take_while(move |v| seen.insert(v.address))
    }
    pub fn string(self) -> &'a str {
        std::str::from_utf8(self.bytes.split(|&b| b == 0).next().unwrap_or_default())
            .unwrap_or_default()
    }
    pub fn text(self, key: &str) -> &'a str {
        self.field(key).map_or("", Self::string)
    }
    pub fn int(self, key: &str) -> i32 {
        match self.field(key).map(|f| f.bytes) {
            Some([a]) => *a as i32,
            Some([a, b]) => i16::from_le_bytes([*a, *b]) as i32,
            Some([a, b, c, d]) => i32::from_le_bytes([*a, *b, *c, *d]),
            _ => 0,
        }
    }
    pub fn float(self, key: &str) -> f64 {
        f32::from_bits(self.int(key) as u32) as f64
    }
    pub fn floats<const N: usize>(self, key: &str) -> Result<[f64; N]> {
        let data = self
            .field(key)
            .ok_or_else(|| format!("missing {}.{key}", self.kind))?
            .bytes;
        if data.len() < N * 4 {
            return Err(format!("short {}.{key}", self.kind));
        }
        let values = std::array::from_fn(|i| {
            f32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap()) as f64
        });
        if !values.iter().all(|x| x.is_finite()) {
            return Err("nonfinite Blender vector".into());
        }
        Ok(values)
    }
}
