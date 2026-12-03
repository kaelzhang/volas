//! The single owner in `volas-core` for hashing maps and sets keyed by
//! user-derived strings (column names, directive text, rename / cast mappings,
//! snapshot lookups, and membership sets).
//!
//! Uses a folded-multiply 128-bit mixer (the `foldhash::fast` construction)
//! seeded with per-process random secrets and a per-builder random seed drawn
//! from [`std::hash::RandomState`] (OS entropy). Short keys (`<= 16` bytes,
//! covering OHLCV and indicator names) take a single branch-free 128-bit
//! multiply without a loop, staying faster than unseeded `FxHash` on the
//! live-append lookup path while preventing adversarial hash-flooding
//! collisions.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::sync::OnceLock;

/// A [`HashMap`] using [`SeededHashBuilder`] for user-derived keys.
pub type SeededHashMap<K, V> = HashMap<K, V, SeededHashBuilder>;

/// A [`HashSet`] using [`SeededHashBuilder`] for user-derived keys.
pub type SeededHashSet<K> = HashSet<K, SeededHashBuilder>;

#[inline(always)]
fn folded_multiply(x: u64, y: u64) -> u64 {
    let full = (x as u128).wrapping_mul(y as u128);
    (full as u64) ^ ((full >> 64) as u64)
}

fn process_secrets() -> &'static [u64; 3] {
    static SECRETS: OnceLock<[u64; 3]> = OnceLock::new();
    SECRETS.get_or_init(|| {
        [
            RandomState::new().hash_one(0x2d35_8dcc_aa6c_78a5u64) | 1,
            RandomState::new().hash_one(0x8bb8_4b93_962e_acc9u64) | 1,
            RandomState::new().hash_one(0x4b33_a62e_d433_d4a3u64) | 1,
        ]
    })
}

/// Randomly seeded [`BuildHasher`] for maps keyed by untrusted / user-supplied
/// strings. Each builder draws a fresh 64-bit seed from [`RandomState`] and
/// mixes keys with per-process random 64-bit odd secrets.
#[derive(Clone, Copy)]
pub struct SeededHashBuilder {
    seed: u64,
    secrets: &'static [u64; 3],
}

impl SeededHashBuilder {
    /// Construct a fresh randomly seeded builder.
    #[inline]
    pub fn new() -> Self {
        let secrets = process_secrets();
        let seed = RandomState::new().hash_one(secrets[0]);
        Self { seed, secrets }
    }
}

impl Default for SeededHashBuilder {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl BuildHasher for SeededHashBuilder {
    type Hasher = SeededHasher;

    #[inline]
    fn build_hasher(&self) -> SeededHasher {
        SeededHasher {
            acc: self.seed,
            secrets: self.secrets,
        }
    }
}

/// Stateful folded-multiply [`Hasher`] constructed by [`SeededHashBuilder`].
pub struct SeededHasher {
    acc: u64,
    secrets: &'static [u64; 3],
}

impl SeededHasher {
    #[inline(always)]
    fn hash_bytes(&mut self, bytes: &[u8]) {
        let len = bytes.len();
        // Mix the length with an odd process-random secret so distinct lengths
        // perturb all 64 bits unpredictably before byte mixing.
        let s0 = self.acc ^ (len as u64).wrapping_mul(self.secrets[2]);
        let (lo, hi) = if len <= 16 {
            if len >= 8 {
                let a = u64::from_le_bytes(bytes[..8].try_into().unwrap());
                let b = u64::from_le_bytes(bytes[len - 8..].try_into().unwrap());
                (a, b)
            } else if len >= 4 {
                let a = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as u64;
                let b = u32::from_le_bytes(bytes[len - 4..].try_into().unwrap()) as u64;
                (a, b)
            } else if len > 0 {
                let a = bytes[0] as u64;
                let b = bytes[len >> 1] as u64;
                let c = bytes[len - 1] as u64;
                (a | (b << 8), c)
            } else {
                (0, 0)
            }
        } else {
            self.hash_long_bytes(bytes, s0);
            return;
        };
        self.acc = folded_multiply(lo ^ s0, hi ^ self.secrets[1]);
    }

    #[cold]
    #[inline(never)]
    fn hash_long_bytes(&mut self, mut bytes: &[u8], mut acc: u64) {
        let mut acc2 = self.secrets[0];
        let tail_a = u64::from_le_bytes(
            bytes[bytes.len() - 16..bytes.len() - 8].try_into().unwrap(),
        );
        let tail_b = u64::from_le_bytes(bytes[bytes.len() - 8..].try_into().unwrap());
        while bytes.len() > 32 {
            let a = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
            let b = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
            let c = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
            let d = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
            acc = folded_multiply(a ^ acc, b ^ self.secrets[1]);
            acc2 = folded_multiply(c ^ acc2, d ^ self.secrets[2]);
            bytes = &bytes[32..];
        }
        if bytes.len() > 16 {
            let a = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
            let b = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
            acc = folded_multiply(a ^ acc, b ^ self.secrets[1]);
        }
        self.acc = folded_multiply(tail_a ^ acc, tail_b ^ acc2);
    }
}

impl Hasher for SeededHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.hash_bytes(bytes);
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.acc = folded_multiply(self.acc ^ (i as u64), self.secrets[0]);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fxhash::{FxHashMap, FxHasher};
    use std::cell::Cell;
    use std::hash::Hash;

    const FX_SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

    /// Deterministic construction of `n` distinct 16-byte printable ASCII strings
    /// that all collide to the exact same 64-bit `FxHasher` output.
    fn fxhash_colliding_names(n: usize) -> Vec<String> {
        let target: u64 = 0x6161_6161_6161_6161;
        let is_ascii_ident = |w: u64| {
            w.to_le_bytes()
                .iter()
                .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
        };
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut out = Vec::with_capacity(n);
        let alpha = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";
        while out.len() < n {
            let mut b1 = [0u8; 8];
            for slot in &mut b1 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *slot = alpha[(state as usize) % alpha.len()];
            }
            let w1 = u64::from_le_bytes(b1);
            let h1 = w1.wrapping_mul(FX_SEED);
            let w2 = h1.rotate_left(5) ^ target;
            if is_ascii_ident(w2) {
                let mut bytes = [0u8; 16];
                bytes[..8].copy_from_slice(&b1);
                bytes[8..].copy_from_slice(&w2.to_le_bytes());
                let s = std::str::from_utf8(&bytes).unwrap().to_string();
                if !out.contains(&s) {
                    out.push(s);
                }
            }
        }
        // Verify all generated keys really collide under FxHasher.
        let fx_of = |s: &str| {
            let mut h = FxHasher::default();
            s.hash(&mut h);
            h.finish()
        };
        let first = fx_of(&out[0]);
        assert!(out.iter().all(|s| fx_of(s) == first));
        out
    }

    thread_local! {
        static EQ_COUNT: Cell<usize> = const { Cell::new(0) };
    }

    struct CountedKey<'a>(&'a str);

    impl Hash for CountedKey<'_> {
        fn hash<H: Hasher>(&self, state: &mut H) {
            self.0.hash(state);
        }
    }

    impl PartialEq for CountedKey<'_> {
        fn eq(&self, other: &Self) -> bool {
            EQ_COUNT.with(|c| c.set(c.get() + 1));
            self.0 == other.0
        }
    }

    impl Eq for CountedKey<'_> {}

    #[test]
    fn two_builders_hash_same_key_differently() {
        let a = SeededHashBuilder::new();
        let b = SeededHashBuilder::default();
        assert_ne!(a.hash_one("close"), b.hash_one("close"));
        // Deterministic within one builder.
        assert_eq!(a.hash_one("close"), a.hash_one("close"));
    }

    #[test]
    fn distinguishes_keys_across_all_length_branches() {
        let builder = SeededHashBuilder::new();
        let keys = [
            "",
            "a",
            "ab",
            "low",
            "open",
            "close",
            "volume",
            "volume_x",
            "macd.signal",
            "sixteen_byte_key",
            "seventeen_byte_k!",
            "thirty_two_byte_key_0123456789ab",
            "thirty_three_byte_key_0123456789!",
            "sixty_four_byte_key_0123456789abcdef_0123456789abcdef_0123456789",
        ];
        let hashes: Vec<u64> = keys.iter().map(|k| builder.hash_one(k)).collect();
        for i in 0..hashes.len() {
            for j in (i + 1)..hashes.len() {
                assert_ne!(hashes[i], hashes[j], "collision: {:?} vs {:?}", keys[i], keys[j]);
            }
        }
    }

    #[test]
    fn fxhash_colliding_names_do_not_degenerate_seeded_map() {
        let names = fxhash_colliding_names(64);

        // Baseline: FxHashMap suffers quadratic probe-chain comparisons on these keys.
        EQ_COUNT.with(|c| c.set(0));
        let mut fx_map: FxHashMap<CountedKey<'_>, usize> =
            FxHashMap::with_capacity_and_hasher(names.len(), Default::default());
        for (i, name) in names.iter().enumerate() {
            fx_map.insert(CountedKey(name), i);
        }
        let fx_build_eqs = EQ_COUNT.with(Cell::get);
        assert_eq!(fx_build_eqs, names.len() * (names.len() - 1) / 2);

        EQ_COUNT.with(|c| c.set(0));
        for (i, name) in names.iter().enumerate() {
            assert_eq!(fx_map.get(&CountedKey(name)), Some(&i));
        }
        let fx_lookup_eqs = EQ_COUNT.with(Cell::get);
        assert!(fx_lookup_eqs >= names.len() * (names.len() - 1) / 2);

        // SeededHashMap: near-zero build collisions and ~1 comparison per lookup.
        EQ_COUNT.with(|c| c.set(0));
        let mut seeded_map: SeededHashMap<CountedKey<'_>, usize> =
            SeededHashMap::with_capacity_and_hasher(names.len(), Default::default());
        for (i, name) in names.iter().enumerate() {
            seeded_map.insert(CountedKey(name), i);
        }
        let seeded_build_eqs = EQ_COUNT.with(Cell::get);
        assert!(
            seeded_build_eqs <= names.len() / 4,
            "unexpected build probe comparisons on seeded map: {seeded_build_eqs}"
        );

        EQ_COUNT.with(|c| c.set(0));
        for (i, name) in names.iter().enumerate() {
            assert_eq!(seeded_map.get(&CountedKey(name)), Some(&i));
        }
        let seeded_lookup_eqs = EQ_COUNT.with(Cell::get);
        assert!(
            seeded_lookup_eqs <= names.len() + names.len() / 4,
            "unexpected lookup probe comparisons on seeded map: {seeded_lookup_eqs}"
        );
    }

    #[test]
    fn dataframe_name_index_handles_fxhash_collisions_and_indexed_ops() {
        use crate::{Column, DType, DataFrame, History, Reach};
        use std::collections::HashMap;
        use std::sync::Arc;

        let names = fxhash_colliding_names(16);
        let cols: Vec<Column> = (0..names.len()).map(|i| Column::f64(vec![i as f64])).collect();
        let mut df = DataFrame::new(names.clone(), cols, None).unwrap();
        let reach = Reach { lookback: 0, resume: 0, continuation: 0, history: History::Window };
        df.set_computed(&names[15], Arc::new(()), reach).unwrap();
        assert!(!df.is_computed_at(0));
        assert!(df.is_computed_at(15));

        let dropped = df.drop_columns(&[names[1].clone(), "absent".to_string()]).unwrap();
        assert_eq!(dropped.width(), 15);
        assert!(!dropped.has_column(&names[1]));
        assert!(dropped.is_computed(&names[15]));

        let cast = df.astype(&HashMap::from([(names[0].clone(), DType::F32)])).unwrap();
        assert_eq!(cast.column(&names[0]).unwrap().dtype(), DType::F32);
        assert!(df.astype(&HashMap::from([(names[15].clone(), DType::F32)])).is_err());

        let reset = df.reset_index(Some("idx")).unwrap();
        assert!(reset.has_column("idx"));
        assert!(df.reset_index(Some(&names[0])).is_err());
    }
}
