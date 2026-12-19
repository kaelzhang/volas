//! The single owner in `volas-core` for hashing maps and sets keyed by
//! user-derived strings (column names, directive text, rename / cast mappings,
//! snapshot lookups, and membership sets).
//!
//! Backed by `foldhash::fast::RandomState`, a randomly seeded fast hasher
//! that stays faster than unseeded `FxHash` on short OHLCV / indicator names
//! while preventing adversarial hash-flooding collisions.

use hashbrown::{HashMap, HashSet};

/// Randomly seeded [`std::hash::BuildHasher`] for maps keyed by user-supplied strings.
pub type SeededHashBuilder = foldhash::fast::RandomState;

/// A [`hashbrown::HashMap`] using [`SeededHashBuilder`] for user-derived keys.
pub type SeededHashMap<K, V> = HashMap<K, V, SeededHashBuilder>;

/// A [`hashbrown::HashSet`] using [`SeededHashBuilder`] for user-derived keys.
pub type SeededHashSet<K> = HashSet<K, SeededHashBuilder>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::hash::{BuildHasher, BuildHasherDefault, Hash, Hasher};

    const FX_SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

    /// Local unseeded FxHasher baseline used only to verify collision resistance.
    #[derive(Default)]
    struct UnseededFxHasher(u64);

    impl Hasher for UnseededFxHasher {
        fn finish(&self) -> u64 {
            self.0
        }

        fn write(&mut self, mut bytes: &[u8]) {
            while bytes.len() >= 8 {
                let word = u64::from_le_bytes(bytes[..8].try_into().unwrap());
                self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(FX_SEED);
                bytes = &bytes[8..];
            }
            for &b in bytes {
                self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(FX_SEED);
            }
        }
    }

    type UnseededFxMap<K, V> = HashMap<K, V, BuildHasherDefault<UnseededFxHasher>>;

    /// Deterministic construction of `n` distinct 16-byte printable ASCII strings
    /// that all collide to the exact same 64-bit unseeded FxHasher output.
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
        let fx_of = |s: &str| {
            let mut h = UnseededFxHasher::default();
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
        let a = SeededHashBuilder::default();
        let b = SeededHashBuilder::default();
        assert_ne!(a.hash_one("close"), b.hash_one("close"));
        // Deterministic within one builder.
        assert_eq!(a.hash_one("close"), a.hash_one("close"));
    }

    #[test]
    fn fxhash_colliding_names_do_not_degenerate_seeded_map() {
        let names = fxhash_colliding_names(64);

        // Baseline: unseeded FxHash suffers quadratic probe-chain comparisons on these keys.
        EQ_COUNT.with(|c| c.set(0));
        let mut fx_map: UnseededFxMap<CountedKey<'_>, usize> =
            UnseededFxMap::with_capacity_and_hasher(names.len(), Default::default());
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
        use crate::{Column, DType, DataFrame};

        let names = fxhash_colliding_names(16);
        let cols: Vec<Column> = (0..names.len()).map(|i| Column::f64(vec![i as f64])).collect();
        let df = DataFrame::new(names.clone(), cols, None).unwrap();

        let dropped = df.drop_columns(&[names[1].clone(), "absent".to_string()]).unwrap();
        assert_eq!(dropped.width(), 15);
        assert!(!dropped.has_column(&names[1]));

        let cast = df.cast_columns(&[(0, crate::CastTarget::DType(DType::F32))], &mut crate::MemoryBudget::unbounded()).unwrap();
        assert_eq!(cast.column(&names[0]).unwrap().dtype(), DType::F32);

        let reset = df.reset_index_in_budget(Some("idx"), &mut crate::MemoryBudget::unbounded()).unwrap();
        assert!(reset.has_column("idx"));
        assert!(df.reset_index_in_budget(Some(&names[0]), &mut crate::MemoryBudget::unbounded()).is_err());
    }
}
