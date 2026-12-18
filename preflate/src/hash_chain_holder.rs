/*---------------------------------------------------------------------------------------------
 *  Copyright (c) Microsoft Corporation. All rights reserved.
 *  Licensed under the Apache License, Version 2.0. See LICENSE.txt in the project root for license information.
 *  This software incorporates material from third parties. See NOTICE.txt for details.
 *--------------------------------------------------------------------------------------------*/

use crate::bit_helper::DebugHash;
use crate::deflate::deflate_constants::{MAX_MATCH, MIN_LOOKAHEAD, MIN_MATCH};
use crate::deflate::deflate_token::DeflateTokenReference;
use crate::estimator::add_policy_estimator::DictionaryAddPolicy;
use crate::estimator::preflate_parameter_estimator::{PreflateStrategy, TokenPredictorParameters};
use crate::hash_algorithm::{
    Crc32cHash, HashAlgorithm, HashImplementation, LibdeflateHash4, LibdeflateHash4Fast, MiniZHash,
    RandomVectorHash, ZlibNGHash, ZlibRotatingHash, ZlibRotatingHashFixed,
};
use crate::hash_chain::{HashChain, HashChainDefault, HashChainLibflate4, MAX_UPDATE_HASH_BATCH};
use crate::link_chain::{LinkChain, Links};
use crate::preflate_error::{ExitCode, Result, err_exit_code};
use crate::preflate_input::PreflateInput;

use std::cmp;
use std::sync::Arc;

#[derive(Debug, Copy, Clone)]
#[allow(dead_code)]
pub enum MatchResult {
    Success(DeflateTokenReference),
    NoInput,
    NoMoreMatchesFound,
}

/// Factory function to create a new HashChainHolder based on the parameters and returns
/// a boxed trait object. The reason for this is that this lets the compiler inline hash
/// implementation.
pub fn new_hash_chain_holder(params: &TokenPredictorParameters) -> Box<dyn HashChainHolder> {
    match params.hash_algorithm {
        HashAlgorithm::None => Box::<()>::default(),

        // most common Zlib combo, optimize with fixed parameters
        HashAlgorithm::Zlib {
            hash_mask: 0x7fff,
            hash_shift: 5,
        } => Box::new(HashChainHolderImpl::new(
            params,
            HashChainDefault::new(ZlibRotatingHashFixed::<5, 0x7fff> {}),
        )),

        HashAlgorithm::Zlib {
            hash_mask,
            hash_shift,
        } => Box::new(HashChainHolderImpl::new(
            params,
            HashChainDefault::new(ZlibRotatingHash {
                hash_mask,
                hash_shift,
            }),
        )),

        HashAlgorithm::MiniZFast => Box::new(HashChainHolderImpl::new(
            params,
            HashChainDefault::new(MiniZHash {}),
        )),

        HashAlgorithm::Libdeflate4 => {
            Box::new(HashChainHolderImpl::new(params, HashChainLibflate4::new()))
        }

        HashAlgorithm::Libdeflate4Fast => Box::new(HashChainHolderImpl::new(
            params,
            HashChainDefault::new(LibdeflateHash4Fast {}),
        )),

        HashAlgorithm::ZlibNG => Box::new(HashChainHolderImpl::new(
            params,
            HashChainDefault::new(ZlibNGHash {}),
        )),

        HashAlgorithm::RandomVector => Box::new(HashChainHolderImpl::new(
            params,
            HashChainDefault::new(RandomVectorHash {}),
        )),

        HashAlgorithm::Crc32cHash => Box::new(HashChainHolderImpl::new(
            params,
            HashChainDefault::new(Crc32cHash {}),
        )),
    }
}

/// Fills the Links of a chunk's data, prefix included, on the thread that calls it.
pub(crate) type LinkFiller = Box<dyn FnOnce(&[u8]) + Send>;

fn link_parts<H: HashImplementation + Sync + 'static, const SECONDARY: bool>(
    params: &TokenPredictorParameters,
    hash: H,
    links: &Arc<Links>,
) -> Option<(Box<dyn HashChainHolder>, LinkFiller)> {
    let filler = links.clone();
    Some((
        Box::new(HashChainHolderImpl::new(
            params,
            LinkChain::<H, SECONDARY>::new(links.clone(), hash),
        )),
        Box::new(move |data| filler.fill::<H, SECONDARY>(hash, data)),
    ))
}

/// A HashChainHolder that walks `links` (see link_chain.rs), and what fills them, for the
/// same hash as new_hash_chain_holder. Sound only where oracle::position_determined.
pub(crate) fn new_link_chain_holder(
    params: &TokenPredictorParameters,
    links: &Arc<Links>,
) -> Option<(Box<dyn HashChainHolder>, LinkFiller)> {
    match params.hash_algorithm {
        HashAlgorithm::None => None,
        HashAlgorithm::Zlib {
            hash_mask: 0x7fff,
            hash_shift: 5,
        } => link_parts::<_, false>(params, ZlibRotatingHashFixed::<5, 0x7fff> {}, links),
        HashAlgorithm::Zlib {
            hash_mask,
            hash_shift,
        } => link_parts::<_, false>(
            params,
            ZlibRotatingHash {
                hash_mask,
                hash_shift,
            },
            links,
        ),
        HashAlgorithm::MiniZFast => link_parts::<_, false>(params, MiniZHash {}, links),
        HashAlgorithm::Libdeflate4 => link_parts::<_, true>(params, LibdeflateHash4 {}, links),
        HashAlgorithm::Libdeflate4Fast => {
            link_parts::<_, false>(params, LibdeflateHash4Fast {}, links)
        }
        HashAlgorithm::ZlibNG => link_parts::<_, false>(params, ZlibNGHash {}, links),
        HashAlgorithm::RandomVector => link_parts::<_, false>(params, RandomVectorHash {}, links),
        HashAlgorithm::Crc32cHash => link_parts::<_, false>(params, Crc32cHash {}, links),
    }
}

/// trait that is not dependent on the HashImplementation so it can
/// be used in a concrete boxed type by the TokenPredictor
pub trait HashChainHolder: Send {
    /// updates the hash dictionary for a given length of matches.
    ///
    /// If this is a literal, then the update policy is to add all the bytes to the dictionary.
    fn update_hash(&mut self, length: u32, input: &PreflateInput);

    /// Adds `length` positions as that many literals would, at most MAX_UPDATE_HASH_BATCH.
    fn update_hash_each(&mut self, length: u32, input: &PreflateInput);

    /// searches the hash chain for a given match, returns the longest result found if any
    ///
    /// prev_len is the length of the previous match. We won't match anything shorter than that.
    /// max_depth is the maximum number of hops we will take in the hash chain
    fn match_token_0(&self, prev_len: u32, max_depth: u32, input: &PreflateInput) -> MatchResult;

    /// searches the hash chain for a given match, returns the longest result found if any.
    ///
    /// This is the lazy matching, so it starts at offset 1
    ///
    /// prev_len is the length of the previous match. We won't match anything shorter than that.
    /// max_depth is the maximum number of hops we will take in the hash chain
    fn match_token_1(&self, prev_len: u32, max_depth: u32, input: &PreflateInput) -> MatchResult;

    /// Tries to find the match by continuing on the hash chain, returns how many hops we went
    /// or none if it wasn't found
    fn calculate_hops(
        &self,
        target_reference: &DeflateTokenReference,
        input: &PreflateInput,
    ) -> Result<u32>;

    /// Does the inverse of calculate_hops, where we start from the predicted token and
    /// get the new distance based on the number of hops
    fn hop_match(&self, len: u32, hops: u32, input: &PreflateInput) -> Result<u32>;

    /// when we continue compression on a block, we won't have added the last
    /// n - 1 hashes to the dictionary. Add them here.
    fn add_missing_previous_hash(&mut self, input: &PreflateInput);

    /// see HashChain::start_at
    fn start_at(&mut self, pos: u64);

    /// see HashChain::restart_at
    fn restart_at(&mut self, pos: u64);

    /// debugging function to verify that the hash chain is correct
    #[allow(dead_code)]
    fn verify_hash(&self, _dist: Option<DeflateTokenReference>);

    fn checksum(&self, checksum: &mut DebugHash);
}

/// empty implementation of HashChainHolder if there is no dictionary
/// being used (for example the file is stored or huffman only encoded)
impl HashChainHolder for () {
    fn update_hash(&mut self, _length: u32, _input: &PreflateInput) {}

    fn update_hash_each(&mut self, _length: u32, _input: &PreflateInput) {}

    fn match_token_0(
        &self,
        _prev_len: u32,
        _max_depth: u32,
        _input: &PreflateInput,
    ) -> MatchResult {
        MatchResult::NoMoreMatchesFound
    }

    fn match_token_1(
        &self,
        _prev_len: u32,
        _max_depth: u32,
        _input: &PreflateInput,
    ) -> MatchResult {
        MatchResult::NoMoreMatchesFound
    }

    fn calculate_hops(
        &self,
        _target_reference: &DeflateTokenReference,
        _input: &PreflateInput,
    ) -> Result<u32> {
        unimplemented!()
    }

    fn hop_match(&self, _len: u32, _hops: u32, _input: &PreflateInput) -> Result<u32> {
        err_exit_code(
            ExitCode::InvalidPredictionData,
            "Reference correction requires a dictionary",
        )
    }

    fn add_missing_previous_hash(&mut self, _input: &PreflateInput) {}

    fn start_at(&mut self, _pos: u64) {}

    fn restart_at(&mut self, _pos: u64) {}

    fn verify_hash(&self, _dist: Option<DeflateTokenReference>) {}

    fn checksum(&self, _checksum: &mut DebugHash) {}
}

/// implemenation of HashChainHolder depends type of hash implemenatation
struct HashChainHolderImpl<H: HashChain> {
    hash: H,
    params: TokenPredictorParameters,
    window_bytes: u32,
}

impl<H: HashChain + Send + 'static> HashChainHolder for HashChainHolderImpl<H> {
    fn start_at(&mut self, pos: u64) {
        self.hash.start_at(pos);
    }

    fn restart_at(&mut self, pos: u64) {
        self.hash.restart_at(pos);
    }

    fn update_hash_each(&mut self, length: u32, input: &PreflateInput) {
        debug_assert!(length <= MAX_UPDATE_HASH_BATCH);

        if self.params.add_policy == DictionaryAddPolicy::AddFirstExcept4kBoundary {
            for i in 0..length {
                self.params.add_policy.update_hash(
                    input.cur_chars(i as i32),
                    input.pos() + u64::from(i),
                    1,
                    |input, pos, length| self.hash.update_hash(input, pos, length),
                );
            }
        } else {
            self.hash
                .update_hash(input.cur_chars(0), input.pos(), length);
        }
    }

    fn update_hash(&mut self, length: u32, input: &PreflateInput) {
        debug_assert!(length <= MAX_UPDATE_HASH_BATCH);

        self.params.add_policy.update_hash(
            input.cur_chars(0),
            input.pos(),
            length,
            |input, pos, length| {
                self.hash.update_hash(input, pos, length);
            },
        );
    }

    fn match_token_0(&self, prev_len: u32, max_depth: u32, input: &PreflateInput) -> MatchResult {
        self.match_token_offset::<0>(prev_len, max_depth, input)
    }

    fn match_token_1(&self, prev_len: u32, max_depth: u32, input: &PreflateInput) -> MatchResult {
        self.match_token_offset::<1>(prev_len, max_depth, input)
    }

    /// Tries to find the match by continuing on the hash chain, returns how many hops we went
    /// or none if it wasn't found
    fn calculate_hops(
        &self,
        target_reference: &DeflateTokenReference,
        input: &PreflateInput,
    ) -> Result<u32> {
        let max_len = std::cmp::min(input.remaining(), MAX_MATCH);

        if max_len < target_reference.len() {
            return err_exit_code(ExitCode::InvalidDeflate, "max_len < target_reference.len()");
        }
        if max_len < H::get_num_hash_bytes() as u32 {
            return err_exit_code(ExitCode::MatchNotFound, "Not enough input for hash lookup");
        }

        if max_len < H::min_lookup_bytes() as u32 {
            return err_exit_code(ExitCode::MatchNotFound, "too few bytes left to hash");
        }

        let max_chain_org = 0xffff; // max hash chain length
        let mut max_chain = max_chain_org; // max hash chain length
        let best_len = target_reference.len();
        let mut hops = 0;

        let cur_max_dist = std::cmp::min(input.bytes_before(), self.window_bytes);

        for dist in self.hash.iterate::<0>(input) {
            if dist > cur_max_dist {
                break;
            }

            let match_pos = input.cur_chars(-(dist as i32));
            let match_length = prefix_compare(match_pos, input.cur_chars(0), best_len);

            if match_length >= 3 && match_length >= best_len {
                hops += 1;
            }

            if dist >= target_reference.dist() {
                if dist == target_reference.dist() {
                    return Ok(hops);
                } else {
                    break;
                }
            }

            if max_chain <= 1 {
                break;
            }

            max_chain -= 1;
        }
        err_exit_code(ExitCode::MatchNotFound, "no match found")
    }

    /// Does the inverse of calculate_hops, where we start from the predicted token and
    /// get the new distance based on the number of hops
    fn hop_match(&self, len: u32, hops: u32, input: &PreflateInput) -> Result<u32> {
        let max_len = std::cmp::min(input.remaining(), MAX_MATCH);
        if max_len < len {
            return err_exit_code(ExitCode::RecompressFailed, "not enough data left to match");
        }
        if max_len < H::get_num_hash_bytes() as u32 {
            return err_exit_code(
                ExitCode::RecompressFailed,
                "Not enough input for hash lookup",
            );
        }

        if max_len < H::min_lookup_bytes() as u32 {
            return err_exit_code(ExitCode::RecompressFailed, "too few bytes left to hash");
        }

        let cur_max_dist = std::cmp::min(input.bytes_before(), self.window_bytes);
        let mut current_hop = 0;

        for dist in self.hash.iterate::<0>(input) {
            if dist > cur_max_dist {
                break;
            }

            let match_length =
                prefix_compare(input.cur_chars(-(dist as i32)), input.cur_chars(0), len);

            if match_length >= 3 && match_length >= len {
                current_hop += 1;
                if current_hop == hops {
                    return Ok(dist);
                }
            }
        }

        err_exit_code(ExitCode::RecompressFailed, "no match found")
    }

    /// adds the hashes that couldn't be added because we were at the boundary.
    fn add_missing_previous_hash(&mut self, input: &PreflateInput) {
        let length = (H::get_num_hash_bytes() as u32 - 1).min(input.available_history());
        if length == 0 {
            return;
        }

        self.hash.update_hash(
            input.cur_chars(-(length as i32)),
            input.pos() - u64::from(length),
            length,
        );
    }

    /// debugging function to verify that the hash chain is correct
    #[allow(dead_code)]
    fn verify_hash(&self, _dist: Option<DeflateTokenReference>) {
        //self.hash.verify_hash(dist, &self.input);
    }

    #[allow(dead_code)]
    fn checksum(&self, checksum: &mut DebugHash) {
        self.hash.checksum(checksum);
    }
}

// Read the two bytes starting at pos and interpret them as an u16.
#[inline(always)]
fn read_u16_le(slice: &[u8], pos: usize) -> u16 {
    // The compiler is smart enough to optimize this into an unaligned load.
    u16::from_le_bytes((&slice[pos..pos + 2]).try_into().unwrap())
}

// Read the two bytes starting at pos and interpret them as an u32.
#[inline(always)]
fn read_u32_le(slice: &[u8], pos: usize) -> u32 {
    // The compiler is smart enough to optimize this into an unaligned load.
    u32::from_le_bytes((&slice[pos..pos + 4]).try_into().unwrap())
}

impl<H: HashChain> HashChainHolderImpl<H> {
    pub fn new(params: &TokenPredictorParameters, hash: H) -> Self {
        Self {
            hash,
            window_bytes: 1 << params.window_bits,
            params: *params,
        }
    }

    #[inline]
    fn match_token_offset<const OFFSET: u32>(
        &self,
        prev_len: u32,
        max_depth: u32,
        input: &PreflateInput,
    ) -> MatchResult {
        let start_pos = input.pos() + u64::from(OFFSET);
        let max_len = (input.total_length() - start_pos).min(u64::from(MAX_MATCH)) as u32;
        if max_len
            < std::cmp::max(
                prev_len + 1,
                std::cmp::max(H::min_lookup_bytes() as u32, MIN_MATCH),
            )
        {
            return MatchResult::NoInput;
        }

        let hist_to_start = input.bytes_before() + OFFSET;
        let max_dist_to_start = hist_to_start
            - if self.params.matches_to_start_detected {
                0
            } else {
                1
            };

        let cur_max_dist_hop0;
        let cur_max_dist_hop1_plus;
        if self.params.very_far_matches_detected {
            cur_max_dist_hop0 = cmp::min(max_dist_to_start, self.window_bytes);
            cur_max_dist_hop1_plus = cur_max_dist_hop0;
        } else {
            match self.params.strategy {
                PreflateStrategy::HuffOnly | PreflateStrategy::Store => {
                    return MatchResult::NoMoreMatchesFound;
                }
                PreflateStrategy::RleOnly => {
                    cur_max_dist_hop0 = 1;
                    cur_max_dist_hop1_plus = 1;
                }
                _ => {
                    let max_dist: u32 = self.window_bytes - MIN_LOOKAHEAD + 1;
                    cur_max_dist_hop0 = cmp::min(max_dist_to_start, max_dist);
                    cur_max_dist_hop1_plus = cmp::min(max_dist_to_start, max_dist - 1);
                }
            }
        }

        let nice_length = std::cmp::min(self.params.nice_length, max_len);

        let best_len = prev_len.max(1);

        let iter = self.hash.iterate::<OFFSET>(input);

        match_less3::<OFFSET>(
            input,
            max_len,
            cur_max_dist_hop0,
            cur_max_dist_hop1_plus,
            nice_length,
            max_depth,
            best_len,
            iter,
        )
    }
}

/// searches for a match that is at least 3 bytes long
#[inline]
fn match_less3<const OFFSET: u32>(
    input: &PreflateInput<'_>,
    max_len: u32,
    cur_max_dist_hop0: u32,
    cur_max_dist_hop1_plus: u32,
    nice_length: u32,
    mut max_chain: u32,
    best_len: u32,
    mut iter: impl Iterator<Item = u32>,
) -> MatchResult {
    if max_chain == 0 {
        return MatchResult::NoMoreMatchesFound;
    }

    // every candidate starts at most cur_max_dist_hop0 back, within the text, and is read up
    // to max_len on
    let (w, at) = input.window(
        cur_max_dist_hop0
            .saturating_sub(OFFSET)
            .min(input.bytes_before()),
        OFFSET + max_len,
    );
    let input_chars = &w[at + OFFSET as usize..];

    // look at last two characters of best length so far
    let c0 = read_u16_le(input_chars, (best_len - 1) as usize);
    let check = (best_len - 1) as usize;

    let mut best = MatchResult::NoMoreMatchesFound;
    let mut max_dist = cur_max_dist_hop0;

    while let Some(dist) = iter.next() {
        if dist > max_dist {
            break;
        }

        max_dist = cur_max_dist_hop1_plus;

        let start = at + OFFSET as usize - dist as usize;

        if read_u16_le(w, start + check) == c0 {
            let match_start = &w[start..];
            let match_length = prefix_compare(match_start, input_chars, max_len);

            if match_length >= 3 && match_length > best_len {
                best = MatchResult::Success(DeflateTokenReference::new(match_length, dist));

                if match_length >= nice_length || match_length == max_len {
                    break;
                }

                max_chain -= 1;
                if max_chain == 0 {
                    break;
                }

                match_4::<OFFSET>(
                    w,
                    at + OFFSET as usize,
                    max_len,
                    max_dist,
                    nice_length,
                    max_chain,
                    match_length,
                    iter,
                    &mut best,
                );
                return best;
            }
        }

        max_chain -= 1;

        if max_chain == 0 {
            break;
        }
    }
    best
}

/// Once we know that we have a least a 3 byte match, we can be faster by comparing 4 bytes at a time
#[inline]
fn match_4<const OFFSET: u32>(
    w: &[u8],
    at: usize,
    max_len: u32,
    max_dist: u32,
    nice_length: u32,
    mut max_chain: u32,
    mut best_len: u32,
    mut iter: impl Iterator<Item = u32>,
    best: &mut MatchResult,
) {
    let input_chars = &w[at..];

    // look at last 3 characters of best length so far + 1 because we want to improve the match
    let mut check = (best_len - 3) as usize;
    let mut c0 = read_u32_le(input_chars, check);

    while let Some(dist) = iter.next() {
        if dist > max_dist {
            break;
        }

        let start = at - dist as usize;

        if read_u32_le(w, start + check) == c0 {
            let match_start = &w[start..];
            let match_length = prefix_compare(match_start, input_chars, max_len);

            if match_length > best_len {
                *best = MatchResult::Success(DeflateTokenReference::new(match_length, dist));

                if match_length >= nice_length || match_length == max_len {
                    break;
                }

                best_len = match_length;

                check = (best_len - 3) as usize;
                c0 = read_u32_le(input_chars, check);
            }
        }

        max_chain -= 1;

        if max_chain == 0 {
            break;
        }
    }
}

#[inline(always)]
fn prefix_compare(s1: &[u8], s2: &[u8], max_len: u32) -> u32 {
    if max_len == 258 {
        prefix_compare_fast(s1, s2)
    } else {
        prefix_cmp_odd_size(max_len, s1, s2)
    }
}

#[inline(always)]
fn prefix_compare_fast(s1: &[u8], s2: &[u8]) -> u32 {
    assert!(s1.len() >= 258 && s2.len() >= 258);
    for i in 0..32 {
        let c = comp_8_bytes(
            &s1[(i * 8) as usize..(i * 8 + 8) as usize],
            &s2[(i * 8) as usize..(i * 8 + 8) as usize],
        );
        if c != 0 {
            return calc_diff(c) + (i * 8);
        }
    }
    if s1[256] != s2[256] {
        return 256;
    }
    if s1[257] != s2[257] {
        return 257;
    }
    return 258;
}

#[inline(never)]
fn prefix_cmp_odd_size(max_len: u32, s1: &[u8], s2: &[u8]) -> u32 {
    assert!(
        max_len >= 3 && s1.len() >= max_len as usize && s2.len() >= max_len as usize,
        "maxlen:{}, s1:{}, s2:{}",
        max_len,
        s1.len(),
        s2.len()
    );

    if read_u16_le(s1, 0) != read_u16_le(s2, 0) {
        return 0;
    }

    let mut match_len = 2;
    // Initialize with the length of the fixed prefix
    for i in 2..max_len {
        if s1[i as usize] != s2[i as usize] {
            break;
        }
        match_len = i + 1;
    }

    match_len
}

fn comp_8_bytes(s1: &[u8], s2: &[u8]) -> u64 {
    let a = u64::from_le_bytes(s1[0..8].try_into().unwrap());
    let b = u64::from_le_bytes(s2[0..8].try_into().unwrap());
    a ^ b
}

fn calc_diff(diff: u64) -> u32 {
    if diff != 0 {
        return diff.trailing_zeros() / 8;
    }
    return 8;
}

/// The search as it was before it was tuned, kept to check that every result is unchanged.
#[cfg(test)]
mod reference {
    use super::*;

    pub(super) fn match_token_offset<const OFFSET: u32, H: HashChain>(
        holder: &HashChainHolderImpl<H>,
        prev_len: u32,
        max_depth: u32,
        input: &PreflateInput,
    ) -> MatchResult {
        let start_pos = input.pos() + u64::from(OFFSET);
        let max_len = (input.total_length() - start_pos).min(u64::from(MAX_MATCH)) as u32;
        if max_len
            < std::cmp::max(
                prev_len + 1,
                std::cmp::max(H::min_lookup_bytes() as u32, MIN_MATCH),
            )
        {
            return MatchResult::NoInput;
        }

        let hist_to_start = input.bytes_before() + OFFSET;
        let max_dist_to_start = hist_to_start
            - if holder.params.matches_to_start_detected {
                0
            } else {
                1
            };

        let cur_max_dist_hop0;
        let cur_max_dist_hop1_plus;
        if holder.params.very_far_matches_detected {
            cur_max_dist_hop0 = cmp::min(max_dist_to_start, holder.window_bytes);
            cur_max_dist_hop1_plus = cur_max_dist_hop0;
        } else {
            match holder.params.strategy {
                PreflateStrategy::HuffOnly | PreflateStrategy::Store => {
                    return MatchResult::NoMoreMatchesFound;
                }
                PreflateStrategy::RleOnly => {
                    cur_max_dist_hop0 = 1;
                    cur_max_dist_hop1_plus = 1;
                }
                _ => {
                    let max_dist: u32 = holder.window_bytes - MIN_LOOKAHEAD + 1;
                    cur_max_dist_hop0 = cmp::min(max_dist_to_start, max_dist);
                    cur_max_dist_hop1_plus = cmp::min(max_dist_to_start, max_dist - 1);
                }
            }
        }

        let nice_length = std::cmp::min(holder.params.nice_length, max_len);

        let best_len = prev_len.max(1);

        let iter = holder.hash.iterate::<OFFSET>(input);

        match_less3::<OFFSET>(
            input,
            max_len,
            cur_max_dist_hop0,
            cur_max_dist_hop1_plus,
            nice_length,
            max_depth,
            best_len,
            iter,
        )
    }

    /// searches for a match that is at least 3 bytes long
    #[inline]
    fn match_less3<const OFFSET: u32>(
        input: &PreflateInput<'_>,
        max_len: u32,
        cur_max_dist_hop0: u32,
        cur_max_dist_hop1_plus: u32,
        nice_length: u32,
        mut max_chain: u32,
        best_len: u32,
        mut iter: impl Iterator<Item = u32>,
    ) -> MatchResult {
        if max_chain == 0 {
            return MatchResult::NoMoreMatchesFound;
        }

        let input_chars = input.cur_chars(OFFSET as i32);

        // look at last two characters of best length so far
        let c0 = read_u16_le(input_chars, (best_len - 1) as usize);

        let mut best = MatchResult::NoMoreMatchesFound;
        let mut max_dist = cur_max_dist_hop0;

        while let Some(dist) = iter.next() {
            if dist > max_dist {
                break;
            }

            max_dist = cur_max_dist_hop1_plus;

            let match_start = input.cur_chars(OFFSET as i32 - dist as i32);

            if read_u16_le(match_start, (best_len - 1) as usize) == c0 {
                let match_length = prefix_compare(match_start, input_chars, max_len);

                if match_length >= 3 && match_length > best_len {
                    best = MatchResult::Success(DeflateTokenReference::new(match_length, dist));

                    if match_length >= nice_length || match_length == max_len {
                        break;
                    }

                    max_chain -= 1;
                    if max_chain == 0 {
                        break;
                    }

                    match_4::<OFFSET>(
                        input,
                        max_len,
                        max_dist,
                        nice_length,
                        max_chain,
                        match_length,
                        iter,
                        &mut best,
                    );
                    return best;
                }
            }

            max_chain -= 1;

            if max_chain == 0 {
                break;
            }
        }
        best
    }

    /// Once we know that we have a least a 3 byte match, we can be faster by comparing 4 bytes at a time
    #[inline]
    fn match_4<const OFFSET: u32>(
        input: &PreflateInput<'_>,
        max_len: u32,
        max_dist: u32,
        nice_length: u32,
        mut max_chain: u32,
        mut best_len: u32,
        mut iter: impl Iterator<Item = u32>,
        best: &mut MatchResult,
    ) {
        let input_chars = input.cur_chars(OFFSET as i32);

        // look at last 3 characters of best length so far + 1 because we want to improve the match
        let mut c0 = read_u32_le(input_chars, (best_len - 3) as usize);

        while let Some(dist) = iter.next() {
            if dist > max_dist {
                break;
            }

            let match_start = input.cur_chars(OFFSET as i32 - dist as i32);

            if read_u32_le(match_start, (best_len - 3) as usize) == c0 {
                let match_length = prefix_compare(match_start, input_chars, max_len);

                if match_length > best_len {
                    *best = MatchResult::Success(DeflateTokenReference::new(match_length, dist));

                    if match_length >= nice_length || match_length == max_len {
                        break;
                    }

                    best_len = match_length;

                    c0 = read_u32_le(input_chars, (best_len - 3) as usize);
                }
            }

            max_chain -= 1;

            if max_chain == 0 {
                break;
            }
        }
    }

    #[inline(always)]
    fn prefix_compare(s1: &[u8], s2: &[u8], max_len: u32) -> u32 {
        if max_len == 258 {
            prefix_compare_fast(s1, s2)
        } else {
            prefix_cmp_odd_size(max_len, s1, s2)
        }
    }

    #[inline(always)]
    fn prefix_compare_fast(s1: &[u8], s2: &[u8]) -> u32 {
        assert!(s1.len() >= 258 && s2.len() >= 258);
        for i in 0..32 {
            let c = comp_8_bytes(
                &s1[(i * 8) as usize..(i * 8 + 8) as usize],
                &s2[(i * 8) as usize..(i * 8 + 8) as usize],
            );
            if c != 0 {
                return calc_diff(c) + (i * 8);
            }
        }
        if s1[256] != s2[256] {
            return 256;
        }
        if s1[257] != s2[257] {
            return 257;
        }
        return 258;
    }

    #[inline(never)]
    fn prefix_cmp_odd_size(max_len: u32, s1: &[u8], s2: &[u8]) -> u32 {
        assert!(
            max_len >= 3 && s1.len() >= max_len as usize && s2.len() >= max_len as usize,
            "maxlen:{}, s1:{}, s2:{}",
            max_len,
            s1.len(),
            s2.len()
        );

        if read_u16_le(s1, 0) != read_u16_le(s2, 0) {
            return 0;
        }

        let mut match_len = 2;
        // Initialize with the length of the fixed prefix
        for i in 2..max_len {
            if s1[i as usize] != s2[i as usize] {
                break;
            }
            match_len = i + 1;
        }

        match_len
    }

    fn comp_8_bytes(s1: &[u8], s2: &[u8]) -> u64 {
        let a = u64::from_le_bytes(s1[0..8].try_into().unwrap());
        let b = u64::from_le_bytes(s2[0..8].try_into().unwrap());
        a ^ b
    }

    fn calc_diff(diff: u64) -> u32 {
        if diff != 0 {
            return diff.trailing_zeros() / 8;
        }
        return 8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deflate::deflate_reader::parse_deflate_whole;
    use crate::estimator::preflate_parameter_estimator::estimate_preflate_parameters;
    use crate::preflate_input::PlainText;

    #[test]
    fn short_prefix_adds_available_hashes() {
        let (contents, fixture_text) = parse_deflate_whole(&[1, 0, 0, 255, 255]).unwrap();
        let mut params = estimate_preflate_parameters(&contents, &fixture_text).unwrap();
        params.window_bits = 15;
        params.hash_algorithm = HashAlgorithm::Libdeflate4Fast;

        for prefix in [b"".as_slice(), b"a", b"aa"] {
            let mut text = PlainText::new_with_data(prefix.to_vec());
            text.shrink_to_dictionary();
            text.append(b"aaaa");
            let input = PreflateInput::new(&text);
            let mut holder =
                HashChainHolderImpl::new(&params, HashChainDefault::new(LibdeflateHash4Fast {}));

            holder.add_missing_previous_hash(&input);
            if !prefix.is_empty() {
                assert_eq!(
                    holder
                        .calculate_hops(&DeflateTokenReference::new(3, 1), &input)
                        .unwrap(),
                    1
                );
            }
        }
    }

    #[test]
    fn zero_depth_does_not_walk_hash_chain() {
        let plain_text = PlainText::new_with_data(b"aaab".to_vec());
        let mut input = PreflateInput::new(&plain_text);
        input.advance(1);

        assert!(matches!(
            match_less3::<0>(&input, 3, 1, 1, 3, 0, 1, std::iter::once(1)),
            MatchResult::NoMoreMatchesFound
        ));
    }

    #[test]
    fn missing_dictionary_match_returns_error_instead_of_panicking() {
        let (contents, plain_text) = parse_deflate_whole(&[1, 0, 0, 255, 255]).unwrap();
        let params = estimate_preflate_parameters(&contents, &plain_text).unwrap();
        let text = PlainText::new_with_data(b"aaaa".to_vec());
        let mut input = PreflateInput::new(&text);
        input.advance(1);
        let reference = DeflateTokenReference::new(3, 1);

        let normal = HashChainHolderImpl::new(&params, HashChainDefault::new(MiniZHash {}));
        assert_eq!(
            normal
                .calculate_hops(&reference, &input)
                .unwrap_err()
                .exit_code(),
            ExitCode::MatchNotFound
        );

        let libdeflate = HashChainHolderImpl::new(&params, HashChainLibflate4::new());
        assert_eq!(
            libdeflate
                .calculate_hops(&reference, &input)
                .unwrap_err()
                .exit_code(),
            ExitCode::MatchNotFound
        );
        assert_eq!(
            libdeflate.hop_match(3, 1, &input).unwrap_err().exit_code(),
            ExitCode::RecompressFailed
        );
    }

    /// Every search gives what the untuned search (reference) gives, for each hash chain,
    /// over text, binary, incompressible and highly repetitive input, along a token path like
    /// the predictor's, with parameters drawn across window sizes, strategies, the
    /// far-match flags, nice lengths, depths and add policies.
    #[test]
    fn search_matches_reference() {
        use crate::estimator::add_policy_estimator::DictionaryAddPolicy;
        use crate::utils::read_file;

        struct Rng(u64);
        impl Rng {
            fn next(&mut self) -> u64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0
            }
            fn pick<T: Copy>(&mut self, v: &[T]) -> T {
                v[self.next() as usize % v.len()]
            }
        }
        let mut r = Rng(0x2545f4914f6cdd1d);

        let mut repetitive = Vec::new();
        while repetitive.len() < 1 << 16 {
            match r.next() % 5 {
                0 => repetitive.extend(std::iter::repeat_n(
                    r.next() as u8,
                    (r.next() % 600) as usize,
                )),
                1 | 2 if repetitive.len() > 8 => {
                    let d = 1 + r.next() as usize % repetitive.len().min(40000);
                    for _ in 0..3 + r.next() % 300 {
                        repetitive.push(repetitive[repetitive.len() - d]);
                    }
                }
                3 => repetitive.extend((0..r.next() % 8).map(|_| b'a' + (r.next() % 3) as u8)),
                _ => repetitive.push(r.next() as u8),
            }
        }
        let random: Vec<u8> = (0..1 << 14).map(|_| r.next() as u8).collect();
        let inputs = [
            read_file("pptxplaintext.bin"),
            read_file("sample1.bin"),
            read_file("compressed2.jpg"),
            random,
            repetitive,
        ];

        let (contents, text) =
            parse_deflate_whole(&read_file("compressed_zlib_level6.deflate")).unwrap();
        let base = estimate_preflate_parameters(&contents, &text).unwrap();
        let hashes = [
            HashAlgorithm::Zlib {
                hash_mask: 0x7fff,
                hash_shift: 5,
            },
            HashAlgorithm::Zlib {
                hash_mask: 0x1ff,
                hash_shift: 3,
            },
            HashAlgorithm::MiniZFast,
            HashAlgorithm::Libdeflate4,
            HashAlgorithm::Libdeflate4Fast,
            HashAlgorithm::ZlibNG,
            HashAlgorithm::RandomVector,
            HashAlgorithm::Crc32cHash,
        ];
        let mut searches = 0;
        for case in 0..96 {
            let mut params = base;
            params.hash_algorithm = hashes[case % hashes.len()];
            params.window_bits = r.pick(&[9, 10, 12, 15]);
            params.strategy = r.pick(&[
                PreflateStrategy::Default,
                PreflateStrategy::Default,
                PreflateStrategy::RleOnly,
            ]);
            params.very_far_matches_detected = r.next() % 2 == 0;
            params.matches_to_start_detected = r.next() % 2 == 0;
            params.nice_length = r.pick(&[3, 8, 32, 128, 258]);
            params.max_chain = r.pick(&[1, 4, 32, 128, 4096]);
            params.add_policy = r.pick(&[
                DictionaryAddPolicy::AddAll,
                DictionaryAddPolicy::AddFirst(4),
                DictionaryAddPolicy::AddFirstAndLast(16),
            ]);
            let input = &inputs[case % inputs.len()];
            let start = r.next() as usize % (input.len() - (12 << 10));
            let text = &input[start..start + (12 << 10)];
            searches += match params.hash_algorithm {
                HashAlgorithm::Zlib {
                    hash_mask: 0x7fff,
                    hash_shift: 5,
                } => compare(
                    &params,
                    HashChainDefault::new(ZlibRotatingHashFixed::<5, 0x7fff> {}),
                    text,
                    &mut r,
                ),
                HashAlgorithm::Zlib {
                    hash_mask,
                    hash_shift,
                } => compare(
                    &params,
                    HashChainDefault::new(ZlibRotatingHash {
                        hash_mask,
                        hash_shift,
                    }),
                    text,
                    &mut r,
                ),
                HashAlgorithm::MiniZFast => {
                    compare(&params, HashChainDefault::new(MiniZHash {}), text, &mut r)
                }
                HashAlgorithm::Libdeflate4 => {
                    compare(&params, HashChainLibflate4::new(), text, &mut r)
                }
                HashAlgorithm::Libdeflate4Fast => compare(
                    &params,
                    HashChainDefault::new(LibdeflateHash4Fast {}),
                    text,
                    &mut r,
                ),
                HashAlgorithm::ZlibNG => {
                    compare(&params, HashChainDefault::new(ZlibNGHash {}), text, &mut r)
                }
                HashAlgorithm::RandomVector => compare(
                    &params,
                    HashChainDefault::new(RandomVectorHash {}),
                    text,
                    &mut r,
                ),
                HashAlgorithm::Crc32cHash => {
                    compare(&params, HashChainDefault::new(Crc32cHash {}), text, &mut r)
                }
                HashAlgorithm::None => unreachable!(),
            };
        }
        assert!(searches > 1_000_000, "{searches}");

        /// Walks `text` a token at a time, comparing searches of several prev_len and depths
        /// at each byte; returns how many it compared.
        fn compare<H: HashChain + Send + 'static>(
            params: &TokenPredictorParameters,
            chain: H,
            text: &[u8],
            r: &mut Rng,
        ) -> usize {
            let plain = PlainText::new_with_data(text.to_vec());
            let mut input = PreflateInput::new(&plain);
            let mut holder = HashChainHolderImpl::new(params, chain);
            let mut n = 0;
            // the predictor never searches the first byte, with nothing before it
            holder.update_hash(1, &input);
            input.advance(1);
            while input.remaining() > 0 {
                let depths = [
                    params.max_chain,
                    params.max_chain >> 2,
                    0,
                    1 + (r.next() % 16) as u32,
                ];
                let mut step = 1;
                for (i, &depth) in depths.iter().enumerate() {
                    let prev_len = if i == 0 { 0 } else { (r.next() % 6) as u32 };
                    let got = holder.match_token_0(prev_len, depth, &input);
                    let want =
                        reference::match_token_offset::<0, H>(&holder, prev_len, depth, &input);
                    assert_eq!(
                        format!("{got:?}"),
                        format!("{want:?}"),
                        "offset 0 at {}",
                        input.pos()
                    );
                    n += 1;
                    if i == 0 {
                        if let MatchResult::Success(m) = got {
                            step = m.len();
                        }
                    }
                }
                // as the predictor calls it: after a match of at least MIN_MATCH, 2 bytes past it
                for prev_len in [3, 4, 7, 20, step.max(3)] {
                    if input.remaining() < prev_len + 2 {
                        continue;
                    }
                    let depth = depths[(r.next() % 4) as usize];
                    let got = holder.match_token_1(prev_len, depth, &input);
                    let want =
                        reference::match_token_offset::<1, H>(&holder, prev_len, depth, &input);
                    assert_eq!(
                        format!("{got:?}"),
                        format!("{want:?}"),
                        "offset 1 at {}",
                        input.pos()
                    );
                    n += 1;
                }
                // literals sometimes even after a match, so lazy and literal paths both occur
                if r.next() % 4 == 0 {
                    step = 1;
                }
                holder.update_hash(step, &input);
                input.advance(step);
            }
            n
        }
    }
}
