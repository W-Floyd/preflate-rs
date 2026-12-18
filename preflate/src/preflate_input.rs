/*---------------------------------------------------------------------------------------------
 *  Copyright (c) Microsoft Corporation. All rights reserved.
 *  Licensed under the Apache License, Version 2.0. See LICENSE.txt in the project root for license information.
 *  This software incorporates material from third parties. See NOTICE.txt for details.
 *--------------------------------------------------------------------------------------------*/

use crate::{
    ExitCode,
    preflate_error::{Result, err_exit_code},
};

/// represents the uncompressed data, including a prefix that is may be referenced by
/// the compressed data. The prefix data is only visible via the PreflateInput struct.
pub struct PlainText {
    /// the entire data, including the prefix
    data: Vec<u8>,

    /// how long the prefix is, after this the data starts
    prefix_length: i32,

    /// position of text() in the whole stream; u64 since chunked streams pass 4 GiB
    pos_offset: u64,
}

impl std::fmt::Debug for PlainText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "PlainText {{ prefix_length: {}, pos_offset:{} data: len={} }}",
            self.prefix_length,
            self.pos_offset,
            self.data.len()
        )
    }
}

impl Clone for PlainText {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            prefix_length: self.prefix_length,
            pos_offset: self.pos_offset,
        }
    }
}

impl PlainText {
    pub fn new() -> Self {
        Self {
            data: Vec::new(),
            prefix_length: 0,
            pos_offset: 0,
        }
    }

    /// returns the dictionary to be used as a prefix for the next compression, which
    /// is a maximum of 32KB in size.
    pub fn shrink_to_dictionary(&mut self) {
        self.pos_offset += self.len() as u64;

        let amount_to_keep = self.data.len().min(32768);

        self.data.drain(..self.data.len() - amount_to_keep);
        self.prefix_length = self.data.len() as i32;
    }

    pub fn new_with_data(data: Vec<u8>) -> Self {
        Self {
            data,
            prefix_length: 0,
            pos_offset: 0,
        }
    }

    /// `text` at stream position `pos`, after the dictionary `prefix` that precedes it.
    pub(crate) fn with_prefix(prefix: &[u8], text: &[u8], pos: u64) -> Self {
        let mut data = Vec::with_capacity(prefix.len() + text.len());
        data.extend_from_slice(prefix);
        data.extend_from_slice(text);
        Self {
            data,
            prefix_length: prefix.len() as i32,
            pos_offset: pos,
        }
    }

    /// A copy of the prefix and text[..end].
    pub(crate) fn head(&self, end: usize) -> Self {
        Self {
            data: self.data[..self.prefix_length as usize + end].to_vec(),
            prefix_length: self.prefix_length,
            pos_offset: self.pos_offset,
        }
    }

    /// A copy of text[start..end], without a prefix, at its place in the stream.
    pub(crate) fn slice(&self, start: usize, end: usize) -> Self {
        let p = self.prefix_length as usize;
        Self {
            data: self.data[p + start..p + end].to_vec(),
            prefix_length: 0,
            pos_offset: self.pos_offset + start as u64,
        }
    }

    pub fn len(&self) -> usize {
        self.data.len() - (self.prefix_length as usize)
    }

    /// PreflateInput indexes the data held at once with i32, whatever the stream position.
    pub fn check_growth(&self, amount: usize) -> Result<()> {
        if amount > (i32::MAX as usize).saturating_sub(self.data.len()) {
            return err_exit_code(
                ExitCode::PlainTextWindowLimit,
                "Plaintext held at once exceeds 2 GiB",
            );
        }
        Ok(())
    }

    /// How much check_growth allows.
    pub fn growth_room(&self) -> usize {
        (i32::MAX as usize).saturating_sub(self.data.len())
    }

    /// the total length of the data from the beginning
    pub fn total_length(&self) -> u64 {
        self.pos_offset + self.len() as u64
    }

    /// the data excluding the prefix
    pub fn text(&self) -> &[u8] {
        &self.data[self.prefix_length as usize..]
    }

    /// the prefix followed by the text
    pub(crate) fn prefix_and_text(&self) -> &[u8] {
        &self.data
    }

    pub fn prefix(&self) -> &[u8] {
        &self.data[0..self.prefix_length as usize]
    }

    pub fn truncate(&mut self, len: usize) {
        self.data.truncate(self.prefix_length as usize + len);
    }

    pub fn push(&mut self, c: u8) {
        self.data.push(c);
    }

    pub fn append(&mut self, data: &[u8]) {
        self.data.extend_from_slice(data);
    }

    pub fn append_iter(&mut self, data: impl Iterator<Item = u8>) {
        self.data.extend(data);
    }

    /// writes a reference to the buffer, which copies the text from a previous location
    /// to the current location. In most cases this is non-overlapping, but there are some
    /// cases where there is overlap between the source and destination.
    #[inline(always)]
    pub fn append_reference(&mut self, dist: u32, len: u32) -> Result<()> {
        if dist == 0 || dist as usize > self.data.len() {
            return err_exit_code(ExitCode::InvalidDeflate, "Invalid distance in reference");
        }

        if dist == 1 {
            // special case for distance 1, just repeat the last byte n times
            let byte = self.data[self.data.len() - 1];
            self.data.resize(self.data.len() + len as usize, byte);
        } else if dist >= 16 {
            self.append_words::<16>(dist as usize, len as usize);
        } else if dist >= 8 {
            self.append_words::<8>(dist as usize, len as usize);
        } else if dist >= len {
            // no overlap
            self.data.extend_from_within(
                self.data.len() - dist as usize..self.data.len() - dist as usize + len as usize,
            );
        } else {
            // general case, rarely called, copy one character at a time
            let start = self.data.len() - dist as usize;

            self.data.reserve(len as usize);

            for i in 0..len {
                let byte = self.data[start + i as usize];
                self.data.push(byte);
            }
        }
        Ok(())
    }

    /// A memmove call per reference costs more than the copy, which is mostly short, so this
    /// appends fixed-size words and drops what the last overshoots. With dist >= W each word
    /// reads only bytes already written, even where source and destination overlap.
    #[inline(always)]
    fn append_words<const W: usize>(&mut self, dist: usize, len: usize) {
        let end = self.data.len() + len;
        self.data.reserve(len + W);
        let mut src = self.data.len() - dist;
        while self.data.len() < end {
            let word: [u8; W] = self.data[src..src + W].try_into().unwrap();
            self.data.extend_from_slice(&word);
            src += W;
        }
        self.data.truncate(end);
    }
}

#[derive(Clone, Debug)]
pub struct PreflateInput<'a> {
    data: &'a PlainText,
    pos: i32,
}

impl<'a> PreflateInput<'a> {
    pub fn new(v: &'a PlainText) -> Self {
        PreflateInput {
            data: v,
            pos: v.prefix_length,
        }
    }

    /// Starts at the beginning of the prefix instead of the text.
    pub(crate) fn new_at_prefix(v: &'a PlainText) -> Self {
        PreflateInput { data: v, pos: 0 }
    }

    /// The text from `before` bytes back to `after` bytes on, and where the current byte is
    /// in it.
    #[inline(always)]
    pub(crate) fn window(&self, before: u32, after: u32) -> (&[u8], usize) {
        let p = self.pos as usize;
        (
            &self.data.data[p - before as usize..p + after as usize],
            before as usize,
        )
    }

    /// The same input `n` bytes back.
    pub(crate) fn rewound(&self, n: u32) -> Self {
        debug_assert!(n <= self.pos as u32);
        PreflateInput {
            data: self.data,
            pos: self.pos - n as i32,
        }
    }

    pub(crate) fn available_history(&self) -> u32 {
        self.pos as u32
    }

    #[inline(always)]
    pub fn pos(&self) -> u64 {
        (self.data.pos_offset + self.pos as u64) - self.data.prefix_length as u64
    }

    /// total length of the data all the way back to the beginning
    #[inline(always)]
    pub fn total_length(&self) -> u64 {
        self.data.total_length()
    }

    #[inline(always)]
    pub fn cur_chars(&self, offset: i32) -> &[u8] {
        &self.data.data[(self.pos + offset) as usize..]
    }

    #[inline(always)]
    pub fn cur_char(&self, offset: i32) -> u8 {
        self.data.data[(self.pos + offset) as usize]
    }

    #[inline(always)]
    pub fn advance(&mut self, l: u32) {
        self.pos += l as i32;
        debug_assert!((self.pos) <= self.data.data.len() as i32);
    }

    #[inline(always)]
    pub fn remaining(&self) -> u32 {
        (self.data.data.len() as i32 - self.pos) as u32
    }

    #[inline(always)]
    pub fn bytes_before(&self) -> u32 {
        self.pos as u32
    }
}

#[test]
fn test_length_behavior() {
    let mut data = PlainText::new_with_data(vec![0; 10000]);

    let mut input = PreflateInput::new(&data);
    assert_eq!(input.total_length(), 10000);
    assert_eq!(input.pos(), 0);
    assert_eq!(input.remaining(), 10000);

    input.advance(1000);
    assert_eq!(input.total_length(), 10000);
    assert_eq!(input.pos(), 1000);
    assert_eq!(input.remaining(), 9000);

    input.advance(9000);
    assert_eq!(input.total_length(), 10000);
    assert_eq!(input.pos(), 10000);
    assert_eq!(input.remaining(), 0);

    data.shrink_to_dictionary();
    data.append(&[1; 10000]);

    let mut input = PreflateInput::new(&data);
    assert_eq!(input.total_length(), 20000);
    assert_eq!(input.pos(), 10000);
    assert_eq!(input.remaining(), 10000);
    assert_eq!(input.cur_char(0), 1);
    assert_eq!(input.cur_char(-1), 0);
    assert_eq!(input.cur_char(-1000), 0);

    input.advance(1000);
    assert_eq!(input.total_length(), 20000);
    assert_eq!(input.pos(), 11000);
    assert_eq!(input.remaining(), 9000);

    assert_eq!(input.cur_char(-1), 1);
    assert_eq!(input.cur_char(-1000), 1);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plaintext_growth_is_limited_by_data_held_not_position() {
        let mut data = PlainText::new();
        data.pos_offset = u64::from(u32::MAX) + 1;
        assert!(data.check_growth(i32::MAX as usize).is_ok());
        assert_eq!(
            data.check_growth(i32::MAX as usize + 1)
                .unwrap_err()
                .exit_code(),
            ExitCode::PlainTextWindowLimit
        );
        data.append(&[1, 2]);
        assert!(data.check_growth(i32::MAX as usize - 2).is_ok());
        assert!(data.check_growth(i32::MAX as usize - 1).is_err());
        assert_eq!(PreflateInput::new(&data).pos(), u64::from(u32::MAX) + 1);
        assert_eq!(data.total_length(), u64::from(u32::MAX) + 3);
        data.shrink_to_dictionary();
        assert_eq!(PreflateInput::new(&data).pos(), u64::from(u32::MAX) + 3);
    }

    #[test]
    fn append_reference_matches_bytewise_copy() {
        let start: Vec<u8> = (0..300u32).map(|i| (i * 7 + i / 13) as u8).collect();
        for dist in 1..=40 {
            for len in 3..=258 {
                let mut data = PlainText::new_with_data(start.clone());
                data.append_reference(dist, len).unwrap();
                let mut want = start.clone();
                for _ in 0..len {
                    want.push(want[want.len() - dist as usize]);
                }
                assert_eq!(data.text(), &want[..], "dist {dist} len {len}");
            }
        }
    }

    #[test]
    fn zero_reference_distance_returns_error() {
        let mut data = PlainText::new_with_data(vec![1]);
        assert!(data.append_reference(0, 3).is_err());
        assert_eq!(data.text(), &[1]);
    }
}
