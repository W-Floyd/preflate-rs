/*---------------------------------------------------------------------------------------------
 *  Copyright (c) Microsoft Corporation. All rights reserved.
 *  Licensed under the Apache License, Version 2.0. See LICENSE.txt in the project root for license information.
 *  This software incorporates material from third parties. See NOTICE.txt for details.
 *--------------------------------------------------------------------------------------------*/

use byteorder::{LittleEndian, ReadBytesExt};

use crate::{
    deflate::deflate_token::{DeflateHuffmanType, DeflateToken, DeflateTokenReference},
    preflate_error::{AddContext, ExitCode, Result, err_exit_code},
    preflate_input::PlainText,
    stream_processor::charge_effort,
};

use std::io::Cursor;

use super::{
    bit_reader::ReadBits,
    deflate_constants,
    deflate_constants::MAX_BLOCKS_PER_CHUNK,
    deflate_token::{DeflateTokenBlock, DeflateTokenBlockType},
};

use super::{
    bit_reader::BitReader,
    huffman_encoding::{HuffmanOriginalEncoding, HuffmanReader},
};

struct Checkpoint {
    bit_reader: BitReader,
    plain_text: usize,
    position: u64,
}

#[derive(Debug)]
pub struct DeflateParser {
    state: DeflateParserState,
    bit_reader: BitReader,
    plain_text: PlainText,

    /// how big the plain text can get before we return an error
    /// this is to prevent a zipbomb from blowing up our memory usage
    plain_text_limit: usize,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum DeflateParserState {
    StartBlock,
    Done,
}

impl DeflateParser {
    pub fn new(plain_text_limit: usize) -> Self {
        Self {
            state: DeflateParserState::StartBlock,
            bit_reader: BitReader::new(),
            plain_text: PlainText::new(),
            plain_text_limit,
        }
    }

    /// A parser at a block boundary mid-stream, `position` bytes of plain text in, after
    /// `dictionary`: the data it is given next starts with the byte holding the boundary,
    /// `skip_bits` (0-7) into it, as a chunk that ended there leaves the next to begin.
    pub fn resume(
        plain_text_limit: usize,
        dictionary: &[u8],
        position: u64,
        skip_bits: u32,
    ) -> Self {
        let mut bit_reader = BitReader::new();
        if skip_bits > 0 {
            // parse_blocks drops the bits carried and reads skip_bits of the byte again
            bit_reader.bits_left = 8 - (skip_bits & 7);
        }
        Self {
            state: DeflateParserState::StartBlock,
            bit_reader,
            plain_text: PlainText::with_prefix(dictionary, &[], position),
            plain_text_limit,
        }
    }

    /// Bits of the byte after the last chunk's compressed_size that the next chunk starts
    /// with, already read: 8 less them is the next chunk's skip_bits.
    /// Sets how much plain text the parser may hold, returning the old limit.
    pub fn set_plain_text_limit(&mut self, limit: usize) -> usize {
        std::mem::replace(&mut self.plain_text_limit, limit)
    }

    pub fn carried_bits(&self) -> u32 {
        self.bit_reader.bits_left & 7
    }

    pub fn is_done(&self) -> bool {
        self.state == DeflateParserState::Done
    }

    pub fn shrink_to_dictionary(&mut self) {
        self.plain_text.shrink_to_dictionary();
    }

    pub fn plain_text(&self) -> &PlainText {
        &self.plain_text
    }

    pub fn detach_plain_text(self) -> PlainText {
        self.plain_text
    }

    fn checkpoint(&mut self, reader: &mut Cursor<&[u8]>) -> Checkpoint {
        self.bit_reader.undo_read_ahead(reader);

        Checkpoint {
            plain_text: self.plain_text().len(),
            bit_reader: self.bit_reader.clone(),
            position: reader.position(),
        }
    }

    #[cfg(test)]
    pub fn parse(&mut self, compressed_data: &[u8]) -> Result<DeflateContents> {
        self.parse_with_effort(compressed_data, &mut None)
    }

    pub fn parse_with_effort(
        &mut self,
        compressed_data: &[u8],
        effort: &mut Option<u64>,
    ) -> Result<DeflateContents> {
        let mut blocks = Vec::new();
        let compressed_size =
            self.parse_blocks(compressed_data, effort, &mut |block, _| blocks.push(block))?;
        Ok(DeflateContents {
            compressed_size,
            blocks,
        })
    }

    /// parse_with_effort, handing each whole block to sink as it is parsed, with the plain
    /// text so far; returns the compressed size. Blocks handed over are never rolled back.
    pub fn parse_blocks(
        &mut self,
        compressed_data: &[u8],
        effort: &mut Option<u64>,
        sink: &mut dyn FnMut(DeflateTokenBlock, &PlainText),
    ) -> Result<usize> {
        let mut cursor = &mut Cursor::new(compressed_data);

        // our first checkpoint is right at the beginning so that if we get to the
        // end of the stream before seeing a whole block, we just revert back to
        // the beginning to try again with more data.
        let mut checkpoint = self.checkpoint(&mut cursor);

        let bits_left = self.bit_reader.bits_left();
        if bits_left > 0 {
            // get the bitreader to read the first byte since we are
            // carrying over state from the previous block but don't have
            // the new bits to read from this block.
            self.bit_reader.read_padding_bits();
            self.bit_reader.get(8 - bits_left, cursor)?;
        }

        match self.read_blocks_internal(&mut cursor, sink, &mut checkpoint, effort) {
            Err(e) => {
                // reset back to known good checkpoint before returning the error.
                // this allows callers to try again once they have more data
                self.bit_reader = checkpoint.bit_reader;
                self.plain_text.truncate(checkpoint.plain_text);

                // if nothing was successfully read or we didn't
                // get the out-of-data error, then just exit
                // if we get a plain-text too big error, also checkpoint back
                // to how far we got and the next part of the plaintext will be put in the next chunk
                if checkpoint.position == 0
                    || !matches!(
                        e.exit_code(),
                        ExitCode::ShortRead
                            | ExitCode::PlainTextLimit
                            | ExitCode::PlainTextWindowLimit
                    )
                {
                    return Err(e);
                }

                // if we had bits left to read, then we didn't compress the entire
                // block, and save the bits for later
                let compressed_size = if (self.bit_reader.bits_left() & 0x7) > 0 {
                    (checkpoint.position - 1) as usize
                } else {
                    checkpoint.position as usize
                };

                return Ok(compressed_size);
            }
            Ok(()) => {}
        }

        self.bit_reader.undo_read_ahead(&mut cursor);

        Ok(cursor.position() as usize)
    }

    fn read_blocks_internal(
        &mut self,
        reader: &mut Cursor<&[u8]>,
        sink: &mut dyn FnMut(DeflateTokenBlock, &PlainText),
        checkpoint: &mut Checkpoint,
        effort: &mut Option<u64>,
    ) -> Result<()> {
        let mut blocks = 0;
        loop {
            if self.state == DeflateParserState::StartBlock {
                charge_effort(effort, 512)?;
            }
            let (last, mode) = match self.state {
                DeflateParserState::StartBlock => (
                    self.bit_reader.get(1, reader)? != 0,
                    self.bit_reader.get(2, reader)?,
                ),
                DeflateParserState::Done => {
                    return Ok(());
                }
            };

            if blocks == MAX_BLOCKS_PER_CHUNK {
                return err_exit_code(
                    ExitCode::InvalidPredictionData,
                    "Block count exceeds per-chunk limit",
                );
            }

            let block;
            match mode {
                0 => {
                    let padding_bits = self.bit_reader.read_padding_bits();
                    if padding_bits != 0 {
                        return err_exit_code(
                            ExitCode::NonZeroPadding,
                            "nonzero padding found before uncompressed block",
                        );
                    }

                    // consume any buffered read bits since we are just going to read bytes now
                    self.bit_reader.undo_read_ahead(reader);

                    assert!(self.bit_reader.bits_left() == 0);

                    let len = reader.read_u16::<LittleEndian>()?;
                    let ilen = reader.read_u16::<LittleEndian>()?;
                    if (len ^ ilen) != 0xffff {
                        return err_exit_code(ExitCode::InvalidDeflate, "Block length mismatch");
                    }

                    if len as usize > self.plain_text_limit.saturating_sub(self.plain_text.len()) {
                        return err_exit_code(
                            ExitCode::PlainTextLimit,
                            "Plain text limit exceeded",
                        );
                    }
                    charge_effort(effort, u64::from(len))?;
                    self.plain_text.check_growth(len as usize)?;
                    let mut uncompressed = Vec::with_capacity(len as usize);

                    for _i in 0..len {
                        let b = reader.read_u8()?;
                        uncompressed.push(b);
                        self.plain_text.push(b);
                    }

                    block = DeflateTokenBlock {
                        block_type: DeflateTokenBlockType::Stored { uncompressed },
                        last,
                    };
                }
                1 => {
                    // some compressors don't flush blocks at all if they are using static huffman encoding
                    // since there's no need to keep track of statistics etc.

                    let mut tokens = Vec::new();
                    let decoder = HuffmanReader::create_fixed()?;
                    decode_tokens(
                        &decoder,
                        &mut tokens,
                        &mut self.plain_text,
                        &mut self.bit_reader,
                        reader,
                        self.plain_text_limit,
                        effort,
                    )
                    .context()?;

                    block = DeflateTokenBlock {
                        block_type: DeflateTokenBlockType::Huffman {
                            tokens,
                            huffman_type: DeflateHuffmanType::Static,
                        },
                        last,
                    };
                }

                2 => {
                    let huffman_encoding =
                        HuffmanOriginalEncoding::read(&mut self.bit_reader, reader)?;

                    let decoder = HuffmanReader::create_from_original_encoding(&huffman_encoding)?;

                    let mut tokens = Vec::new();

                    // don't checkpoint dynamic huffman blocks since they don't get very big
                    // and it adds unnecessary complexity
                    decode_tokens(
                        &decoder,
                        &mut tokens,
                        &mut self.plain_text,
                        &mut self.bit_reader,
                        reader,
                        self.plain_text_limit,
                        effort,
                    )
                    .context()?;

                    block = DeflateTokenBlock {
                        block_type: DeflateTokenBlockType::Huffman {
                            tokens,
                            huffman_type: DeflateHuffmanType::Dynamic { huffman_encoding },
                        },
                        last,
                    };
                }

                _ => return err_exit_code(ExitCode::InvalidDeflate, "Invalid block type"),
            }

            if last {
                if self.bit_reader.read_padding_bits() != 0 {
                    return err_exit_code(
                        ExitCode::NonZeroPadding,
                        "nonzero padding found at end of stream",
                    );
                }

                self.state = DeflateParserState::Done;
            }

            *checkpoint = self.checkpoint(reader);
            blocks += 1;
            sink(block, &self.plain_text);
        }
    }
}

fn decode_tokens(
    decoder: &HuffmanReader,
    tokens: &mut Vec<DeflateToken>,
    plain_text: &mut PlainText,
    bit_reader: &mut BitReader,
    reader: &mut Cursor<&[u8]>,
    plain_text_limit: usize,
    effort: &mut Option<u64>,
) -> Result<()> {
    // Charged once at the end, since a charge per token costs as much as decoding it, but
    // decoding stops at the token that overspends, as it did.
    let mut spent = 0;
    let r = decode_tokens_uncharged(
        decoder,
        tokens,
        plain_text,
        bit_reader,
        reader,
        plain_text_limit,
        &mut spent,
        effort.unwrap_or(u64::MAX),
    );
    charge_effort(effort, spent)?;
    r
}

fn decode_tokens_uncharged(
    decoder: &HuffmanReader,
    tokens: &mut Vec<DeflateToken>,
    plain_text: &mut PlainText,
    bit_reader: &mut BitReader,
    reader: &mut Cursor<&[u8]>,
    plain_text_limit: usize,
    spent: &mut u64,
    budget: u64,
) -> Result<()> {
    if plain_text.len() > plain_text_limit {
        return err_exit_code(ExitCode::PlainTextLimit, "Plain text limit exceeded");
    }
    // Plain text up to this length passes both the limit and check_growth.
    let room = plain_text_limit.min(plain_text.len() + plain_text.growth_room());

    let data: &[u8] = reader.get_ref();
    let lit = decoder.literal_tree();
    let dist_tree = decoder.distance_tree();

    loop {
        let mut next = reader.position() as usize + bit_reader.read_ahead as usize;
        let mut bits = bit_reader.bits;
        let mut nbits = bit_reader.bits_left;

        // Whole tokens straight from the slice while 8 bytes remain to refill from: a refill
        // leaves at least 56 bits, and a reference takes at most 48.
        let r = loop {
            if nbits < 48 {
                let Some(w) = data.get(next..next + 8) else {
                    break None;
                };
                bits |= u64::from_le_bytes(w.try_into().unwrap()) << nbits;
                let n = (63 - nbits) >> 3;
                next += n as usize;
                nbits += n * 8;
                bits &= (1 << nbits) - 1;
            }

            let (sym, l) = lit.decode_bits(bits);
            bits >>= l;
            nbits -= l;
            let sym = u32::from(sym);
            if sym < 256 {
                if plain_text.len() >= room {
                    break Some(admit(plain_text, plain_text_limit, 1, spent, budget));
                }
                *spent += 1;
                if *spent > budget {
                    break Some(overspent());
                }
                plain_text.push(sym as u8);
                tokens.push(DeflateToken::Literal(sym as u8));
                continue;
            }
            if sym == 256 {
                break Some(Ok(()));
            }
            let lcode = sym - deflate_constants::NONLEN_CODE_COUNT as u32;
            if lcode >= deflate_constants::LEN_CODE_COUNT as u32 {
                break Some(err_exit_code(
                    ExitCode::InvalidDeflate,
                    "Invalid length code",
                ));
            }
            let extra = u32::from(deflate_constants::LENGTH_EXTRA_TABLE[lcode as usize]);
            let len = deflate_constants::MIN_MATCH
                + u32::from(deflate_constants::LENGTH_BASE_TABLE[lcode as usize])
                + (bits & ((1 << extra) - 1)) as u32;
            bits >>= extra;
            nbits -= extra;
            if len == 258 && lcode != deflate_constants::LEN_CODE_COUNT as u32 - 1 {
                break Some(err_exit_code(
                    ExitCode::InvalidDeflate,
                    "Non-standard 258 length code",
                ));
            }

            let (dcode, l) = dist_tree.decode_bits(bits);
            bits >>= l;
            nbits -= l;
            let dcode = u32::from(dcode);
            if dcode >= deflate_constants::DIST_CODE_COUNT as u32 {
                break Some(err_exit_code(
                    ExitCode::InvalidDeflate,
                    "Invalid distance code",
                ));
            }
            let extra = u32::from(deflate_constants::DIST_EXTRA_TABLE[dcode as usize]);
            let dist = 1
                + u32::from(deflate_constants::DIST_BASE_TABLE[dcode as usize])
                + (bits & ((1 << extra) - 1)) as u32;
            bits >>= extra;
            nbits -= extra;

            if len as usize > room - plain_text.len() {
                break Some(admit(plain_text, plain_text_limit, len, spent, budget));
            }
            *spent += u64::from(len) + 1;
            if *spent > budget {
                break Some(overspent());
            }
            if let Err(e) = plain_text.append_reference(dist, len) {
                break Some(Err(e));
            }
            tokens.push(DeflateToken::Reference(DeflateTokenReference::new(
                len, dist,
            )));
        };

        bit_reader.bits = bits;
        bit_reader.bits_left = nbits;
        bit_reader.read_ahead = (next - reader.position() as usize) as u32;
        if let Some(r) = r {
            return r;
        }

        // near the end of the data, one token at a time through the reader
        if decode_token_slow(
            decoder,
            tokens,
            plain_text,
            bit_reader,
            reader,
            plain_text_limit,
            spent,
            budget,
        )? {
            return Ok(());
        }
    }
}

/// decode_tokens' charge then fails with the budget's own error
fn overspent() -> Result<()> {
    err_exit_code(
        ExitCode::CompressionEffortLimit,
        "Compression effort limit exceeded",
    )
}

/// Charges a token of len bytes (a literal 1, a reference len + 1) and checks it may be
/// appended, in the order tokens always were: the plain text limit, the budget, then
/// check_growth.
fn admit(
    plain_text: &PlainText,
    plain_text_limit: usize,
    len: u32,
    spent: &mut u64,
    budget: u64,
) -> Result<()> {
    if len as usize > plain_text_limit.saturating_sub(plain_text.len()) {
        return err_exit_code(ExitCode::PlainTextLimit, "Plain text limit exceeded");
    }
    *spent += u64::from(len) + u64::from(len > 1);
    if *spent > budget {
        return overspent();
    }
    plain_text.check_growth(len as usize)
}

/// Decodes one token through the reader, which may run short; true at the end of the block.
#[cold]
fn decode_token_slow(
    decoder: &HuffmanReader,
    tokens: &mut Vec<DeflateToken>,
    plain_text: &mut PlainText,
    bit_reader: &mut BitReader,
    reader: &mut Cursor<&[u8]>,
    plain_text_limit: usize,
    spent: &mut u64,
    budget: u64,
) -> Result<bool> {
    bit_reader.read_ahead(reader);

    let lit_len: u32 = decoder.fetch_next_literal_code(bit_reader, reader)?.into();
    if lit_len < 256 {
        admit(plain_text, plain_text_limit, 1, spent, budget)?;
        plain_text.push(lit_len as u8);
        tokens.push(DeflateToken::Literal(lit_len as u8));
        Ok(false)
    } else if lit_len == 256 {
        Ok(true)
    } else {
        let lcode: u32 = lit_len - deflate_constants::NONLEN_CODE_COUNT as u32;
        if lcode >= deflate_constants::LEN_CODE_COUNT as u32 {
            return err_exit_code(ExitCode::InvalidDeflate, "Invalid length code");
        }
        let len: u32 = deflate_constants::MIN_MATCH
            + u32::from(deflate_constants::LENGTH_BASE_TABLE[lcode as usize])
            + bit_reader.get(
                deflate_constants::LENGTH_EXTRA_TABLE[lcode as usize].into(),
                reader,
            )?;

        // length of 258 can be encoded two ways: 284 with 5 one bits (non-standard) or as 285 with 0 extra bits (standard)
        if len == 258 && lcode != deflate_constants::LEN_CODE_COUNT as u32 - 1 {
            return err_exit_code(ExitCode::InvalidDeflate, "Non-standard 258 length code");
        }

        let dcode = u32::from(decoder.fetch_next_distance_char(bit_reader, reader)?);
        if dcode >= deflate_constants::DIST_CODE_COUNT as u32 {
            return err_exit_code(ExitCode::InvalidDeflate, "Invalid distance code");
        }

        let dist = 1
            + u32::from(deflate_constants::DIST_BASE_TABLE[dcode as usize])
            + bit_reader.get(
                deflate_constants::DIST_EXTRA_TABLE[dcode as usize].into(),
                reader,
            )?;

        admit(plain_text, plain_text_limit, len, spent, budget)?;
        plain_text.append_reference(dist, len)?;
        tokens.push(DeflateToken::Reference(DeflateTokenReference::new(
            len, dist,
        )));
        Ok(false)
    }
}

/// represents the complete deflate stream
pub struct DeflateContents {
    pub compressed_size: usize,
    pub blocks: Vec<DeflateTokenBlock>,
}

impl std::fmt::Debug for DeflateContents {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeflateContents")
            .field("compressed_size", &self.compressed_size)
            .field("blocks", &self.blocks.len())
            .finish()
    }
}

/// parses an entire deflate stream and asserts if it isn't complete
#[cfg(test)]
pub fn parse_deflate_whole(compressed_data: &[u8]) -> Result<(DeflateContents, PlainText)> {
    let mut parse = DeflateParser::new(usize::MAX);
    let deflate_content = parse.parse(compressed_data)?;

    match parse.state {
        DeflateParserState::Done => (),
        _ => panic!("Deflate stream not complete"),
    }

    Ok((deflate_content, parse.plain_text))
}

/// tests the partial read which allows for blocks to be read incrementally
#[test]
fn test_partial_read() {
    test_partial_read_for_buffer(&crate::utils::read_file("compressed_zlib_level1.deflate"));
}

/// tests the partial read which allows for blocks to be read incrementally
#[test]
fn test_partial_read_plaintext() {
    test_partial_read_for_buffer(&crate::utils::read_file("pptxplaintext.deflate"));
}

#[cfg(test)]
pub fn test_partial_read_for_buffer(d: &[u8]) {
    use crate::utils::{assert_block_eq, assert_eq_array};

    let (complete, _plain_text_complete) = parse_deflate_whole(&d).unwrap();

    let mut start_offset = 0;
    let mut end_offset = 1;
    let mut allblocks = Vec::new();

    let mut deflate_parser = DeflateParser::new(1 * 1024 * 1024);

    while !deflate_parser.is_done() {
        match deflate_parser.parse(&d[start_offset..end_offset]) {
            Ok(mut dc) => {
                assert!(dc.compressed_size != 0);
                println!(
                    "segment blocks={} plaintext={} comp={}",
                    dc.blocks.len(),
                    deflate_parser.plain_text().len(),
                    dc.compressed_size
                );
                allblocks.append(&mut dc.blocks);

                // advance by the amount of data we just read
                start_offset += dc.compressed_size;

                // end offset plus a bit
                end_offset = (start_offset + 50977).min(d.len());

                deflate_parser.shrink_to_dictionary();
            }
            Err(e) => {
                assert!(
                    end_offset != d.len(),
                    "shouldnt have reached the end with an error {:?}",
                    e
                );

                assert!(e.exit_code() == ExitCode::ShortRead);
                // get some more this buffer was readable due to lack of data
                end_offset = (end_offset + 50997).min(d.len());
            }
        }
    }

    assert_eq!(allblocks.len(), complete.blocks.len());
    for i in 0..allblocks.len() {
        assert_block_eq(&allblocks[i], &complete.blocks[i]);
    }

    let reconstruct = crate::deflate::deflate_writer::write_deflate_blocks(&allblocks);

    // data we reconstruct should be the same, minus if there was extra data passed
    // start_offset that we dedidn't decode
    assert_eq_array(&reconstruct, &d[..start_offset]);
}
