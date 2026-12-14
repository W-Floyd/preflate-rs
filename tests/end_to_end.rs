/*---------------------------------------------------------------------------------------------
 *  Copyright (c) Microsoft Corporation. All rights reserved.
 *  Licensed under the Apache License, Version 2.0. See LICENSE.txt in the project root for license information.
 *  This software incorporates material from third parties. See NOTICE.txt for details.
 *--------------------------------------------------------------------------------------------*/

#![forbid(trivial_casts)]
#![forbid(trivial_numeric_casts)]
#![deny(clippy::cast_lossless)]

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::{mem::MaybeUninit, ptr};

use libdeflate_sys::{libdeflate_alloc_compressor, libdeflate_deflate_compress};
use preflate_container::{
    PreflateContainerConfig, PreflateContainerProcessor, ProcessBuffer, RecreateContainerProcessor,
};
use preflate_rs::{
    ExitCode, PreflateConfig, PreflateStreamProcessor, RecreateStreamProcessor,
    preflate_whole_deflate_stream, recreate_whole_deflate_stream,
};
use std::io::Cursor;

#[cfg(test)]
pub fn read_file(filename: &str) -> Vec<u8> {
    let filename = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("samples")
        .join(filename);
    println!("reading {0}", filename.to_str().unwrap());
    let mut f = File::open(filename).unwrap();

    let mut content = Vec::new();
    f.read_to_end(&mut content).unwrap();

    content
}

#[test]
fn end_to_end_compressed() {
    for i in 0..9 {
        let compressed_data = read_file(&format!("compressed_flate2_level{}.deflate", i));
        verifyresult(&compressed_data);

        let compressed_data = read_file(&format!("compressed_zlib_level{}.deflate", i));
        verifyresult(&compressed_data);
    }
}

#[test]
fn test_treepng() {
    test_container("treegdi.png");
}

#[test]
fn test_matchnotfound() {
    test_file("sample3.bin");
}

#[test]
fn test_pptxplaintext() {
    test_file("pptxplaintext.bin");
}

#[test]
fn test_nomatch() {
    test_file("sample2.bin");
}

#[test]
fn test_sample1() {
    test_file("sample1.bin");
}

#[test]
fn test_samplezip() {
    test_container("samplezip.zip");
}

#[test]
fn test_docx() {
    test_container("samplepptx.pptx");
}

fn test_container(filename: &str) {
    let v = read_file(filename);

    let mut c = Vec::new();
    let mut ctx = PreflateContainerProcessor::new(&PreflateContainerConfig::default(), 4, false);
    ctx.copy_to_end(&mut std::io::Cursor::new(&v), &mut c)
        .unwrap();
    let stats = ctx.stats();

    let mut r = Vec::new();
    let mut ctx = RecreateContainerProcessor::new(128 * 1024 * 1024);
    ctx.copy_to_end(&mut std::io::Cursor::new(&c), &mut r)
        .unwrap();
    assert!(v == r);

    println!(
        "file {} original size: {}, compressed size: {} (plaintext={})",
        filename,
        v.len(),
        c.len(),
        stats.uncompressed_size
    );
}

#[test]
fn libzng() {
    let level = 4;

    let v = read_file("pptxplaintext.bin");
    println!("zlibng level: {}", level);

    let output = libngzsys_compress(&v, level);

    let minusheader = &output[2..output.len() - 4];

    // write to file
    //let mut f = File::create(format!("c:\\temp\\compressed_zlib_level{}.bin", level)).unwrap();
    //.write_all(minusheader).unwrap();

    verifyresult(minusheader);
}

fn verifyresult(compressed_data: &[u8]) {
    let (result, plain_text) =
        preflate_whole_deflate_stream(compressed_data, &PreflateConfig::default()).unwrap();
    let recomp = recreate_whole_deflate_stream(&plain_text.text(), &result.corrections).unwrap();

    println!(
        "compressed size: {}, cabac: {}",
        compressed_data.len(),
        result.corrections.len()
    );
    println!("parameters: {:?}", result.parameters);

    assert_eq!(compressed_data, recomp);
}

fn test_file(filename: &str) {
    let v = read_file(filename);

    // Zlib compression with different compression levels
    for level in 1..=9 {
        println!("zlib level: {}", level);

        let output = libzsys_compress(&v, level, Strategy::Default);

        let minusheader = &output[2..output.len() - 4];

        // write to file
        //let mut f = File::create(format!("c:\\temp\\compressed_zlib_level{}.bin", level)).unwrap();
        //.write_all(minusheader).unwrap();

        verifyresult(minusheader);
    }

    for s in [Strategy::HuffmanOnly, Strategy::Rle, Strategy::Fixed].iter() {
        println!("zlib level: strategy {:?}", s);

        let output = libzsys_compress(&v, 1, *s);

        let minusheader = &output[2..output.len() - 4];

        // write to file
        //let mut f = File::create(format!("c:\\temp\\compressed_zlib_level{}.bin", level)).unwrap();
        //.write_all(minusheader).unwrap();

        verifyresult(minusheader);
    }

    for level in 0..=9 {
        println!("libdeflate level: {}", level);
        let output = libdeflate_compress(&v, level);

        // write to file
        /*let mut f = File::create(format!(
            "c:\\temp\\compressed_libdeflate_level{}.deflate",
            level
        ))
        .unwrap();
        f.write_all(&output).unwrap();*/

        verifyresult(&output);
    }

    // Zlibng compression with different compression levels
    for level in 1..=4 {
        println!("zlibng level: {}", level);

        let output = libngzsys_compress(&v, level);

        let minusheader = &output[2..output.len() - 4];

        // write to file
        /*let mut f = File::create(format!(
            "c:\\temp\\compressed_zlibng_level{}.deflate",
            level
        ))
        .unwrap();
        f.write_all(minusheader).unwrap();*/

        verifyresult(minusheader);
    }

    for level in 0..=9 {
        println!("miniz_oxide level: {}", level);
        let output = miniz_oxide::deflate::compress_to_vec(&v, level);
        verifyresult(&output);
    }
}

#[derive(Debug, Copy, Clone)]
enum Strategy {
    Default,
    HuffmanOnly,
    Rle,
    Fixed,
}

fn libzsys_compress(input_data: &[u8], level: i32, strategy: Strategy) -> Vec<u8> {
    let mut output = Vec::new();
    use libz_sys::*;
    unsafe {
        // zlib requires null allocator callbacks before initialization, but the
        // bindings represent them as non-nullable Rust function pointers.
        let mut stream = MaybeUninit::<z_stream>::zeroed();
        ptr::addr_of_mut!((*stream.as_mut_ptr()).next_in).write(input_data.as_ptr() as *mut _);
        ptr::addr_of_mut!((*stream.as_mut_ptr()).avail_in).write(input_data.len() as u32);

        // Additional options for deflateInit2_
        let window_bits = 15; // Default window size
        let mem_level = 8; // Default memory level
        let version = zlibVersion(); // Use the zlib version defined in the library
        let stream_size = std::mem::size_of::<z_stream>() as i32;

        // Initialize the zlib stream for compression with deflateInit2_

        assert_eq!(
            deflateInit2_(
                stream.as_mut_ptr(),
                level,
                Z_DEFLATED,
                window_bits,
                mem_level,
                match strategy {
                    Strategy::Default => Z_DEFAULT_STRATEGY,
                    Strategy::HuffmanOnly => Z_HUFFMAN_ONLY,
                    Strategy::Rle => Z_RLE,
                    Strategy::Fixed => Z_FIXED,
                },
                version,
                stream_size
            ),
            Z_OK
        );
        let z_stream = stream.as_mut_ptr();

        output.resize(input_data.len() + 1000, 0);

        (*z_stream).next_out = output.as_mut_ptr() as *mut _;
        (*z_stream).avail_out = output.len() as u32;

        assert_eq!(Z_STREAM_END, deflate(z_stream, Z_FINISH));
        output.set_len(usize::try_from((*z_stream).total_out).unwrap());

        assert_eq!(Z_OK, deflateEnd(z_stream));
    }
    output
}

fn libdeflate_compress(in_data: &[u8], level: i32) -> Vec<u8> {
    unsafe {
        let mut out_data = vec![0; in_data.len() + 1000];

        let compressor = libdeflate_alloc_compressor(level);
        let sz = libdeflate_deflate_compress(
            compressor,
            in_data.as_ptr() as *const core::ffi::c_void,
            in_data.len(),
            out_data.as_mut_ptr() as *mut core::ffi::c_void,
            out_data.len(),
        );

        assert_ne!(sz, 0);
        out_data.resize(sz, 0);
        out_data
    }
}

fn libngzsys_compress(input_data: &[u8], level: i32) -> Vec<u8> {
    let mut output = Vec::new();
    use libz_ng_sys::{
        Z_DEFAULT_STRATEGY, Z_DEFLATED, Z_FINISH, Z_OK, Z_STREAM_END, deflate, deflateEnd,
        deflateInit2_, z_stream, zlibVersion,
    };
    unsafe {
        let mut stream = MaybeUninit::<z_stream>::zeroed();
        ptr::addr_of_mut!((*stream.as_mut_ptr()).next_in).write(input_data.as_ptr() as *mut _);
        ptr::addr_of_mut!((*stream.as_mut_ptr()).avail_in).write(input_data.len() as u32);

        // Additional options for deflateInit2_
        let window_bits = 15; // Default window size
        let mem_level = 8; // Default memory level
        let version = zlibVersion(); // Use the zlib version defined in the library
        let stream_size = std::mem::size_of::<z_stream>() as i32;

        // Initialize the zlib stream for compression with deflateInit2_

        assert_eq!(
            deflateInit2_(
                stream.as_mut_ptr(),
                level,
                Z_DEFLATED,
                window_bits,
                mem_level,
                Z_DEFAULT_STRATEGY,
                version,
                stream_size
            ),
            Z_OK
        );
        let z_stream = stream.as_mut_ptr();

        output.resize(input_data.len() + 1000, 0);

        (*z_stream).next_out = output.as_mut_ptr() as *mut _;
        (*z_stream).avail_out = output.len() as u32;

        assert_eq!(Z_STREAM_END, deflate(z_stream, Z_FINISH));
        // total_out is usize for native zlib-ng but c_ulong in its zlib-compat mode
        #[allow(clippy::useless_conversion)]
        output.set_len(usize::try_from((*z_stream).total_out).unwrap());

        assert_eq!(Z_OK, deflateEnd(z_stream));
    }
    output
}

/// Tests the overhead of matching each of popular DEFLATE
/// algorithms. The overhead is the size of the prediction
/// corrections that are needed to encode the data.
///
/// If this test fails, it means that there was a change in the
/// behavior of the prediction encoder/decoder, which should
/// be checked to make sure there isn't a regression in the efficiency
/// of the encoding.
#[test]
fn compression_benchmark_overhead_size() {
    let original = read_file("sample1.bin");

    fn zlib(v: &[u8], level: i32) -> Vec<u8> {
        let output = libzsys_compress(v, level, Strategy::Default);

        // remove header and trailer. Just testing pure deflate
        output[2..output.len() - 4].to_vec()
    }

    fn libdeflate(v: &[u8], level: i32) -> Vec<u8> {
        libdeflate_compress(v, level)
    }

    fn libngzsys(v: &[u8], level: i32) -> Vec<u8> {
        let output = libngzsys_compress(v, level);

        // remove header and trailer. Just testing pure deflate
        output[2..output.len() - 4].to_vec()
    }

    fn miniz_oxide(v: &[u8], level: i32) -> Vec<u8> {
        miniz_oxide::deflate::compress_to_vec(v, level as u8)
    }

    struct BenchmarkResult {
        name: &'static str,
        compress_fn: fn(&[u8], i32) -> Vec<u8>,
        overhead: [Result<usize, ExitCode>; 10],
    }

    // The expected overhead for each compression level.
    // The lower compression levels are more important since
    // they are better recompressed and give more bang-for-buck.
    // Each value includes the 1-byte RECONSTRUCTION_DATA_VERSION prefix.
    let bench = [
        BenchmarkResult {
            name: "libngzsys",
            compress_fn: libngzsys,
            overhead: [
                Ok(31),
                Ok(37),
                Ok(24),
                Ok(24),
                Ok(45),
                Ok(2504),
                Ok(1804),
                Ok(50),
                Ok(28),
                Err(ExitCode::NoCompressionCandidates),
            ],
        },
        BenchmarkResult {
            name: "zlib",
            compress_fn: zlib,
            overhead: [
                Ok(31),
                Ok(29),
                Ok(29),
                Ok(29),
                Ok(31),
                Ok(31),
                Ok(31),
                Ok(329),
                Ok(131),
                Ok(29),
            ],
        },
        BenchmarkResult {
            name: "libdeflate",
            compress_fn: libdeflate,
            overhead: [
                Ok(31),
                Ok(1031),
                Ok(4371),
                Ok(3818),
                Ok(6312),
                Ok(4352),
                Ok(4022),
                Ok(3626),
                Ok(4365),
                Ok(4331),
            ],
        },
        BenchmarkResult {
            name: "miniz_oxide",
            compress_fn: miniz_oxide,
            overhead: [
                Ok(48),
                Ok(204),
                Ok(11316),
                Ok(7455),
                Ok(2225),
                Ok(1266),
                Ok(361),
                Ok(257),
                Ok(338),
                Ok(282),
            ],
        },
    ];

    struct LevelResult {
        compressed_size: usize,
        overhead: Result<usize, ExitCode>,
    }

    // Collect all results first so the table can be printed before asserting.
    let all_results: Vec<Vec<LevelResult>> = bench
        .iter()
        .map(|i| {
            (0..=9)
                .map(|level| {
                    let compressed = (i.compress_fn)(&original, level);
                    let compressed_size = compressed.len();
                    let overhead = match preflate_whole_deflate_stream(
                        &compressed,
                        &PreflateConfig::default(),
                    ) {
                        Ok((r, _)) => Ok(r.corrections.len()),
                        Err(e) => Err(e.exit_code()),
                    };
                    LevelResult {
                        compressed_size,
                        overhead,
                    }
                })
                .collect()
        })
        .collect();

    // Print a comparison table so regressions and improvements are visible at a glance.
    println!(
        "\nOverhead benchmark — original = {} bytes\n",
        original.len()
    );
    for (i, results) in bench.iter().zip(all_results.iter()) {
        println!("{}:", i.name);
        println!(
            "  {:>3}  {:>11}  {:>11}  {:>11}  {:>9}  {}",
            "Lv", "Compressed", "Expected", "Actual", "Delta", "Status"
        );
        for (level, (result, expected)) in results.iter().zip(i.overhead.iter()).enumerate() {
            let expected_str = match expected {
                Ok(v) => format!("{}", v),
                Err(e) => format!("{:?}", e),
            };
            let actual_str = match &result.overhead {
                Ok(v) => format!("{}", v),
                Err(e) => format!("{:?}", e),
            };
            let (delta_str, status) = match (expected, &result.overhead) {
                (Ok(exp), Ok(act)) => {
                    let delta = *act as i64 - *exp as i64;
                    let status = if delta < 0 {
                        "BETTER"
                    } else if delta > 0 {
                        "WORSE"
                    } else {
                        "ok"
                    };
                    (format!("{:+}", delta), status)
                }
                (exp, act) if exp == act => ("=".to_string(), "ok"),
                _ => ("?".to_string(), "CHANGED"),
            };
            println!(
                "  {:>3}  {:>11}  {:>11}  {:>11}  {:>9}  {}",
                level, result.compressed_size, expected_str, actual_str, delta_str, status
            );
        }
        println!();
    }

    // Now assert — failures will name the compressor and show the diff above.
    for (i, results) in bench.iter().zip(all_results.iter()) {
        let actual: Vec<_> = results.iter().map(|r| r.overhead.clone()).collect();
        assert_eq!(
            actual,
            i.overhead.as_ref(),
            "compression overhead mismatch for {}",
            i.name
        );
    }
}

/// Deterministic word/number text with few long repeats, so a chunk's references give
/// weak evidence about which match lengths the compressor adds to its dictionary.
fn generate_text(len: usize) -> Vec<u8> {
    let mut seed: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let words: Vec<Vec<u8>> = (0..512)
        .map(|_| {
            let n = 2 + next() % 9;
            (0..n).map(|_| b'a' + (next() % 26) as u8).collect()
        })
        .collect();
    let mut v = Vec::with_capacity(len + 32);
    while v.len() < len {
        if next() % 5 == 0 {
            v.extend_from_slice(format!("{} ", next() % 100_000).as_bytes());
        } else {
            v.extend_from_slice(&words[(next() % 512) as usize]);
            v.push(if next() % 12 == 0 { b'\n' } else { b' ' });
        }
    }
    v.truncate(len);
    v
}

/// Parameters are estimated from the first chunk only, so later chunks may not fit them.
/// Chunked analysis must still succeed wherever whole-stream analysis does, and give the
/// same corrections and stream on worker threads as on one.
#[test]
fn chunked_analysis_of_large_stream() {
    let text = generate_text(4 << 20);
    let mut streams = Vec::new();
    for level in 1..=9 {
        let z = libzsys_compress(&text, level, Strategy::Default);
        streams.push((format!("zlib {level}"), z[2..z.len() - 4].to_vec()));
        let z = libngzsys_compress(&text, level);
        streams.push((format!("zlib-ng {level}"), z[2..z.len() - 4].to_vec()));
        let m = miniz_oxide::deflate::compress_to_vec(&text, level as u8);
        streams.push((format!("miniz {level}"), m));
    }
    for level in 1..=12 {
        streams.push((
            format!("libdeflate {level}"),
            libdeflate_compress(&text, level),
        ));
    }

    std::thread::scope(|scope| {
        for (name, compressed) in &streams {
            scope.spawn(move || {
                for plain_text_limit in [256 << 10, 1 << 20, 3 << 19, 128 << 20] {
                    let mut chunks = Vec::new();
                    for parallel in [true, false] {
                        let config = PreflateConfig {
                            plain_text_limit,
                            parallel,
                            ..PreflateConfig::default()
                        };
                        let mut analyzer = PreflateStreamProcessor::new(&config);
                        let mut recreator = RecreateStreamProcessor::with_config(config);
                        let mut recreated = Vec::new();
                        let mut corrections = Vec::new();
                        let mut start = 0;
                        let mut done = true;
                        while !analyzer.is_done() {
                            let r = match analyzer.decompress(&compressed[start..]) {
                                Ok(r) => r,
                                // a single block holds more plain text than the limit
                                Err(e) if e.exit_code() == ExitCode::PlainTextLimit => {
                                    done = false;
                                    break;
                                }
                                Err(e) => panic!("{name} limit {plain_text_limit}: {e:?}"),
                            };
                            start += r.compressed_size;
                            let (out, _) = recreator
                                .recompress(
                                    &mut Cursor::new(analyzer.plain_text().text()),
                                    &r.corrections,
                                )
                                .unwrap();
                            recreated.extend(out);
                            corrections.push(r.corrections);
                            analyzer.shrink_to_dictionary();
                        }
                        assert!(
                            !done || recreated == *compressed,
                            "{name} limit {plain_text_limit} parallel {parallel}"
                        );
                        chunks.push(corrections);
                    }
                    assert!(
                        chunks[0] == chunks[1],
                        "{name} limit {plain_text_limit}: corrections depend on threads"
                    );
                }
            });
        }
    });
}

/// Raw deflate of `len` bytes made of slices of a 16 KiB base text at varied distances, so the
/// hash chains are exercised throughout, generated as it is compressed so that the plain text
/// is never held whole.
fn compress_long_stream(len: u64, level: i32) -> Vec<u8> {
    use libz_sys::*;
    let base = generate_text(16 << 10);
    let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as usize
    };
    let mut output = Vec::new();
    unsafe {
        let mut stream = MaybeUninit::<z_stream>::zeroed();
        assert_eq!(
            deflateInit2_(
                stream.as_mut_ptr(),
                level,
                Z_DEFLATED,
                -15,
                8,
                Z_DEFAULT_STRATEGY,
                zlibVersion(),
                std::mem::size_of::<z_stream>() as i32
            ),
            Z_OK
        );
        let z = stream.as_mut_ptr();
        let mut out_buf = vec![0u8; 1 << 20];
        let mut buf = Vec::with_capacity((16 << 20) + 4096);
        let mut produced = 0u64;
        loop {
            buf.clear();
            while buf.len() < 16 << 20 && produced + (buf.len() as u64) < len {
                let n = 3 + next() % 400;
                let off = next() % (base.len() - n);
                buf.extend_from_slice(&base[off..off + n]);
                buf.push(next() as u8);
            }
            buf.truncate(buf.len().min((len - produced) as usize));
            produced += buf.len() as u64;
            let flush = if produced == len {
                Z_FINISH
            } else {
                Z_NO_FLUSH
            };
            (*z).next_in = buf.as_mut_ptr();
            (*z).avail_in = buf.len() as u32;
            loop {
                (*z).next_out = out_buf.as_mut_ptr();
                (*z).avail_out = out_buf.len() as u32;
                let rc = deflate(z, flush);
                assert!(rc == Z_OK || rc == Z_STREAM_END || rc == Z_BUF_ERROR);
                output.extend_from_slice(&out_buf[..out_buf.len() - (*z).avail_out as usize]);
                if (*z).avail_out != 0 {
                    break;
                }
            }
            if flush == Z_FINISH {
                break;
            }
        }
        assert_eq!(Z_OK, deflateEnd(z));
    }
    output
}

/// A single stream whose plain text passes 2^31 and 2^32 bytes, analyzed and recreated in
/// 64 MiB chunks the way a caller streaming it would. Slow: run with
/// `cargo test --release --test end_to_end -- --ignored --nocapture long_stream`.
#[test]
#[ignore]
fn chunked_stream_past_4_gib() {
    const PLAIN: u64 = (1 << 32) + (256 << 20);
    const CHUNK: usize = 64 << 20;
    let t = std::time::Instant::now();
    for level in [1, 6] {
        let compressed = compress_long_stream(PLAIN, level);
        eprintln!(
            "level {level}: {} MiB compressed in {:?}",
            compressed.len() >> 20,
            t.elapsed()
        );
        let mut analyzer = PreflateStreamProcessor::new(&PreflateConfig {
            plain_text_limit: CHUNK,
            verify_compression: false,
            compression_effort_limit: None,
            ..PreflateConfig::default()
        });
        let mut recreator = RecreateStreamProcessor::with_config(PreflateConfig {
            plain_text_limit: CHUNK,
            ..PreflateConfig::default()
        });
        let mut start = 0;
        let mut plain = 0u64;
        let mut correction_sizes = Vec::new();
        while !analyzer.is_done() {
            let r = analyzer
                .decompress(&compressed[start..])
                .unwrap_or_else(|e| panic!("level {level} at plain text {plain}: {e:?}"));
            let text = analyzer.plain_text().text();
            let (out, _) = recreator
                .recompress(&mut Cursor::new(text), &r.corrections)
                .unwrap_or_else(|e| panic!("level {level} at plain text {plain}: {e:?}"));
            assert!(
                out[..] == compressed[start..start + r.compressed_size],
                "level {level} at plain text {plain}"
            );
            start += r.compressed_size;
            let before = plain;
            plain += text.len() as u64;
            correction_sizes.push(r.corrections.len());
            analyzer.shrink_to_dictionary();
            if plain >> 29 != before >> 29 {
                eprintln!("level {level}: {} MiB at {:?}", plain >> 20, t.elapsed());
            }
        }
        assert_eq!(start, compressed.len());
        assert_eq!(plain, PLAIN);
        // Predictions past 2^31 and 2^32 must be as good as before: the text is uniform.
        let first = correction_sizes[1];
        let worst = correction_sizes[1..correction_sizes.len() - 1]
            .iter()
            .max()
            .unwrap();
        assert!(*worst < first * 2, "level {level}: {correction_sizes:?}");
        eprintln!("level {level}: corrections {first}..{worst} bytes a chunk");
    }
}
