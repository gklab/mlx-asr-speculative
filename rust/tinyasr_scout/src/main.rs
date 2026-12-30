use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Write};
use std::path::PathBuf;
use std::time::Instant;

use tinyasr::lid::{self, Mode as LidMode};
use tinyasr::{DEFAULT_BEAM, Models, Transcription, Word};

#[repr(C)]
struct Timeval { tv_sec: i64, tv_usec: i32, _pad: i32 }
#[repr(C)]
struct Rusage { ru_utime: Timeval, ru_stime: Timeval, ru_maxrss: i64, _rest: [i64; 15] }
unsafe extern "C" { fn getrusage(who: i32, usage: *mut Rusage) -> i32; }

fn peak_rss_mb() -> f64 {
    let mut ru = Rusage {
        ru_utime: Timeval { tv_sec: 0, tv_usec: 0, _pad: 0 },
        ru_stime: Timeval { tv_sec: 0, tv_usec: 0, _pad: 0 },
        ru_maxrss: 0, _rest: [0; 15],
    };
    unsafe { if getrusage(0, &mut ru) == 0 { return (ru.ru_maxrss as f64) / (1024.0 * 1024.0); } }
    0.0
}

fn read_wav_pcm16(path: &str) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {}", path, e))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("not a RIFF/WAVE file: {}", path));
    }
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]) as usize;
        pos += 8;
        if id == b"data" {
            let end = (pos + sz).min(bytes.len());
            let slice = &bytes[pos..end];
            let mut out = Vec::with_capacity(slice.len() / 2);
            for ch in slice.chunks_exact(2) {
                out.push(i16::from_le_bytes([ch[0], ch[1]]) as f32 / 32768.0);
            }
            return Ok(out);
        }
        pos += sz + (sz & 1);
    }
    Err(format!("no data chunk in {}", path))
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn extract_json_str(line: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\":", key);
    let idx = line.find(&pat)?;
    let rest = line[idx + pat.len()..].trim_start();
    if !rest.starts_with('"') { return None; }
    let bytes = rest.as_bytes();
    let mut i = 1;
    let mut out = String::new();
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c == '"' { return Some(out); }
        if c == '\\' && i + 1 < bytes.len() {
            i += 1;
            match bytes[i] as char {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => out.push(other),
            }
        } else {
            out.push(c);
        }
        i += 1;
    }
    None
}

fn join_words(words: &[Word]) -> String {
    let mut s = String::new();
    for (i, w) in words.iter().enumerate() {
        if i > 0 && !w.join && !s.ends_with(' ') && !s.ends_with('\n') {
            s.push(' ');
        }
        s.push_str(&w.text);
    }
    s.trim().to_string()
}

struct RunOut { words: Vec<Word>, hyp_text: String, wall_ms: f64 }

fn run_one(models: &Models, lang: &str, pcm: &[f32]) -> Result<RunOut, String> {
    let t0 = Instant::now();
    let mut tr = Transcription::new(models, lang, DEFAULT_BEAM)?;
    tr.push(pcm);
    tr.finish();
    let mut words = Vec::new();
    for piece in tr {
        words.extend(piece);
    }
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let hyp_text = join_words(&words);
    Ok(RunOut { words, hyp_text, wall_ms })
}

fn format_row(
    id: &str, scenario: &str, audio_path: &str, selected_pack: &str,
    out: &RunOut, lid_wall_ms: f64, audio_sec: f64,
    lid_top1: &str, lid_top1_prob: f32, lid_entropy: f32,
) -> String {
    let n = out.words.len();
    let mut lps: Vec<f32> = out.words.iter().map(|w| w.logp).filter(|x| x.is_finite()).collect();
    lps.sort_by(|a, b| a.total_cmp(b));
    let (mean_lp, min_lp, p10_lp) = if lps.is_empty() {
        (0.0, 0.0, 0.0)
    } else {
        let len = lps.len() as f32;
        let mean = lps.iter().sum::<f32>() / len;
        let p10_idx = ((len * 0.10) as usize).min(lps.len() - 1);
        (mean, lps[0], lps[p10_idx])
    };
    format!(
        "{{\"id\":{},\"scenario\":{},\"audio_path\":{},\"selected_pack\":{},\"hyp_text\":{},\"wall_ms\":{:.3},\"lid_wall_ms\":{:.3},\"audio_sec\":{:.3},\"mean_logp\":{:.5},\"min_logp\":{:.5},\"p10_logp\":{:.5},\"token_count\":{},\"lid_top1\":{},\"lid_top1_prob\":{:.5},\"lid_entropy\":{:.5}}}",
        json_escape(id), json_escape(scenario), json_escape(audio_path), json_escape(selected_pack),
        json_escape(&out.hyp_text), out.wall_ms, lid_wall_ms, audio_sec, mean_lp, min_lp, p10_lp, n,
        json_escape(lid_top1), lid_top1_prob, lid_entropy
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let mut manifest = PathBuf::new();
    let mut models_dir = PathBuf::new();
    let mut threads: usize = 4;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" => { i += 1; manifest = PathBuf::from(&args[i]); }
            "--models-dir" => { i += 1; models_dir = PathBuf::from(&args[i]); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap_or(4); }
            _ => {}
        }
        i += 1;
    }

    let en_path = models_dir.join("en-es-it-pt.tzf");
    let zh_path = models_dir.join("zh.tzf");
    let vad_path = models_dir.join("silero_vad.onnx");
    let lid_path = models_dir.join("tinylid.bin");

    let t_load = Instant::now();
    let mut en_models = Models::load_file(&en_path, &vad_path).map_err(|e| format!("load en: {}", e))?;
    en_models.set_threads(threads);
    let mut zh_models = Models::load_file(&zh_path, &vad_path).map_err(|e| format!("load zh: {}", e))?;
    zh_models.set_threads(threads);
    let mut lid_model = lid::Model::from_file(&lid_path).map_err(|e| format!("load lid: {}", e))?;
    let vad_raw = fs::read(&vad_path)?;
    lid_model.set_vad(&vad_raw).map_err(|e| format!("lid vad: {}", e))?;
    lid_model.set_threads(threads);
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let lid_langs = lid_model.languages().to_vec();
    let en_idx = lid_langs.iter().position(|l| l == "en");
    let zh_idx = lid_langs.iter().position(|l| l == "zh");

    let stdout = io::stdout();
    let mut out_lock = stdout.lock();
    writeln!(out_lock, "{{\"ready\":true,\"load_ms\":{:.2}}}", load_ms)?;
    out_lock.flush()?;

    let stdin = io::stdin();
    let mut go_buf = String::new();
    let _ = stdin.read_line(&mut go_buf);

    let reader = BufReader::new(File::open(&manifest)?);
    let t_loop = Instant::now();
    for line_res in reader.lines() {
        let line = line_res?;
        if line.trim().is_empty() { continue; }
        let id = extract_json_str(&line, "id").unwrap_or_default();
        let scenario = extract_json_str(&line, "scenario").unwrap_or_default();
        let audio_path = extract_json_str(&line, "audio_path").unwrap_or_default();

        let pcm = read_wav_pcm16(&audio_path)?;
        let audio_sec = pcm.len() as f64 / 16000.0;

        let t_l0 = Instant::now();
        let speech = lid_model.speech(&pcm);
        let x = speech.as_deref().unwrap_or(&pcm);
        let probs = if x.is_empty() { vec![0.0; lid_langs.len()] } else { lid_model.predict_parallel(x, LidMode::Fast) };
        let lid_wall_ms = t_l0.elapsed().as_secs_f64() * 1000.0;

        let mut best_i = 0usize;
        let mut best_p = -1.0f32;
        let mut entropy = 0.0f32;
        for (idx, &p) in probs.iter().enumerate() {
            if p > best_p { best_p = p; best_i = idx; }
            if p > 1e-9 { entropy -= p * p.ln(); }
        }
        let lid_top1 = lid_langs.get(best_i).map(|s| s.as_str()).unwrap_or("unk");
        let lid_en_prob = en_idx.and_then(|i| probs.get(i).copied()).unwrap_or(0.0);
        let lid_zh_prob = zh_idx.and_then(|i| probs.get(i).copied()).unwrap_or(0.0);
        let pack = if lid_en_prob >= lid_zh_prob { "en" } else { "zh" };

        let tr = if pack == "zh" {
            run_one(&zh_models, "zh", &pcm).map_err(|e| format!("zh {}: {}", id, e))?
        } else {
            run_one(&en_models, "en", &pcm).map_err(|e| format!("en {}: {}", id, e))?
        };

        let row = format_row(&id, &scenario, &audio_path, pack, &tr, lid_wall_ms, audio_sec, lid_top1, best_p, entropy);
        writeln!(out_lock, "{}", row)?;
        out_lock.flush()?;
    }

    let loop_ms = t_loop.elapsed().as_secs_f64() * 1000.0;
    writeln!(out_lock, "{{\"done\":true,\"cpu_loop_ms\":{:.2},\"cpu_peak_rss_mb\":{:.2}}}", loop_ms, peak_rss_mb())?;
    out_lock.flush()?;
    Ok(())
}

