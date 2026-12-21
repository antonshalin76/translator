use fancy_regex::Regex;
use num2words::Num2Words;
use ptts::checkpoint::{Checkpoint, ResolveOptions};
use ptts::preprocess::Lang;
use ptts::synth::{DeviceKind, Quant, SpeechOptions};
use std::io::{self, BufWriter, Read, Write};
use std::sync::LazyLock;

fn spoken_text(text: &str) -> Result<String, Box<dyn std::error::Error>> {
    static CARDINAL: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?<!\S)(?<![0-9]\s)[1-9][0-9]{0,2}(?=[.!?,;:]?(?:\s|$))(?!\s[0-9])").unwrap()
    });
    let mut result = String::new();
    let mut end = 0;
    for found in CARDINAL.find_iter(text) {
        let number = found?;
        result.push_str(&text[end..number.start()]);
        result.push_str(
            &Num2Words::new(number.as_str().parse::<i32>()?)
                .to_words()
                .map_err(|_| "invalid cardinal")?,
        );
        end = number.end();
    }
    result.push_str(&text[end..]);
    Ok(result)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() != 3 {
        return Err("need local checkpoint and profile".into());
    }
    xn::set_num_threads(2);
    let checkpoint = Checkpoint::resolve(
        &args[1],
        ResolveOptions {
            quant: Quant::Q80,
            weights: Some("model.safetensors"),
        },
    )?;
    let mut tts = checkpoint
        .builder(Lang::En)
        .device(DeviceKind::Cpu)
        .build()?;
    if tts.sample_rate() != 24000 {
        return Err("unexpected sample rate".into());
    }
    let mut wav = hound::WavReader::open(&args[2])?;
    let spec = wav.spec();
    if spec.sample_rate != 24000
        || spec.channels != 1
        || spec.bits_per_sample != 16
        || spec.sample_format != hound::SampleFormat::Int
        || !(72000..=720000).contains(&wav.duration())
    {
        return Err("expected 3-30 seconds of mono PCM16 at 24 kHz".into());
    }
    let prompt = wav
        .samples::<i16>()
        .map(|s| s.map(|x| x as f32 / 32768.))
        .collect::<Result<Vec<_>, _>>()?;
    tts.add_voice_from_pcm("profile", &prompt)?;
    let session =
        tts.session_default(&SpeechOptions::default().voice("profile").temperature(0.3))?;
    let mut input = io::stdin().lock();
    let mut out = BufWriter::new(io::stdout().lock());
    out.write_all(b"PCM1")?;
    out.flush()?;
    for seed in 42u64.. {
        let mut size = [0; 4];
        input.read_exact(&mut size)?;
        let len = u32::from_be_bytes(size) as usize;
        if len == 0 {
            break;
        }
        if len > 240 {
            return Err("oversize phrase".into());
        }
        let mut buf = vec![0; len];
        input.read_exact(&mut buf)?;
        let text = std::str::from_utf8(&buf)?;
        if text.trim().is_empty() {
            return Err("empty phrase".into());
        }
        let mut bytes = 0;
        for frame in session.stream_seeded(&spoken_text(text)?, seed)? {
            for part in frame?.chunks(32768) {
                bytes += 2 * part.len();
                if bytes > 1536 << 10 || part.iter().any(|x| !x.is_finite()) {
                    return Err("invalid PCM".into());
                }
                out.write_all(&((part.len() * 2) as u32).to_be_bytes())?;
                for &v in part {
                    out.write_all(&pcm(v).to_le_bytes())?;
                }
                out.flush()?;
            }
        }
        if bytes == 0 {
            return Err("no PCM".into());
        }
        out.write_all(&0u32.to_be_bytes())?;
        out.flush()?;
    }
    Ok(())
}

fn pcm(v: f32) -> i16 {
    (v * 0.70794576 * 32767.0).round() as i16
}

#[test]
fn only_standalone_cardinals_are_spelled() {
    assert_eq!(
        spoken_text("We need 88 tables.").unwrap(),
        "We need eighty-eight tables."
    );
    let codes = "A17 007 2.5 10:25 2026-12-21 v1.2 12/07 12,300 $80 45% +123 456 789";
    assert_eq!(spoken_text(codes).unwrap(), codes);
    for number in 1..1000 {
        let spoken = spoken_text(&format!("Send {number} letters.")).unwrap();
        assert!(!spoken.contains(|c: char| c.is_ascii_digit()));
        assert_eq!(spoken_text(&spoken).unwrap(), spoken);
        let decimal = format!("{number}.50");
        assert_eq!(spoken_text(&decimal).unwrap(), decimal);
    }
}

#[test]
fn headroom_and_saturation() {
    assert_eq!(pcm(0.0), 0);
    assert_eq!(pcm(1.0), 23197);
    assert_eq!(pcm(-1.0), -23197);
    assert_eq!(pcm(3.0), 32767);
    assert_eq!(pcm(-3.0), -32768);
}
