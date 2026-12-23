use super::*;

fn model(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../reference/model")
        .join(name)
}

const B10C128: &str = "kata1-b10c128-s1141046784-d204142634.txt.gz";
const TRANSFORMER: &str = "kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz";

fn temp_dir(what: &str) -> PathBuf {
    std::env::temp_dir().join(format!("kosumi-net-header-{what}-{}", std::process::id()))
}

#[test]
fn a_header_written_reads_back_as_the_models_own() {
    for (file, transformer) in [(B10C128, false), (TRANSFORMER, true)] {
        let dir = temp_dir(if transformer { "tf" } else { "conv" });
        let path = write_net_header(&model(file), &dir).unwrap();
        let desc = ModelDesc::load(&model(file)).unwrap();
        assert_eq!(path, dir.join(format!("{}{NET_HEADER_SUFFIX}", desc.name)));
        assert!(is_net_header(&path));
        let read = NetHeader::read(&path).unwrap();
        let mut expected = NetHeader::from(&desc);
        expected.source_file = file.to_owned();
        assert_eq!(read, expected);
        assert_eq!(read.model, ModelHeader::from(&desc));
        assert_eq!(read.sha256, desc.sha256);
        assert_eq!(read.sha256.len(), 64);
        assert_eq!(read.has_transformer, transformer);
        // The engine's view of the net is the same from either file.
        let (full, header) = (Net::load(&model(file)).unwrap(), Net::load(&path).unwrap());
        assert!(!full.is_header_only() && header.is_header_only());
        assert!(full.desc().is_some() && header.desc().is_none());
        assert_eq!(full.name(), header.name());
        assert_eq!(full.model_version(), header.model_version());
        assert_eq!(full.meta_encoder_version(), header.meta_encoder_version());
        assert_eq!(full.has_transformer(), header.has_transformer());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn only_names_ending_as_headers_do_are_headers() {
    assert!(is_net_header(Path::new("a/b10c128.kosumi-net.json")));
    assert!(is_net_header(Path::new("B10C128.KOSUMI-NET.JSON")));
    assert!(!is_net_header(Path::new("a/b10c128.txt.gz")));
    assert!(!is_net_header(Path::new("a/b10c128.json")));
    assert!(!is_net_header(Path::new(
        "b10c128.kosumi-net.json/model.bin.gz"
    )));
}

#[test]
fn a_header_that_is_not_this_format_is_an_error() {
    let desc = ModelDesc::load(&model(B10C128)).unwrap();
    let text = NetHeader::from(&desc).to_text();
    assert!(NetHeader::from_text(&text).is_ok());
    let error = |text: &str| NetHeader::from_text(text).unwrap_err().0;
    assert!(error("not json").starts_with("net header: "));
    let other = text.replace("\"format\": 1", "\"format\": 2");
    assert_eq!(
        error(&other),
        "net header: format 2 is not the format 1 this engine reads"
    );
    let without = text.replace("\"modelVersion\"", "\"version\"");
    assert_eq!(error(&without), "net header: no modelVersion");
    let mistyped = text.replace("\"hasTransformer\": false", "\"hasTransformer\": 0");
    assert_eq!(
        error(&mistyped),
        "net header: hasTransformer is not true or false"
    );
    // A missing file names itself.
    let missing = NetHeader::read(Path::new("no-such.kosumi-net.json")).unwrap_err();
    assert!(missing.0.contains("no-such.kosumi-net.json"));
}
