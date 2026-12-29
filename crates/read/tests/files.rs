//! Files made here, whole and broken, and what is read in them.
use pythia_read::{read, Doc, Unit};
fn text(d: &Doc) -> String { d.pages.iter().flat_map(|p| &p.blocks).map(|b| b.text.clone()).collect::<Vec<_>>().join("\n") }
fn heads(d: &Doc) -> Vec<&str> { d.pages.iter().flat_map(|p| &p.blocks).filter(|b| b.head > 0).map(|b| &b.text[..]).collect() }

// ---------- a .pdf, by hand ----------
fn pdf(objs: &[String], table: bool) -> Vec<u8> {
    let mut o = b"%PDF-1.5\n".to_vec(); let mut at = vec![]; for (i, b) in objs.iter().enumerate() { at.push(o.len()); o.extend(format!("{} 0 obj\n{b}\nendobj\n", i + 1).bytes()) } let x = o.len();
    if table { o.extend(format!("xref\n0 {}\n0000000000 65535 f \n", at.len() + 1).bytes()); for a in at { o.extend(format!("{a:010} 00000 n \n").bytes()) } } o.extend(format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF", objs.len() + 1).bytes()); o
}
fn stream(d: &str, s: &str) -> String { format!("<< {d} /Length {} >>\nstream\n{s}\nendstream", s.len()) }
/// One page for each of `pages`, in Helvetica (F1) and its bold (F2).
fn paper(pages: &[&str]) -> Vec<String> {
    let mut v = vec!["<< /Type /Catalog /Pages 2 0 R >>".to_string(), format!("<< /Type /Pages /Kids [{}] /Count {} /MediaBox [0 0 600 800] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> >>", (0..pages.len()).map(|i| format!("{} 0 R ", 5 + 2 * i)).collect::<String>(), pages.len())];
    for f in ["Helvetica", "Helvetica-Bold"] { v.push(format!("<< /Type /Font /Subtype /Type1 /BaseFont /{f} /Encoding /WinAnsiEncoding >>")) } for (i, p) in pages.iter().enumerate() { v.push(format!("<< /Type /Page /Parent 2 0 R /Contents {} 0 R >>", 6 + 2 * i)); v.push(stream("", p)) } v
}
fn line(x: i32, y: i32, font: &str, size: i32, t: &str) -> String { format!("BT /{font} {size} Tf 1 0 0 1 {x} {y} Tm ({t}) Tj ET\n") }

#[test]
fn a_pdf_as_a_person_reads_it() {
    // a title across two columns of text, written line by line across both
    let l = ["Dynamic languages are pop-", "ular because they are easy", "to write and to share with", "anybody who has a computer."]; let r = ["The second column is read", "after the first one, not in", "the middle of its lines, as", "a careless reader would do."]; let mut p = line(50, 700, "F2", 20, "How a page is read"); for i in 0..4 { p += &line(50, 660 - 13 * i as i32, "F1", 10, l[i]); p += &line(320, 660 - 13 * i as i32, "F1", 10, r[i]) }
    // then a table, with letters pushed apart by hand and no space written
    p += &line(50, 560, "F1", 10, "Electricity"); p += &line(200, 560, "F1", 10, "Tenant"); p += &line(50, 545, "F1", 10, "Water"); p += "BT /F1 10 Tf 1 0 0 1 200 545 Tm [(The) -300 (land) 20 (lord)] TJ ET\n"; p += &line(50, 30, "F1", 8, "Page 1");
    let d = read("a.pdf", pdf(&paper(&[&p, &line(50, 700, "F1", 10, "The next page is short \\(but it has words\\).")]), true)).unwrap(); let t = text(&d); assert_eq!(d.unit, Unit::Page); assert_eq!(d.pages.len(), 2); assert_eq!(d.size(), "2 pages");
    assert!(t.contains("Dynamic languages are popular because they are easy to write and to share with anybody who has a computer."), "{t}"); assert!(t.find("a careless reader").unwrap() > t.find("who has a computer").unwrap(), "{t}"); assert!(t.contains("Electricity | Tenant\nWater | The landlord"), "{t}"); assert!(t.contains("(but it has words)")); assert!(!t.contains("Page 1")); assert_eq!(heads(&d), ["How a page is read"]);
}
#[test]
fn letters_a_pdf_hides() {
    let mut v = paper(&["BT /F1 12 Tf 50 700 Td (\\001) Tj (\\002cace, le lo) Tj (\\003 r est d\\004) Tj ET\nBT /F2 12 Tf 1 0 0 1 50 660 Tm (h) Tj 1 0 0 1 56.7 660 Tm (\\302) Tj 1 0 0 1 56.7 660 Tm (e) Tj ET"]);
    v[2] = "<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+Odd /ToUnicode 7 0 R /FirstChar 1 /Widths [500 600] /Encoding << /Differences [1 /E /f_f_i /y /udieresis] >> >>".into(); v[3] = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /StandardEncoding >>".into();
    v.push(stream("", "/CIDInit /ProcSet findresource begin 1 begincodespacerange <00> <FF> endcodespacerange 1 beginbfchar <02> <006600660069> endbfchar 1 beginbfrange <61> <7a> <0061> <09> <01> <0000> endbfrange"));
    let t = text(&read("a.pdf", pdf(&v, true)).unwrap()); assert!(t.contains("Efficace, le loy r est dü"), "{t}"); assert!(t.contains("hé"), "{t}");
}
#[test]
fn a_pdf_that_was_damaged() {
    let v = paper(&[&line(50, 700, "F1", 10, "The table that says where things are is wrong here."), &line(50, 700, "F1", 10, "And the second page is still found.")]); let good = pdf(&v, true);
    for b in [pdf(&v, false), good[..good.len() - 60].to_vec(), [&b"junk before\n"[..], &good].concat(), String::from_utf8_lossy(&good).replace("0000000", "0000007").into_bytes()] { let t = text(&read("a.pdf", b).unwrap()); assert!(t.contains("is wrong here") && t.contains("still found"), "{t}") }
    assert!(read("a.pdf", b"%PDF-1.4\nnothing".to_vec()).unwrap_err().contains("damaged"));
}
#[test]
fn pictures_and_passwords_are_said_plainly() {
    let mut v = paper(&["q 600 0 0 800 0 0 cm /Im0 Do Q"]); v[4] = "<< /Type /Page /Parent 2 0 R /Contents 6 0 R /Resources << /XObject << /Im0 7 0 R >> >> >>".into(); v.push(stream("/Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8", "x")); assert_eq!(read("scan.pdf", pdf(&v, true)).unwrap_err(), "This one is pictures of pages: Pythia cannot read pictures yet.");
    let v = paper(&[&line(50, 700, "F1", 10, "secret")]); let b = String::from_utf8(pdf(&v, true)).unwrap().replace("/Root 1 0 R", &format!("/Root 1 0 R /ID [<01><01>] /Encrypt << /Filter /Standard /V 2 /R 3 /Length 128 /P -4 /O <{}> /U <{}> >>", "11".repeat(32), "22".repeat(32))); assert!(read("k.pdf", b.into_bytes()).unwrap_err().contains("password"));
    for (n, b, say) in [("a.png", b"\x89PNG\r\n\x1a\n0000".to_vec(), "picture"), ("a.doc", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1".to_vec(), ".docx"), ("a.exe", (0..=255).cycle().take(5000).collect(), ".exe"), ("a.txt", vec![], "empty")] { let e = read(n, b).unwrap_err(); assert!(e.contains(say), "{n}: {e}") }
}
#[test]
fn a_pdf_made_to_hurt() {
    let t = std::time::Instant::now(); let one = |v: Vec<String>| { read("evil.pdf", pdf(&v, true)).ok(); };
    let mut v = paper(&["(x) Tj"]); v[1] = "<< /Type /Pages /Kids [2 0 R 2 0 R 5 0 R] /Parent 2 0 R >>".into(); one(v); // a tree that goes round
    one(paper(&[&"[".repeat(200_000)])); one(paper(&[&"<<".repeat(200_000)])); one(paper(&[&"q ".repeat(500_000)])); one(paper(&[&"(".repeat(500_000)]));
    let mut v = paper(&["/F Do"]); v[4] = "<< /Type /Page /Parent 2 0 R /Contents 6 0 R /Resources 7 0 R >>".into(); v.push("<< /XObject << /F 8 0 R >> >>".into()); v.push(stream("/Subtype /Form /Resources 7 0 R", "/F Do /F Do /F Do /F Do")); one(v); // a drawing inside itself, four times over
    let mut v = paper(&["BT /F1 9 Tf (abc) Tj ET"]); v[2] = "<< /Type /Font /Subtype /Type0 /ToUnicode 7 0 R /DescendantFonts [<< /W [0 4294967295 5 9 1 1] >>] >>".into(); v.push(stream("", "beginbfrange <0000> <ffffffff> <0041> <0009> <0001> <00410042> endbfrange")); one(v);
    let mut v = paper(&[&line(5, 5, "F1", 9, "x")]); v[5] = "<< /Length 6 0 R >>\nstream\nx\nendstream".into(); one(v); // its own length
    // zeros that unpack for ever
    let z = miniz_oxide::deflate::compress_to_vec_zlib(&vec![b' '; 60 << 20], 9); let mut b = pdf(&paper(&["x"])[..5], false); b.extend(format!("6 0 obj << /Filter [/FlateDecode] /Length {} >>\nstream\n", z.len()).bytes()); b.extend(z); b.extend(b"\nendstream endobj trailer << /Root 1 0 R >>"); read("bomb.pdf", b).ok(); assert!(t.elapsed().as_secs() < 60, "{:?}", t.elapsed());
}

// ---------- the ones that come in a box ----------
fn zip(files: &[(&str, &str)]) -> Vec<u8> {
    let (mut o, mut dir): (Vec<u8>, Vec<u8>) = (vec![], vec![]); let w = |v: &mut Vec<u8>, n: usize, k: usize| v.extend(&(n as u32).to_le_bytes()[..k]);
    for (n, t) in files { let at = o.len(); let z = miniz_oxide::deflate::compress_to_vec(t.as_bytes(), 6); o.extend(b"PK\x03\x04"); for (x, k) in [(20, 2), (0, 2), (8, 2), (0, 4), (0, 4), (z.len(), 4), (t.len(), 4), (n.len(), 2), (0, 2)] { w(&mut o, x, k) } o.extend(n.bytes()); o.extend(&z);
        dir.extend(b"PK\x01\x02"); for (x, k) in [(20, 2), (20, 2), (0, 2), (8, 2), (0, 4), (0, 4), (z.len(), 4), (t.len(), 4), (n.len(), 2), (0, 2), (0, 2), (0, 2), (0, 2), (0, 4), (at, 4)] { w(&mut dir, x, k) } dir.extend(n.bytes()) }
    let at = o.len(); let n = dir.len(); o.extend(&dir); o.extend(b"PK\x05\x06"); for (x, k) in [(0, 2), (0, 2), (files.len(), 2), (files.len(), 2), (n, 4), (at, 4), (0, 2)] { w(&mut o, x, k) } o
}
#[test]
fn word_with_the_numbers_it_does_not_write() {
    let p = |s: &str, t: &str| format!("<w:p><w:pPr>{s}</w:pPr><w:r><w:t>{t}</w:t></w:r></w:p>"); let li = |l: u8| format!("<w:numPr><w:ilvl w:val=\"{l}\"/><w:numId w:val=\"4\"/></w:numPr>");
    let doc = format!("<w:document><w:body>{}{}{}{}<w:p><w:r><w:t>Rent &amp; bills</w:t></w:r><w:r><w:lastRenderedPageBreak/><w:t> go on</w:t></w:r></w:p>{}<w:tbl><w:tr><w:tc>{}</w:tc><w:tc>{}</w:tc></w:tr><w:tr><w:tc>{}</w:tc><w:tc>{}</w:tc></w:tr></w:tbl></w:body></w:document>", p("<w:pStyle w:val=\"Titre1\"/>", "Bail"), p(&li(0), "Duration"), p(&li(1), "Start"), p(&li(1), "End"), p(&li(0), "Deposit"), p("", "Service"), p("", "Payer"), p("", "Gas"), p("", "Tenant"));
    let styles = "<w:styles><w:style w:styleId=\"Titre1\"><w:name w:val=\"heading 1\"/></w:style></w:styles>"; let nums = "<w:numbering><w:abstractNum w:abstractNumId=\"7\"><w:lvl w:ilvl=\"0\"><w:start w:val=\"1\"/><w:numFmt w:val=\"decimal\"/><w:lvlText w:val=\"%1.\"/></w:lvl><w:lvl w:ilvl=\"1\"><w:start w:val=\"1\"/><w:numFmt w:val=\"lowerLetter\"/><w:lvlText w:val=\"%1.%2)\"/></w:lvl></w:abstractNum><w:num w:numId=\"4\"><w:abstractNumId w:val=\"7\"/></w:num></w:numbering>";
    let d = read("a.docx", zip(&[("word/document.xml", &doc), ("word/styles.xml", styles), ("word/numbering.xml", nums)])).unwrap(); assert_eq!(heads(&d), ["Bail"]); let t = text(&d); assert_eq!(t, "Bail\n1. Duration\n1.a) Start\n1.b) End\nRent & bills go on\n2. Deposit\nService | Payer\nGas | Tenant"); assert_eq!((d.unit, d.pages.len()), (Unit::Page, 2));
}
#[test]
fn the_other_boxes() {
    let d = read("a.odt", zip(&[("mimetype", "application/vnd.oasis.opendocument.text"), ("content.xml", "<office:text><text:h text:outline-level=\"2\">Été</text:h><text:p>Un<text:s text:c=\"2\"/>mot<text:line-break/>puis</text:p><text:tracked-changes><text:p>gone</text:p></text:tracked-changes></office:text>")])).unwrap(); assert_eq!((text(&d), heads(&d)), ("Été\nUn mot\npuis".into(), vec!["Été"]));
    let d = read("a.xlsx", zip(&[("xl/workbook.xml", "<workbook><sheets><sheet name=\"Budget\" r:id=\"r1\"/></sheets></workbook>"), ("xl/_rels/workbook.xml.rels", "<Relationships><Relationship Id=\"r1\" Target=\"worksheets/sheet1.xml\"/></Relationships>"), ("xl/sharedStrings.xml", "<sst><si><t>Item</t></si><si><t>Paid on</t></si><si><t>Lamp</t></si></sst>"), ("xl/styles.xml", "<styleSheet><cellXfs><xf numFmtId=\"0\"/><xf numFmtId=\"14\"/><xf numFmtId=\"9\"/></cellXfs></styleSheet>"),
        ("xl/worksheets/sheet1.xml", "<sheetData><row r=\"1\"><c r=\"A1\" t=\"s\"><v>0</v></c><c r=\"C1\" t=\"s\"><v>1</v></c></row><row r=\"2\"><c r=\"A2\" t=\"s\"><v>2</v></c><c r=\"B2\" s=\"2\"><v>0.2</v></c><c r=\"C2\" s=\"1\"><v>45749</v></c></row></sheetData>")])).unwrap(); assert_eq!(d.pages[0].name, "Budget"); assert_eq!(text(&d), "Item | | Paid on\nLamp | 20% | 2025-04-02"); assert_eq!(d.size(), "1 sheet");
    let s = |t: &str| format!("<p:sld><p:sp><p:nvPr><p:ph type=\"title\"/></p:nvPr><a:p><a:r><a:t>{t}</a:t></a:r></a:p></p:sp><p:sp><a:p><a:r><a:t>Words of {t}</a:t></a:r></a:p></p:sp></p:sld>"); let d = read("a.pptx", zip(&[("ppt/presentation.xml", "<p:presentation/>"), ("ppt/slides/slide10.xml", &s("Ten")), ("ppt/slides/slide2.xml", &s("Two"))])).unwrap(); assert_eq!((text(&d), d.size()), ("Two\nWords of Two\nTen\nWords of Ten".into(), "2 slides".into()));
    let d = read("a.epub", zip(&[("mimetype", "application/epub+zip"), ("META-INF/container.xml", "<rootfile full-path=\"OPS/b.opf\"/>"), ("OPS/b.opf", "<manifest><item id=\"b\" href=\"two.xhtml\"/><item id=\"a\" href=\"text/one.xhtml\"/></manifest><spine><itemref idref=\"a\"/><itemref idref=\"b\"/></spine>"), ("OPS/text/one.xhtml", "<html><head><title>no</title></head><body><h1>One</h1><p>First&nbsp;words.</p></body></html>"), ("OPS/two.xhtml", "<body><p>Then <i>these</i>.</p></body>")])).unwrap(); assert_eq!(text(&d), "One\nFirst words.\nThen these.");
    assert!(read("a.zip", zip(&[("a.txt", "x")])).unwrap_err().contains("archive"));
}
#[test]
fn text_of_every_kind() {
    let d = read("a.html", b"<!doctype html><title>x</title><style>p{a:b}</style><nav>Menu</nav><h2>Caf\xc3\xa9 &eacute;t&eacute;</h2><p>One\n  <b>two</b>&#8217;s</p><ul><li>a</li><li>b</li></ul><table><tr><th>K<th>V<tr><td>x<td>1</table><script>if (a < b) alert('</p>')</script>".to_vec()).unwrap(); assert_eq!(text(&d), "Café été\nOne two’s\n• a\n• b\nK | V\nx | 1");
    let d = read("a.md", b"# Top\n\nA line\nand more.\n\nSecond\n------\n\n- x\n\n```\n# not a title\n```\n".to_vec()).unwrap(); assert_eq!(heads(&d), ["Top", "Second"]); assert!(text(&d).contains("# not a title"));
    let d = read("a.csv", b"Name;Price\n\"Lamp; tall\";\"1,5\"\nMug;2\n".to_vec()).unwrap(); assert_eq!(text(&d), "Name | Price\nLamp; tall | 1,5\nMug | 2");
    let d = read("a.rtf", b"{\\rtf1{\\fonttbl{\\f0 Arial;}}{\\*\\x hidden}\\b Caf\\'e9\\b0  \\u8364?5\\par Second {line}\\par}".to_vec()).unwrap(); assert_eq!(text(&d), "Café €5\nSecond line");
    for b in ["naïve “quoted”".encode_utf16().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>(), [&[0xff, 0xfe][..], &"naïve “quoted”".encode_utf16().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>()].concat(), "naïve “quoted”".into(), b"na\xefve \x93quoted\x94".to_vec()] { assert_eq!(text(&read("a.txt", b).unwrap()), "naïve “quoted”") }
    let d = read("a.json", format!("[{}]", vec!["{\"a\":1}"; 900].join(",")).into_bytes()).unwrap(); assert!(text(&d).lines().count() > 900);
}
/// Every way to break a small file, a few thousand times: an answer or a plain error, never a hang.
#[test]
fn files_broken_by_chance() {
    let mut r = 88172645463325252u64; let mut rnd = move |n: usize| { r ^= r << 13; r ^= r >> 7; r ^= r << 17; (r % n as u64) as usize }; let good = [("a.pdf", pdf(&paper(&[&line(50, 700, "F1", 10, "words")]), true)), ("a.docx", zip(&[("word/document.xml", "<w:p><w:r><w:t>words</w:t></w:r></w:p>")])), ("a.rtf", b"{\\rtf1 words\\par \\u99999999999? \\bin5 }".to_vec()), ("a.html", b"<p>words &#x110000; <a b='c>".to_vec())];
    let t = std::time::Instant::now(); for (n, b) in &good { for _ in 0..400 { let mut v = b.clone(); for _ in 0..1 + rnd(6) { let i = rnd(v.len()); match rnd(3) { 0 => v[i] = rnd(256) as u8, 1 => { v.remove(i); } _ => { let c = v[i]; v.insert(rnd(i + 1), c) } } } if rnd(5) == 0 { v.truncate(rnd(v.len()) + 1) } read(n, v).ok(); } } assert!(t.elapsed().as_secs() < 60);
}
