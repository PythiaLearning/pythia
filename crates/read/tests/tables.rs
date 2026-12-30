//! Questions about a table: what is asked, what is calculated, and what is said when it cannot be.
use pythia_read::{asked::asked, read, reckon::{reckon, tables, Asked}};

const WELLS: &str = "Well ID,Lithology,Formation,Total depth (m),Porosity (%),Permeability (mD),Operator,Date drilled,Flowing
BH-01,Sandstone,Lower Mercia,120.5,18.2,240,Shell,2019-03-05,yes
BH-02,Shale,Lower Mercia,340,4.1,0.02,Shell,2019-07-21,no
BH-03,Sandstone,Upper Mercia,212.4,21.7,\"1,150\",BP,2020-01-14,yes
BH-04,Limestone,Upper Mercia,98,9.8,12.5,BP,2021-11-02,no
BH-05,Fine sandstone,Lower Mercia,156.2,12.4,35,Total,2021-12-30,yes
BH-06,Shale,Upper Mercia,,3.3,0.01,Total,2022-06-18,no
BH-07,Sandstone,Lower Mercia,401.9,16.9,88,Shell,2023-02-09,yes
BH-08,Limestone,Lower Mercia,275,n/a,7.4,BP,2023-08-25,no
Total,,,1604,,,,,
";
fn ask(csv: &str, q: &str) -> String {
    let ts = tables(&[read("wells.csv", csv.as_bytes().to_vec()).unwrap()]); match asked(&ts, q) { Asked::No => "NO".into(), Asked::Which(w, c) => format!("WHICH {w}: {}", c.join(" / ")), Asked::Plan(p, left) => format!("{}{}", reckon(&ts, &p).map_or_else(|e| format!("ERR {e}"), |t| format!("{} [{}] {}", t.text.replace('\n', " "), t.line, t.note)), if left.is_empty() { String::new() } else { format!(" LEFT {}", left.join(",")) }) }
}
#[test]
fn what_people_ask() {
    let l: &[(&str, &str)] = &[
        ("What is the average depth of the wells in sandstone?", "**244.93 m**, over 3 rows."),
        ("average porosity", "**12.34%**, over 7 rows."),
        ("What is the total depth of BH-03?", "**212.4 m**."),
        ("How deep is BH-07?", "**401.9 m**."),
        ("Which well is the deepest?", "**BH-07**, with 401.9 m."),
        ("What's the shallowest well in the Upper Mercia?", "**BH-04**, with 98 m."),
        ("How many wells are there?", "**8** rows"),
        ("How many wells were drilled by Shell?", "**3** of 8 rows."),
        ("How many wells are deeper than 200 m?", "**4** of 8 rows."),
        ("How many wells have a porosity above 10%?", "**4** of 8 rows."),
        ("how many wells with porosity between 10 and 20", "**3** of 8 rows."),
        ("Which wells have a permeability over 100 mD?", "**2 rows**: BH-01, BH-03."),
        ("Average porosity by lithology", "- Sandstone: **18.93%** - Fine sandstone: **12.4%** - Limestone: **9.8%** - Shale: **3.7%**"),
        ("Which lithology has the highest average porosity?", "**Sandstone**, with 18.93%."),
        ("Which operator drilled the most wells?", "**BP** and **Shell**, with 3."),
        ("What percentage of wells are in shale?", "**25%**: 2 of 8 rows."),
        ("top 3 deepest wells", "- BH-07: **401.9 m** - BH-02: **340 m** - BH-08: **275 m**"),
        ("How many different formations are there?", "**2**: Lower Mercia (5), Upper Mercia (3)."),
        ("What lithologies are in the table?", "**4**: "),
        ("How many wells were drilled in 2021?", "**2** of 8 rows."),
        ("How many wells were drilled after 2020?", "**5** of 8 rows."),
        ("Which wells were drilled before 14 January 2020?", "**2 rows**: BH-01, BH-02."),
        ("When was BH-04 drilled?", "**2021-11-02**."),
        ("What was the first well drilled?", "**BH-01**, with 2019-03-05."),
        ("Who operates BH-05?", "**Total**."),
        ("median permeability", "**23.75 mD**, over 8 rows."),
        ("What is the difference in depth between BH-01 and BH-02?", "**219.5 m**: BH-02 has 340 m, and BH-01 has 120.5 m."),
        ("How much deeper is BH-07 than BH-03?", "**189.5 m**: BH-07 has 401.9 m, and BH-03 has 212.4 m."),
        ("What is the average porosity of wells that are not shale?", "**15.8%**, over 5 rows."),
        ("average porosity of sandstone and limestone wells", "**16.65%**, over 4 rows."),
        ("How many wells are flowing?", "**4** of 8 rows."),
        ("How many wells are not flowing?", "**4** of 8 rows."),
        ("lowest porosity in the Lower Mercia", "**4.1%**: BH-02."),
        ("What is the porosity range?", "**18.4%**, over 7 rows."),
        ("standard deviation of porosity", "**7.06%**, over 7 rows."),
        ("What is the average depth of wells operated by BP deeper than 100 m?", "**243.7 m**, over 2 rows."),
        ("total depth drilled by Shell", "**862.4 m**, over 3 rows."),
    ];
    let mut bad = 0; for (q, a) in l { let r = ask(WELLS, q); if !r.starts_with(a) || r.contains(" LEFT ") || r.contains("ERR") { println!("{q}\n   wanted {a}\n   got    {r}"); bad += 1 } } assert_eq!(bad, 0, "of {}", l.len());
}
#[test]
fn what_is_left_is_said() {
    // a condition that fits nothing is given back, never dropped
    for (q, w) in [("average depth of the offshore wells", "offshore"), ("How many wells were abandoned?", "abandoned"), ("average porosity of the wells drilled by Exxon", "exxon")] { let r = ask(WELLS, q); assert!(r.contains("LEFT") && r.contains(w), "{q}: {r}") }
    for q in ["What is this table about?", "Who are you?", "Write a poem about sandstone", "Thanks!", "What does porosity mean?", "What do these numbers mean?", "Why is BH-03 important?"] { let r = ask(WELLS, q); assert!(r == "NO" || r.contains("LEFT"), "{q}: {r}") }
    assert!(ask(WELLS, "average depth of the sandstone wells").contains("\u{201c}Fine sandstone\u{201d} not counted")); assert!(ask(WELLS, "average depth").contains("1 row with no \u{201c}Total depth (m)\u{201d} left out; 1 row of totals")); // and what a careful person would want to know
    let two = WELLS.replace("Porosity (%)", "Core porosity (%)").replace("Permeability (mD)", "Log porosity (%)"); assert_eq!(ask(&two, "average porosity"), "WHICH porosity: Core porosity (%) / Log porosity (%)"); assert!(ask(&two, "average porosity (use \u{201c}Log porosity (%)\u{201d})").starts_with("**191.62%**"), "{}", ask(&two, "average porosity (use \u{201c}Log porosity (%)\u{201d})")); assert!(ask(&two, "average core porosity").starts_with("**12.34%**"));
}
