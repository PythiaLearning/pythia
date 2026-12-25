//! Your own posts from the archive X gives you (Settings, Your account, Download an archive).
//! Reads `tweets.js` and `note-tweet.js`, or the .zip that holds them. Nothing else in the archive
//! is opened: not the messages, the likes, the ads data or the contacts.
use crate::Res;
use std::collections::HashSet;

/// True for the archive's post files: `window.YTD.tweets.part0 = [ ... ]` and its variants.
pub fn is_posts_js(text: &str) -> bool {
    let t = text.trim_start_matches('\u{feff}').trim_start();
    ["window.YTD.tweets.", "window.YTD.tweet.", "window.YTD.note_tweet."].iter().any(|p| t.starts_with(p))
}

/// The posts of one or more archive files, oldest first, one per line. Reposts, links, the
/// @names a reply starts with, repeats and posts under three words are left out.
pub fn posts(files: &[String]) -> Res<Vec<String>> {
    let mut found: Vec<(u64, String)> = vec![]; let mut long: Vec<(u64, String)> = vec![];
    for f in files {
        let at = f.find('=').ok_or("not an X archive file")?;
        let v: serde_json::Value = serde_json::from_str(f[at + 1..].trim().trim_end_matches(';')).map_err(|e| format!("X archive: {e}"))?;
        for item in v.as_array().ok_or("X archive: expected a list of posts")? {
            let id = |x: &serde_json::Value, k: &str| x[k].as_str().and_then(|s| s.parse().ok()).unwrap_or(0u64);
            if let Some(n) = item.get("noteTweet") {
                if let Some(t) = n["core"]["text"].as_str() { long.push((id(n, "noteTweetId"), clean(t))) }
                continue;
            }
            let t = item.get("tweet").unwrap_or(item);
            let Some(s) = t["full_text"].as_str().or(t["text"].as_str()) else { continue };
            if t["retweeted"].as_bool() == Some(true) || s.starts_with("RT @") { continue }
            found.push((id(t, "id_str"), clean(s)));
        }
    }
    // a long post is also listed among the posts, cut short: keep the full one
    let cut = |s: &str| s.trim_end_matches(['…', '.', ' ']).to_string();
    found.retain(|(_, s)| { let c = cut(s); c.chars().count() < 80 || !long.iter().any(|(_, l)| l.starts_with(&c)) });
    found.extend(long); found.sort_by_key(|p| p.0);
    let mut seen = HashSet::new();
    Ok(found.into_iter().map(|p| p.1).filter(|s| s.split(' ').count() >= 3 && seen.insert(s.clone())).collect())
}

fn clean(s: &str) -> String {
    let s = s.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&");
    let mut w: Vec<&str> = s.split_whitespace().filter(|w| !w.contains("https://t.co/") && !w.contains("http://t.co/")).collect();
    let names = w.iter().take_while(|w| w.len() > 1 && w.starts_with('@')).count();
    w.drain(..names); w.join(" ")
}

/// The post files inside the archive's .zip.
#[cfg(feature = "archive")]
pub fn read_zip(path: &std::path::Path) -> Res<Vec<String>> {
    use std::io::Read;
    let err = |e: String| format!("{}: {e}", path.display());
    let mut z = zip::ZipArchive::new(std::fs::File::open(path).map_err(|e| err(e.to_string()))?).map_err(|e| err(e.to_string()))?;
    let names: Vec<String> = z.file_names().filter(|n| is_post_file(n)).map(String::from).collect();
    if names.is_empty() { return Err(err("no data/tweets.js inside, so this is not an X archive".into())) }
    names.iter().map(|n| { let mut s = String::new(); z.by_name(n).map_err(|e| err(e.to_string()))?.read_to_string(&mut s).map_err(|e| err(e.to_string()))?; Ok(s) }).collect()
}

/// `data/tweets.js`, `data/tweets-part1.js`, `data/tweet.js`, `data/note-tweet.js`
pub fn is_post_file(name: &str) -> bool {
    let Some(f) = name.strip_suffix(".js").and_then(|n| n.rsplit('/').next()) else { return false };
    ["tweets", "tweet", "note-tweet"].iter().any(|b| f == *b || f.strip_prefix(b).and_then(|r| r.strip_prefix("-part")).map_or(false, |r| !r.is_empty() && r.bytes().all(|c| c.is_ascii_digit())))
}

#[cfg(test)]
mod tests {
    use super::*;
    pub const TWEETS: &str = include_str!("../../../tests/data/x-archive/tweets.js");
    pub const NOTES: &str = include_str!("../../../tests/data/x-archive/note-tweet.js");
    #[test]
    fn reads_only_your_posts() {
        assert!(is_posts_js(TWEETS) && is_posts_js(NOTES) && !is_posts_js("window.YTD.direct_messages.part0 = []"));
        let p = posts(&[TWEETS.into(), NOTES.into()]).unwrap();
        let want: Vec<&str> = include_str!("../../../tests/data/x-archive/expected.txt").lines().collect();
        assert_eq!(p, want);
    }
    #[test]
    fn picks_the_right_files() {
        for n in ["data/tweets.js", "data/tweets-part1.js", "data/tweet.js", "data/note-tweet.js"] { assert!(is_post_file(n), "{n}") }
        for n in ["data/direct-messages.js", "data/deleted-tweets.js", "data/tweet-headers.js", "data/tweets.json", "data/tweets-part.js", "data/like.js"] { assert!(!is_post_file(n), "{n}") }
    }
}
